# bot.py
#
# Telegram AI Bot with Multi-Message Aggregation for Render Deployment.
# Routes user queries to OpenRouter (e.g. DeepSeek-R1, Llama 3.3, etc.).
#
# Features:
# - Dummy HTTP health check server for Render port detection.
# - Multi-message aggregation: stitches chunked or rapid sequential messages
#   before sending the full combined prompt to the AI model.
# - Supports both explicit markers ([PART 1/3]) and silence debounce (1.2s).
# - Dynamic model routing via [MODEL:vendor/model] tags with fallback models.
# - Reports concise failure details in Telegram.
# - User authorization via ALLOWED_USER_ID.

import os
import json
import shutil
import tempfile
from pathlib import Path
import math
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re
import asyncio
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Dict, Optional
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from agy import LOGIN_PAGE, gemini_chat
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, Update
from telegram.ext import ApplicationBuilder, CallbackQueryHandler, ContextTypes, CommandHandler, MessageHandler, filters
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

# --- Bot Version ---
BOT_VERSION = os.getenv("BOT_VERSION", "v1.4.4")

# --- 1. Dummy HTTP Server for Render Port Check ---
class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/agy-login":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; connect-src 'self'; form-action 'none'")
            self.end_headers()
            self.wfile.write(LOGIN_PAGE.encode())
            return
        self.send_response(200)
        self.send_header("Content-type", "text/plain")
        self.end_headers()
        self.wfile.write(f"Bot is alive! [Bot {BOT_VERSION}]".encode("utf-8"))

    def do_POST(self):
        login = gemini_chat.login
        if self.path != "/agy-login" or not login or self.headers.get("Content-Type") != "application/json":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError
            self.connection.settimeout(10)
            body = json.loads(self.rfile.read(length))
            token, code = body["token"], body["code"]
            if not isinstance(token, str) or not token.isascii() or not isinstance(code, str):
                raise ValueError
            task = asyncio.run_coroutine_threadsafe(gemini_chat.exchange(token, code), login[2])
            result = task.result(timeout=105)
        except (ValueError, KeyError, TypeError, OSError, FutureTimeout):
            result = {"message": "Sign-in failed. Request a new link with /agylogin."}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

    def log_message(self, format, *args):
        return

def run_dummy_server():
    port = int(os.environ.get("PORT", 10000))
    server = ThreadingHTTPServer(("0.0.0.0", port), HealthCheckHandler)
    server.serve_forever()

# --- 2. Environment Variables & Security ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Set your Telegram numeric ID here or via Render Environment Variables
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))

ai_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    timeout=180.0,
    max_retries=0
)

def is_authorized(user_id: int) -> bool:
    """If ALLOWED_USER_ID is 0, protection is disabled."""
    if ALLOWED_USER_ID == 0:
        return True
    return user_id == ALLOWED_USER_ID


# --- 3. Multi-Message Aggregator ---

class UserBuffer:
    """Maintains state for assembling multiple incoming message parts from a single user."""
    def __init__(self, user_id: int):
        self.user_id = user_id
        self.raw_chunks: list[str] = []
        self.parts: Dict[int, str] = {}
        self.total_parts: Optional[int] = None
        self.last_update: Optional[Update] = None
        self.status_msg = None
        self.timer_task: Optional[asyncio.Task] = None
        self.lock = asyncio.Lock()


class MessageAggregator:
    """
    Buffers and stitches incoming message chunks before querying the AI model.
    Handles:
    1. Explicit chunk markers: e.g. [PART 1/3] ... [PART 2/3] ... [PART 3/3]
       Waits until ALL parts arrive. Does NOT timeout automatically.
    2. Silence debounce: combines rapid un-chunked messages received within a 1.2s window.
    3. Manual reset: /restart or 'restart' clears any stuck/buffered state immediately.
    """
    def __init__(self, debounce_delay: float = 1.2):
        self.debounce_delay = debounce_delay
        self.buffers: Dict[int, UserBuffer] = {}
        self.manager_lock = asyncio.Lock()

    async def get_buffer(self, user_id: int) -> UserBuffer:
        async with self.manager_lock:
            if user_id not in self.buffers:
                self.buffers[user_id] = UserBuffer(user_id)
            return self.buffers[user_id]

    async def reset_user(self, user_id: int):
        """Clear all buffered message parts and cancel timers for the user."""
        buf = await self.get_buffer(user_id)
        async with buf.lock:
            if buf.timer_task and not buf.timer_task.done():
                buf.timer_task.cancel()
            buf.parts.clear()
            buf.raw_chunks.clear()
            buf.total_parts = None
            buf.status_msg = None

    async def handle_incoming(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        if not is_authorized(user_id):
            await update.message.reply_text(f"⛔ Unauthorized. Your User ID is: `{user_id}`", parse_mode="Markdown")
            return

        text = update.message.text or ""

        # Instant reset command trigger (plain text or slash command)
        if text.strip().lower() in ("/restart", "restart", "/reset", "reset"):
            await self.reset_user(user_id)
            await update.message.reply_text(
                f"🔄 **Buffer reset!** All pending parts cleared.\n"
                f"Ready for new messages. [Bot {BOT_VERSION}]",
                parse_mode="Markdown"
            )
            return

        buf = await self.get_buffer(user_id)

        async with buf.lock:
            buf.last_update = update

            # Check for explicit [PART X/Y] marker
            part_match = re.match(r"^\[PART\s+(\d+)/(\d+)\]\s*(.*)", text, re.DOTALL)
            if part_match:
                part_num = int(part_match.group(1))
                total = int(part_match.group(2))
                content = part_match.group(3)

                # If starting fresh with Part 1, clear any leftover incomplete parts
                if part_num == 1 and buf.parts and len(buf.parts) < (buf.total_parts or 0):
                    buf.parts.clear()

                buf.total_parts = total
                buf.parts[part_num] = content

                # Dispatch ONLY when ALL parts have arrived! (No timeout, waits patiently)
                if len(buf.parts) == total:
                    if buf.timer_task and not buf.timer_task.done():
                        buf.timer_task.cancel()
                    asyncio.create_task(self.dispatch(buf))
                else:
                    # Still waiting for remaining parts. No timer, no premature dispatch.
                    pass

            else:
                # Debounce window mode for rapid sequential messages
                buf.raw_chunks.append(text)

                if len(buf.raw_chunks) == 1:
                    try:
                        buf.status_msg = await update.message.reply_text(
                            "Thinking...", reply_markup=mode_keyboard(update)
                        )
                    except Exception:
                        pass
                else:
                    try:
                        if buf.status_msg:
                            await buf.status_msg.edit_text(f"⏳ Buffering input ({len(buf.raw_chunks)} parts)...")
                    except Exception:
                        pass

                # Reset debounce timer: wait debounce_delay seconds of silence before dispatching
                if buf.timer_task and not buf.timer_task.done():
                    buf.timer_task.cancel()
                buf.timer_task = asyncio.create_task(self._wait_and_dispatch(buf, self.debounce_delay))

    async def _wait_and_dispatch(self, buf: UserBuffer, delay: float):
        try:
            await asyncio.sleep(delay)
            await self.dispatch(buf)
        except asyncio.CancelledError:
            pass

    async def dispatch(self, buf: UserBuffer):
        async with buf.lock:
            # Combine all collected parts
            if buf.parts:
                combined_text = "".join(buf.parts[k] for k in sorted(buf.parts.keys()))
                buf.parts.clear()
                buf.total_parts = None
            elif buf.raw_chunks:
                combined_text = "\n\n".join(buf.raw_chunks)
                buf.raw_chunks.clear()
            else:
                return

            status_msg = buf.status_msg
            last_update = buf.last_update
            buf.status_msg = None

        if not combined_text.strip():
            return

        await process_ai_request(combined_text, status_msg, last_update)


# Global Aggregator Singleton
aggregator = MessageAggregator(debounce_delay=1.2)


# --- 4. OpenRouter Query & Response Delivery ---

def retry_delay(headers, attempt: int) -> int:
    """Respect a server-specified delay or use exponential backoff."""
    retry_after = headers.get("Retry-After")
    try:
        if retry_after:
            if retry_after.isdecimal():
                return int(retry_after)
            return max(0, math.ceil(parsedate_to_datetime(retry_after).timestamp() - time.time()))
        reset = headers.get("X-RateLimit-Reset")
        if reset:
            return max(0, math.ceil(int(reset) / 1000 - time.time()))
    except (ValueError, OverflowError, OSError):
        pass
    return 5 * 2 ** (attempt - 1)


async def process_ai_request(user_text: str, status_msg, update: Update):
    """
    Send the unified, assembled prompt to OpenRouter and deliver the response.
    Report failures without exposing raw provider responses.
    """
    if not status_msg:
        try:
            status_msg = await update.message.reply_text("Thinking...")
        except Exception:
            pass
    else:
        try:
            await status_msg.edit_text("Thinking...")
        except Exception:
            pass

    try:
        reply = await query_openrouter(user_text, status_msg)
        await deliver_reply(update, status_msg, f"{reply}\n\n[Bot {BOT_VERSION}]")
    except Exception as e:
        await deliver_reply(update, status_msg, f"Error processing request [Bot {BOT_VERSION}]: {type(e).__name__}")


async def query_openrouter(user_text: str, status_msg) -> str:
    # Check if a runtime model was specified via [MODEL:vendor/model] tag
    selected_model = os.getenv("AI_MODEL", "openrouter/free")
    if user_text.startswith("[MODEL:") and "]" in user_text:
        tag, clean_text = user_text.split("]", 1)
        parsed_model = tag.replace("[MODEL:", "").strip()
        if parsed_model:
            selected_model = parsed_model
        user_text = clean_text.lstrip()

    # If deprecated deepseek/deepseek-r1:free is requested, seamlessly route to openrouter/free
    if selected_model == "deepseek/deepseek-r1:free":
        selected_model = "openrouter/free"

    # Use one model per attempt so each failure identifies the requested model.
    fallback_pool = [
        "openrouter/free",
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free"
    ]
    models = [selected_model] + [m for m in fallback_pool if m != selected_model][:2]

    reply = None
    failures = []
    max_attempts = len(models)

    for attempt, current_model in enumerate(models, 1):
        model_label = current_model[:200]
        delay = 1
        try:
            response = await ai_client.chat.completions.create(
                model=current_model,
                messages=[{"role": "user", "content": user_text}],
                stream=False
            )
            msg = response.choices[0].message
            candidate = msg.content

            # 1. Handle native tool_calls from OpenRouter models
            if not candidate and getattr(msg, "tool_calls", None):
                calls = []
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    args_raw = tc.function.arguments
                    calls.append(f"{fn_name}({args_raw})")
                candidate = f"<|tool_call_start|>[{', '.join(calls)}]<|tool_call_end|>"

            # 2. Handle reasoning models (DeepSeek-R1) returning thought stream
            if not candidate:
                reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
                if not reasoning and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
                    reasoning = msg.model_extra.get("reasoning") or msg.model_extra.get("reasoning_content")
                if reasoning:
                    candidate = reasoning

            # 3. Strip safety evaluation boilerplate if returned by upstream model
            if candidate:
                candidate = re.sub(
                    r"^(?:User Safety:\s*\w+\s*\n*|Response Safety:\s*\w+\s*\n*)+",
                    "",
                    candidate.strip(),
                    flags=re.IGNORECASE
                ).strip()

            # 4. Check if valid response (not empty, not safety stub)
            is_stub = bool(re.match(r"^(?:User Safety:\s*\w+|Response Safety:\s*\w+)+$", candidate.strip(), re.IGNORECASE)) if candidate else False
            if candidate and not is_stub:
                reply = candidate
                break
            failure = "safety_only" if msg.content and re.search(
                r"(?:User|Response) Safety:", msg.content, re.IGNORECASE
            ) else "empty_response"
            failures.append(f"{model_label}: {failure}")
        except APIStatusError as exc:
            status = exc.status_code
            detail = f"HTTP {status} ({type(exc).__name__})"
            if status == 429:
                delay = retry_delay(exc.response.headers, attempt)
                detail += f" — rate limit. Wait {delay}s before retrying."
            failures.append(f"{model_label}: {detail}")
            if status in (400, 401, 402, 403) or delay > 30:
                break
        except APIConnectionError as exc:
            failures.append(f"{model_label}: {type(exc).__name__}")
            delay = 2 ** attempt
        except Exception as exc:
            failures.append(f"{model_label}: {type(exc).__name__}")
            break

        if attempt < max_attempts:
            if status_msg:
                try:
                    await status_msg.edit_text(
                        f"{failures[-1]}\nRetrying {attempt + 1}/{max_attempts} in {delay}s..."
                    )
                except Exception:
                    pass
            await asyncio.sleep(delay)

    if not reply:
        reply = "Error processing request — OpenRouter\n" + "\n".join(failures)

    return reply


async def deliver_reply(update: Update, status_msg, reply: str):
    for offset in range(0, len(reply), 4000):
        chunk = reply[offset:offset + 4000]
        if offset == 0 and status_msg:
            try:
                await status_msg.edit_text(chunk)
                continue
            except Exception:
                pass
        await update.message.reply_text(chunk)


# --- 5. Private Codex chat ---

def format_usage(result: dict) -> str:
    """Display only the account's reported usage windows and reset times."""
    limits = result.get("rateLimitsByLimitId") or {"codex": result.get("rateLimits")}
    sections = []
    now = time.time()
    for key, snapshot in limits.items():
        if not snapshot:
            continue
        lines = []
        for field in ("primary", "secondary"):
            window = snapshot.get(field)
            if not window or window.get("usedPercent") is None:
                continue
            minutes = window.get("windowDurationMins")
            label = field.capitalize()
            if minutes:
                label = f"{minutes} min"
                if minutes % 1440 == 0:
                    label = f"{minutes // 1440}d"
                elif minutes % 60 == 0:
                    label = f"{minutes // 60}h"
            remaining = max(0, min(100, 100 - window["usedPercent"]))
            lines.append(f"{label} · {remaining:g}% remaining")
            reset = window.get("resetsAt")
            if reset is not None:
                stamp = datetime.fromtimestamp(reset, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                wait = max(0, math.ceil((reset - now) / 60))
                hours, mins = divmod(wait, 60)
                countdown = f"in {hours}h {mins}m" if wait else "due now"
                lines.append(f"Reset {countdown} · {stamp}")
            else:
                lines.append("Reset time unavailable")
        if lines:
            name = snapshot.get("limitName") or snapshot.get("limitId") or key
            sections.append(f"{name}\n" + "\n".join(lines))
    return "\n\n".join(sections) or "Codex did not report any usage limits for this account."


class CodexChat:
    def __init__(self):
        self.enabled = False
        self.session_id = None
        self.selected_model = "gpt-6.2-sol"
        self.effort = "medium"
        self.lock = asyncio.Lock()
        self.home = None

    def prepare_home(self):
        if self.home is None:
            self.home = tempfile.TemporaryDirectory(prefix="telegram-codex-")
            config = Path(self.home.name) / ".codex" / "config.toml"
            config.parent.mkdir(mode=0o700)
            config.write_text(
                'sandbox_mode = "read-only"\ncli_auth_credentials_store = "file"\n'
                '[features]\nshell_tool = false\nunified_exec = false\n',
                encoding="utf-8"
            )
        home = Path(self.home.name)
        auth = home / ".codex" / "auth.json"
        if not auth.exists():
            secret = Path("/etc/secrets/codex-auth.json")
            if not secret.is_file():
                raise FileNotFoundError("Missing Codex login")
            shutil.copyfile(secret, auth)
            auth.chmod(0o600)
        workspace = home / "chat"
        workspace.mkdir(exist_ok=True)
        return workspace

    def session_model(self) -> Optional[str]:
        """Read the latest turn's model from this bot's Codex session only."""
        if not self.home or not self.session_id:
            return None
        sessions = Path(self.home.name) / ".codex" / "sessions"
        model = None
        try:
            for path in sessions.rglob("rollout-*.jsonl"):
                if not path.name.endswith(f"-{self.session_id}.jsonl"):
                    continue
                with path.open(encoding="utf-8") as records:
                    for line in records:
                        if "turn_context" not in line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if record.get("type") == "turn_context":
                            model = record.get("payload", {}).get("model")
                break
        except OSError:
            return None
        return model if isinstance(model, str) and re.fullmatch(r"[a-zA-Z0-9._:/-]{1,128}", model) else None

    async def launch(self, *args):
        workspace = self.prepare_home()
        binary = Path(__file__).resolve().parent / "node_modules" / ".bin" / "codex"
        # Keep Telegram and OpenRouter credentials out of the CLI environment.
        env = {"HOME": str(workspace.parent), "CODEX_HOME": str(workspace.parent / ".codex"),
               "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}
        return await asyncio.create_subprocess_exec(
            str(binary), *args, cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )

    async def usage(self) -> str:
        try:
            process = await self.launch("app-server", "--listen", "stdio://")
        except OSError:
            return "Codex unavailable. Check the CLI installation and codex-auth.json on Render."

        async def read_limits():
            requests = [
                {"id": 1, "method": "initialize", "params": {
                    "clientInfo": {"name": "telegram_ai_bridge", "version": BOT_VERSION}
                }},
                {"method": "initialized"},
                {"id": 2, "method": "account/rateLimits/read"},
            ]
            for request in requests:
                process.stdin.write(json.dumps(request).encode() + b"\n")
                await process.stdin.drain()
                if "id" not in request:
                    continue
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        raise EOFError
                    response = json.loads(line)
                    if response.get("id") == request["id"]:
                        break
                if "error" in response:
                    return "Codex could not read usage. Check your ChatGPT sign-in and try again."
            return format_usage(response["result"])

        try:
            return await asyncio.wait_for(read_limits(), 20)
        except (OSError, EOFError, ValueError, KeyError, TypeError, OverflowError):
            return "Codex usage unavailable. Try again later."
        finally:
            if process.returncode is None:
                process.kill()
            await process.wait()

    async def query(self, prompt: str) -> str:
        args = ["exec", "--json", "--skip-git-repo-check"]
        if self.session_id:
            args.extend(["resume", self.session_id])
        if self.selected_model:
            args.extend(["--model", self.selected_model])
        if self.effort:
            args.extend(["--effort", self.effort])
        args.append("-")
        try:
            process = await self.launch(*args)
        except FileNotFoundError:
            return "Codex unavailable. Check the CLI installation and codex-auth.json on Render."
        except OSError:
            return "Codex CLI unavailable. Check the Render build command."
        try:
            output, errors = await asyncio.wait_for(process.communicate(prompt.encode()), 120)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if process.returncode is None:
                process.kill()
                await process.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            return "Codex timed out after 120 seconds. Try a shorter request."

        answer = None
        session_id = self.session_id
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "thread.started":
                session_id = event["thread_id"]
            if event.get("type") == "item.completed":
                item = event["item"]
                if item.get("type") == "agent_message":
                    answer = item.get("text")
        if process.returncode == 0 and answer:
            self.session_id = session_id
            return answer
        # Avoid sending raw diagnostics, which can include credentials.
        diagnostic = (output + errors).lower()
        if b"401" in diagnostic or b"refresh token" in diagnostic or b"unauthorized" in diagnostic:
            return "Codex sign-in expired. Refresh the Render codex-auth.json secret."
        if b"429" in diagnostic or b"usage limit" in diagnostic:
            return "Codex usage limit reached. Check your ChatGPT Codex usage."
        return "Codex couldn’t complete this request. Try /new to start a fresh conversation."


codex_chat = CodexChat()
MODE_BUTTONS = {
    "🤖 Codex": "/codex", "✨ Gemini": "/gemini", "🌐 OpenRouter": "/openrouter",
    "🔎 Model": "/model", "⚙️ Change model": "/models", "🆕 New chat": "/new",
    "🧠 Effort": "/effort",
    "📊 Usage": "/usage",
}
EFFORT_LEVELS = {"default": "Default", "low": "Low", "medium": "Medium", "high": "High", "xhigh": "Extra high", "max": "Max"}
CODEX_MODELS = ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")
MODE_KEYBOARD = ReplyKeyboardMarkup(
    [list(MODE_BUTTONS)[:3], list(MODE_BUTTONS)[3:5], list(MODE_BUTTONS)[5:]],
    resize_keyboard=True, is_persistent=True
)


def is_codex_owner(update: Update) -> bool:
    return (ALLOWED_USER_ID > 0 and update.effective_user.id == ALLOWED_USER_ID
            and update.effective_chat.type == "private")


def mode_keyboard(update: Update):
    return MODE_KEYBOARD if is_codex_owner(update) else None


async def choose_effort(update: Update, context: ContextTypes.DEFAULT_TYPE):
    callback = update.callback_query
    provider, level = callback.data.split(":", 1)
    if not is_codex_owner(update) or level not in EFFORT_LEVELS:
        await callback.answer("Selection unavailable.")
        return
    await callback.answer()
    chat = gemini_chat if provider == "gemini_effort" else codex_chat
    async with chat.lock:
        if chat is gemini_chat and chat.selected_model and level not in chat.models.get(chat.selected_model, {}):
            await callback.edit_message_text("Choose an effort available for this model.")
            return
        chat.effort = None if level == "default" else level
        name = "Gemini" if chat is gemini_chat else "Codex"
        await callback.edit_message_text(f"{name} reasoning effort: {EFFORT_LEVELS[level]}.")


async def choose_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    callback = update.callback_query
    provider, model = callback.data.split(":", 1)
    chat = gemini_chat if provider == "gemini_model" else codex_chat
    models = (*gemini_chat.models, "default") if chat is gemini_chat else CODEX_MODELS
    if not is_codex_owner(update) or model not in models:
        await callback.answer("Selection unavailable.")
        return
    await callback.answer()
    async with chat.lock:
        if chat is gemini_chat:
            chat.select_model(None if model == "default" else model)
        else:
            chat.selected_model = model
        codex_chat.enabled = chat is codex_chat
        gemini_chat.enabled = chat is gemini_chat
        await callback.edit_message_text(f"Next message will use {model}.")


async def codex_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_codex_owner(update):
        await update.message.reply_text("This requires a private chat and a matching ALLOWED_USER_ID.")
        return
    text = update.message.text.strip()
    command, _, prompt = MODE_BUTTONS.get(text, text).partition(" ")
    command = command.split("@")[0].lower()
    if command == "/agylogin":
        async with gemini_chat.lock:
            await gemini_chat.cancel_login()
            await update.message.reply_text(await gemini_chat.login_link(), disable_web_page_preview=True)
        return
    if command == "/openrouter":
        codex_chat.enabled = gemini_chat.enabled = False
        await update.message.reply_text("OpenRouter mode. Send your next message.", reply_markup=MODE_KEYBOARD)
        return
    if command in ("/codex", "/gemini"):
        codex_chat.enabled = command == "/codex"
        gemini_chat.enabled = command == "/gemini"
    chat = gemini_chat if gemini_chat.enabled else codex_chat
    name = "Gemini" if chat is gemini_chat else "Codex"
    async with chat.lock:
        if command == "/usage":
            status = await update.message.reply_text(f"Checking {name} usage...", reply_markup=MODE_KEYBOARD)
            await deliver_reply(update, status, await chat.usage())
            return
        if command == "/effort":
            levels = list(EFFORT_LEVELS)[:-1]
            if chat is gemini_chat and chat.selected_model:
                levels = chat.models[chat.selected_model]
            choices = [[InlineKeyboardButton(label, callback_data=f"{name.lower()}_effort:{level}")]
                       for level, label in EFFORT_LEVELS.items()
                       if level in levels]
            await update.message.reply_text(
                f"Choose reasoning effort for {name}. Supported levels depend on the model.",
                reply_markup=InlineKeyboardMarkup(choices)
            )
            return
        if command == "/models":
            models = CODEX_MODELS
            if chat is gemini_chat:
                await chat.refresh_models()
                models = ("default", *chat.models)
            choices = [[InlineKeyboardButton("Antigravity default" if model == "default" else model,
                                             callback_data=f"{name.lower()}_model:{model}")]
                       for model in models]
            await update.message.reply_text(
                f"Choose a {name} model for your next message. Availability depends on your plan.",
                reply_markup=InlineKeyboardMarkup(choices)
            )
            return
        if command == "/model":
            model = gemini_chat.last_model if chat is gemini_chat else await asyncio.to_thread(codex_chat.session_model)
            if model:
                message = f"Last {name} model: {model}"
            elif chat.session_id:
                message = f"{name} did not record a model name for this session."
            else:
                message = f"Send a {name} message first, then use /model."
            message += f"\nSelected for next turn: {chat.selected_model or 'Antigravity default'}"
            message += f"\nReasoning effort: {EFFORT_LEVELS[chat.effort or 'default']}"
            await update.message.reply_text(message, reply_markup=MODE_KEYBOARD)
            return
        chat.enabled = True
        if command == "/new":
            chat.session_id = None
            if chat is gemini_chat:
                chat.last_model = None
        if not prompt.strip():
            await update.message.reply_text(
                f"{name} mode. Send a message or use /new for a fresh chat.", reply_markup=MODE_KEYBOARD
            )
            return
        context.application.create_task(send_agent_reply(update, prompt.strip(), chat), update=update)


async def send_agent_reply(update: Update, prompt: str, chat):
    name = "Gemini" if chat is gemini_chat else "Codex"
    status = await update.message.reply_text(f"{name} is thinking...", reply_markup=MODE_KEYBOARD)
    async with chat.lock:
        reply = await chat.query(prompt)
    await deliver_reply(update, status, reply)


# --- 6. Telegram Handlers ---

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not is_authorized(user_id):
        await update.message.reply_text(f"⛔ Unauthorized. Your User ID is: `{user_id}`", parse_mode="Markdown")
        return

    keyboard = mode_keyboard(update)
    mode_hint = "Use the buttons below to switch providers, choose a Codex model, or start a fresh chat.\n\n" if keyboard else ""
    await update.message.reply_text(
        f"👋 **Bot connected!** [Bot `{BOT_VERSION}`]\n\n"
        "Send me any prompt to begin. Multi-part prompts are buffered until all parts arrive.\n\n"
        f"{mode_hint}"
        "💡 *If ever stuck on an incomplete multi-part prompt, send `/restart` to reset the buffer.*",
        parse_mode="Markdown",
        reply_markup=keyboard
    )

async def restart(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /restart or /reset to clear buffered parts."""
    user_id = update.effective_user.id
    if not is_authorized(user_id):
        await update.message.reply_text(f"⛔ Unauthorized. Your User ID is: `{user_id}`", parse_mode="Markdown")
        return
    await aggregator.reset_user(user_id)
    await update.message.reply_text(
        f"🔄 **Buffer reset!** All pending parts cleared.\n"
        f"Ready for new messages. [Bot {BOT_VERSION}]",
        parse_mode="Markdown"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.lstrip()
    if text.strip() in MODE_BUTTONS:
        await codex_command(update, context)
        return
    if ((codex_chat.enabled or gemini_chat.enabled) and is_codex_owner(update)
            and not text.startswith(("[MODEL:", "[PART "))):
        chat = gemini_chat if gemini_chat.enabled else codex_chat
        context.application.create_task(send_agent_reply(update, text, chat), update=update)
        return
    await aggregator.handle_incoming(update, context)


if __name__ == "__main__":
    # Start Render keep-alive health check server
    threading.Thread(target=run_dummy_server, daemon=True).start()

    # Start Telegram bot
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("restart", restart))
    app.add_handler(CommandHandler("reset", restart))
    app.add_handler(CommandHandler(["codex", "gemini", "agylogin", "openrouter", "new", "model", "models", "effort", "usage"], codex_command))
    app.add_handler(CallbackQueryHandler(choose_effort, pattern=r"^(codex|gemini)_effort:"))
    app.add_handler(CallbackQueryHandler(choose_model, pattern=r"^(codex|gemini)_model:"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling()
