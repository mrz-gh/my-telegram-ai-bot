"""Google Antigravity CLI integration for the private Telegram chat."""

import asyncio
import json
import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from agy_storage import KeyringBackup, KeyringBackupError


LOGIN_PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="referrer" content="no-referrer">
<title>Antigravity sign-in</title>
<h1>Antigravity sign-in</h1>
<p id="status">Checking your sign-in link…</p>
<a id="google" hidden target="_blank" rel="noopener noreferrer">Sign in with Google</a>
<form id="form" hidden>
  <p>Paste the authorization code from Google here.</p>
  <input id="code" type="password" autocomplete="off" required>
  <button>Finish sign-in</button>
</form>
<script>
const token = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
const statusLine = document.getElementById("status");
const google = document.getElementById("google");
const form = document.getElementById("form");
const code = document.getElementById("code");
async function exchange(value) {
  const response = await fetch(location.pathname, {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({token, code: value}), cache: "no-store"
  });
  const result = await response.json();
  statusLine.textContent = result.message;
  if (result.url) {
    google.href = result.url;
    google.hidden = false;
    form.hidden = false;
  }
}
form.onsubmit = event => {
  event.preventDefault();
  form.hidden = google.hidden = true;
  const value = code.value.trim();
  code.value = "";
  exchange(value).catch(() => statusLine.textContent = "Request failed. Request a new link.");
};
exchange("").catch(() => statusLine.textContent = "Request failed. Request a new link.");
</script>"""


class GeminiChat:
    def __init__(self):
        self.enabled = False
        self.session_id = None
        self.selected_model = None
        self.effort = None
        self.models = {}
        self.last_model = None
        self.home = None
        self.login = None
        self.pending = None
        self.expiry = None
        self.bus = None
        self.keyring = None
        self.backup = None
        self.lock = asyncio.Lock()

    async def start_keyring(self, env):
        """Start a private, disposable Secret Service when Linux has no session bus."""
        if "DBUS_SESSION_BUS_ADDRESS" in env and not self.backup.cipher:
            return
        if not shutil.which("dbus-daemon", path=env["PATH"]) or not shutil.which("gnome-keyring-daemon", path=env["PATH"]):
            if self.backup.cipher:
                raise KeyringBackupError("Login backup requires D-Bus and GNOME Keyring. Check the Render build.")
            return
        if self.bus is None or self.bus.returncode is not None:
            runtime = Path(self.home.name) / "runtime"
            runtime.mkdir(mode=0o700, exist_ok=True)
            env["XDG_RUNTIME_DIR"] = str(runtime)
            env.pop("DBUS_SESSION_BUS_ADDRESS", None)
            self.backup.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.bus = await asyncio.create_subprocess_exec(
                "dbus-daemon", "--session", "--nofork", "--print-address=1", env=env,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
            self.address = (await asyncio.wait_for(self.bus.stdout.readline(), 5)).decode().strip()
            if not self.address:
                self.bus = None
                raise OSError("No session bus")
            env["DBUS_SESSION_BUS_ADDRESS"] = self.address
            self.keyring = await asyncio.create_subprocess_exec(
                "gnome-keyring-daemon", "--unlock", "--components=secrets", env=env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL
            )
            self.keyring.stdin.write(self.backup.password.encode())
            self.keyring.stdin.close()
            await asyncio.wait_for(self.keyring.wait(), 10)
            if self.keyring.returncode:
                self.bus.terminate()
                await self.bus.wait()
                raise OSError("Keyring failed")
        env["DBUS_SESSION_BUS_ADDRESS"] = self.address
        env["XDG_RUNTIME_DIR"] = str(Path(self.home.name) / "runtime")

    async def launch(self, *args):
        if self.home is None:
            self.home = tempfile.TemporaryDirectory(prefix="telegram-agy-")
        home = Path(self.home.name)
        if self.backup is None:
            backup = KeyringBackup(home / ".local" / "share" / "keyrings")
            await asyncio.to_thread(backup.restore)
            self.backup = backup
        workspace = home / "chat"
        workspace.mkdir(exist_ok=True)
        env = {"HOME": str(home), "XDG_DATA_HOME": str(home / ".local" / "share"),
               "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}
        tools = Path(__file__).resolve().parent / "bin"
        local = tools / "keyring"
        if local.is_dir():
            env["PATH"] = f"{local}/usr/bin:{env['PATH']}"
            env["LD_LIBRARY_PATH"] = f"{local}/usr/lib/x86_64-linux-gnu:{local}/lib/x86_64-linux-gnu"
        for key in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
            if key in os.environ:
                env[key] = os.environ[key]
        await self.start_keyring(env)
        binary = tools / "agy"
        return await asyncio.create_subprocess_exec(
            str(binary), *args, cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )

    async def run(self, *args, data=b"", timeout=25):
        process = await self.launch(*args)
        try:
            output, _ = await asyncio.wait_for(process.communicate(data), timeout)
            if process.returncode == 0 and self.backup.cipher:
                await asyncio.to_thread(self.backup.save)
            return process.returncode, output.decode("utf-8", errors="replace")
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    async def refresh_models(self):
        """Read exact model slugs from this installation, including effort variants."""
        try:
            status, output = await self.run("models")
        except (OSError, TimeoutError, KeyringBackupError):
            return False
        if status:
            return False
        models = {}
        for line in re.sub(r"\x1b\[[0-9;]*m", "", output).splitlines():
            match = re.search(r"\b(gemini-[a-z0-9.-]+)\b", line)
            if not match:
                continue
            slug = match.group(1)
            family, _, level = slug.rpartition("-")
            if level not in ("low", "medium", "high", "xhigh", "max"):
                family, level = slug, "default"
            if len(family) <= 48:
                models.setdefault(family, {})[level] = slug
        self.models = models
        return bool(models)

    def select_model(self, family):
        self.selected_model = family
        if not family:
            self.effort = None
            return
        choices = self.models[family]
        if self.effort not in choices:
            self.effort = "medium" if "medium" in choices else next(iter(choices))

    async def query(self, prompt):
        slug = self.models.get(self.selected_model, {}).get(self.effort)
        args = ["--input-format", "stream-json", "--output-format", "stream-json",
                "--sandbox", "--mode", "default"]
        if slug:
            args.extend(["--model", slug])
        elif self.effort:
            args.extend(["--effort", self.effort])
        if self.session_id:
            args.extend(["--conversation", self.session_id])
        data = json.dumps({"event": "user", "message": {"content": prompt}}).encode() + b"\n"
        try:
            status, output = await self.run(*args, data=data, timeout=120)
            model = slug or "Antigravity default"
            for line in output.splitlines():
                if not line.startswith("{"):
                    continue
                event = json.loads(line)
                if event.get("event") == "init":
                    model = event.get("init", {}).get("model") or event.get("model") or model
                if event.get("event") == "result":
                    result = event["result"]
                    if status == 0 and result.get("response") and result.get("status") != "ERROR":
                        self.session_id = result.get("conversation_id")
                        self.last_model = model
                        return result["response"]
            if "authenticat" in output.lower() or "login" in output.lower():
                return "Sign in to Antigravity with /agylogin."
            if "quota" in output.lower() or "rate limit" in output.lower():
                return "Gemini quota reached. Tap Usage to check reset times."
            if "invalid model" in output.lower() and (slug or self.effort):
                self.select_model(None)
                return await self.query(prompt)
            if "invalid model" in output.lower():
                return "Antigravity rejected its default model. Tap Change model to see available choices."
        except KeyringBackupError as exc:
            return str(exc)
        except TimeoutError:
            return "Gemini timed out. Try a shorter prompt."
        except OSError:
            return "Antigravity CLI unavailable. Check the Render build."
        except (ValueError, KeyError, TypeError):
            pass
        return "Gemini could not complete this request. Check /agylogin or try a fresh chat."

    async def usage(self):
        try:
            status, output = await self.run("usage")
            if status == 0 and output.strip():
                return re.sub(r"\x1b\[[0-9;]*m", "", output).strip()
        except KeyringBackupError as exc:
            return str(exc)
        except (OSError, TimeoutError):
            pass
        return "Antigravity usage unavailable. Check your Google sign-in with /agylogin."

    async def login_link(self):
        base = os.getenv("RENDER_EXTERNAL_URL", "").rstrip("/")
        if urlsplit(base).scheme != "https":
            return "Google sign-in requires the Render HTTPS service URL."
        try:
            status, _ = await self.run("login", "--status")
            if status == 0:
                return "Antigravity is already signed in. Tap Gemini to chat."
        except KeyringBackupError as exc:
            return str(exc)
        except (OSError, TimeoutError):
            return "Antigravity CLI unavailable. Check the Render build."
        token = secrets.token_urlsafe(32)
        self.login = (token, time.monotonic() + 300, asyncio.get_running_loop())
        self.expiry = asyncio.create_task(self.expire_login())
        return f"Open this private link within 5 minutes to sign in with Google.\n{base}/agy-login#{token}"

    async def expire_login(self):
        await asyncio.sleep(300)
        async with self.lock:
            await self.cancel_login()

    async def exchange(self, token, code):
        async with self.lock:
            if not self.login or time.monotonic() > self.login[1] or not secrets.compare_digest(
                self.login[0], token
            ):
                return {"message": "Link expired. Request a new one with /agylogin."}
            if not code:
                if self.pending:
                    return {"message": "This link has already been opened. Use /agylogin for a new one."}
                process = await self.launch("login", "--no-browser")
                self.pending = process
                try:
                    async with asyncio.timeout(15):
                        while line := await process.stdout.readline():
                            match = re.search(rb"https://accounts\.google\.com/[^\s\x1b]+", line)
                            if match:
                                return {"url": match.group().decode(), "message": "Continue with Google."}
                except (TimeoutError, OSError):
                    pass
                await self.cancel_login()
                return {"message": "Could not start Google sign-in. Check the CLI and Linux keyring."}
            if not self.pending or not re.fullmatch(r"[!-~]{1,2048}", code):
                return {"message": "Invalid sign-in request. Use /agylogin again."}
            process = self.pending
            try:
                await asyncio.wait_for(process.communicate(code.encode() + b"\n"), 25)
                if process.returncode == 0:
                    status, _ = await self.run("login", "--status")
                    if status == 0:
                        saved = " Login backed up." if self.backup and self.backup.cipher else ""
                        return {"message": f"Signed in.{saved} Return to Telegram and tap Gemini."}
                return {"message": "Sign-in failed. Check the Linux keyring and try /agylogin again."}
            except KeyringBackupError as exc:
                return {"message": str(exc)}
            finally:
                await self.cancel_login()

    async def cancel_login(self):
        self.login = None
        if self.expiry and self.expiry is not asyncio.current_task():
            self.expiry.cancel()
        self.expiry = None
        if self.pending:
            if self.pending.returncode is None:
                self.pending.kill()
                await self.pending.wait()
            self.pending = None


gemini_chat = GeminiChat()
