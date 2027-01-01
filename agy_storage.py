"""Encrypted backup of the bot's private Antigravity keyring, never its chats."""

import base64
import json
import os
import re
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

import certifi
import psycopg
from cryptography.fernet import Fernet, InvalidToken


class KeyringBackupError(Exception):
    """Safe to report without disclosing connection details or credential data."""


class KeyringBackup:
    def __init__(self, directory: Path):
        self.directory = directory
        self.url = os.getenv("AGY_DATABASE_URL", "").strip()
        key = os.getenv("AGY_BACKUP_KEY", "").strip()
        if bool(self.url) != bool(key):
            raise KeyringBackupError("Set both AGY_DATABASE_URL and AGY_BACKUP_KEY on Render.")
        try:
            self.cipher = Fernet(key.encode()) if key else None
        except ValueError:
            raise KeyringBackupError("Invalid AGY_BACKUP_KEY. Check the Render environment.") from None
        self.password = secrets.token_hex(32)
        self.previous = None
        self.saved = None

    def connect(self):
        # A sleeping Neon compute can take longer than the original 10s budget.
        # For a pooled Neon URL, retry against the same compute's direct endpoint.
        hostname = urlsplit(self.url).hostname or ""
        direct = re.fullmatch(r"(ep-[a-z0-9-]+)-pooler(\.[a-z0-9.-]+\.neon\.tech)", hostname)
        for attempt in range(2):
            settings = {}
            if attempt and direct:
                settings["host"] = direct.group(1) + direct.group(2)
            try:
                return psycopg.connect(
                    self.url, sslmode="verify-full", sslrootcert=certifi.where(),
                    connect_timeout=20, **settings
                )
            except psycopg.OperationalError as exc:
                if attempt or not re.search(r"timeout|timed out|connection reset|server closed", str(exc), re.I):
                    raise
                time.sleep(2)

    def restore(self):
        if not self.cipher:
            return
        try:
            with self.connect() as conn:
                conn.execute("SET LOCAL statement_timeout = '15s'")
                conn.execute("""CREATE TABLE IF NOT EXISTS agy_keyring (
                    id integer PRIMARY KEY, encrypted bytea NOT NULL
                )""")
                row = conn.execute("SELECT encrypted FROM agy_keyring WHERE id=1").fetchone()
            if not row:
                return
            payload = self.cipher.decrypt(row[0])
            state = json.loads(payload)
            files = state["files"]
            if not files or not re.fullmatch(r"[a-f0-9]{64}", state["password"]):
                raise ValueError
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            for name, encoded in files.items():
                if not re.fullmatch(r"[A-Za-z0-9_-]+\.keyring|default", name):
                    raise ValueError
                path = self.directory / name
                path.write_bytes(base64.b64decode(encoded, validate=True))
                path.chmod(0o600)
            self.password = state["password"]
            self.previous = row[0]
            self.saved = payload
        except psycopg.Error as exc:
            # Never include the raw exception or connection URL in Telegram.
            detail = str(exc).lower()
            if exc.sqlstate == "28P01" or "password authentication failed" in detail:
                message = "Neon rejected the login. Copy a fresh connection string into AGY_DATABASE_URL."
            elif exc.sqlstate == "42501" or "permission denied" in detail:
                message = "Neon denied access to the backup table. Check the database role and its permissions."
            elif "certificate" in detail or "ssl" in detail or "channel binding" in detail:
                message = "Neon TLS verification failed. Check the hostname and connection settings."
            elif exc.sqlstate == "57014":
                message = "Neon connected, but the backup query timed out. Check for database locks."
            elif "timeout" in detail or "timed out" in detail:
                message = "Neon timed out after two attempts. Check the production branch and try a direct URL from Neon Connect."
            elif "invalid" in detail or "missing" in detail or "could not translate host" in detail:
                message = "Check AGY_DATABASE_URL. Paste only the complete PostgreSQL URL from Neon Connect."
            else:
                message = "Could not access the Neon backup database. Check AGY_DATABASE_URL and the project status."
            raise KeyringBackupError(message) from None
        except InvalidToken:
            raise KeyringBackupError("A backup exists, but it cannot be decrypted. Restore the original AGY_BACKUP_KEY.") from None
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            raise KeyringBackupError("The saved keyring could not be restored. Check the backup and local storage.") from None

    def save(self):
        if not self.cipher:
            return
        try:
            files = {}
            for path in self.directory.iterdir():
                if path.is_symlink() or not path.is_file():
                    continue
                if re.fullmatch(r"[A-Za-z0-9_-]+\.keyring|default", path.name):
                    files[path.name] = base64.b64encode(path.read_bytes()).decode()
            if not any(name.endswith(".keyring") for name in files):
                raise KeyringBackupError("Google login is active, but no private keyring was found to save.")
            payload = json.dumps({"password": self.password, "files": files}, sort_keys=True).encode()
            if payload == self.saved:
                return
            encrypted = self.cipher.encrypt(payload)
            with self.connect() as conn:
                conn.execute("SET LOCAL statement_timeout = '15s'")
                # Avoid overwriting a newer login during an overlapping Render deploy.
                result = conn.execute(
                    """INSERT INTO agy_keyring (id, encrypted) VALUES (1, %s)
                    ON CONFLICT (id) DO UPDATE SET encrypted=EXCLUDED.encrypted
                    WHERE agy_keyring.encrypted = %s""",
                    (encrypted, self.previous)
                )
                if result.rowcount != 1:
                    raise KeyringBackupError("Another instance updated the Google login. Restart to restore it.")
            self.previous = encrypted
            self.saved = payload
        except (OSError, psycopg.Error):
            raise KeyringBackupError("Google login is active, but the backup failed. Check the database connection.") from None
