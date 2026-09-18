"""Login, session, CSRF, and lockout for the single admin user.

No username: one operator, one password hash, taken from the environment.
This module has no database access at all -- it exists only to say yes or
no to a password and to remember that answer in a signed session cookie.
"""

import base64
import binascii
import hmac
import secrets
import threading
import time
from dataclasses import dataclass

from flask import session
from werkzeug.security import check_password_hash

MAX_FAILURES = 5
LOCKOUT_SECONDS = 15 * 60

CSRF_SESSION_KEY = "_csrf_token"


def decode_password_hash(encoded: str) -> str:
    """Undo the base64 wrapping from `hash_password.py`.

    Werkzeug's own hash format is `method$salt$hash`; storing that literally
    in `.env` breaks under Docker Compose, which treats `$` as the start of
    a variable reference and truncates the value at the first one it can't
    resolve. Wrapping it in base64 keeps `.env` plain ASCII with no `$`.
    """
    try:
        return base64.urlsafe_b64decode(encoded.encode()).decode()
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise ValueError(
            "AUTHGATE_PASSWORD_HASH is not valid base64. Regenerate it with "
            "`python -m authgate.hash_password`."
        ) from exc


def verify_password(password_hash: str, submitted: str) -> bool:
    """Constant-time against the stored hash. Never touches the plaintext hash."""
    if not submitted:
        return False
    return check_password_hash(password_hash, submitted)


class LoginLimiter:
    """Locks out an address after repeated failed logins.

    In-memory and per-process: it resets on restart and isn't shared across
    workers. That's fine for a single admin behind Caddy -- run this service
    with one worker (see the Dockerfile) so the count means what it says.
    """

    def __init__(self, max_failures: int = MAX_FAILURES, lockout_seconds: int = LOCKOUT_SECONDS):
        self.max_failures = max_failures
        self.lockout_seconds = lockout_seconds
        self._lock = threading.Lock()
        self._state: dict[str, tuple[int, float]] = {}  # key -> (failures, locked_until)

    def retry_after(self, key: str) -> int:
        """Seconds until `key` may try again, or 0 if it isn't locked out."""
        with self._lock:
            _, locked_until = self._state.get(key, (0, 0.0))
            remaining = locked_until - time.monotonic()
            return max(0, round(remaining))

    def record_failure(self, key: str) -> None:
        with self._lock:
            failures, _ = self._state.get(key, (0, 0.0))
            failures += 1
            locked_until = 0.0
            if failures >= self.max_failures:
                locked_until = time.monotonic() + self.lockout_seconds
            self._state[key] = (failures, locked_until)

    def record_success(self, key: str) -> None:
        with self._lock:
            self._state.pop(key, None)


def csrf_token() -> str:
    token = session.get(CSRF_SESSION_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        session[CSRF_SESSION_KEY] = token
    return token


def csrf_valid(submitted: str | None) -> bool:
    expected = session.get(CSRF_SESSION_KEY)
    if not expected or not submitted:
        return False
    return hmac.compare_digest(expected, submitted)


@dataclass
class Config:
    password_hash: str
    secret_key: str
    secure_cookies: bool
    session_hours: float
