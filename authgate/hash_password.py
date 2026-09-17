"""Generate a value for AUTHGATE_PASSWORD_HASH.

    python -m authgate.hash_password

Prompts twice (no echo) and prints a hash. Never logs or stores the
plaintext -- put the printed hash in .env, not the password itself.

The output is base64, not werkzeug's raw `method$salt$hash` -- Docker
Compose treats `$` in `.env` as the start of a variable reference (and
silently drops the rest of the line if it doesn't resolve), which would
otherwise truncate the hash. See auth.py's decode_password_hash().
"""

import base64
import getpass

from werkzeug.security import generate_password_hash


def main() -> None:
    password = getpass.getpass("Password: ")
    confirm = getpass.getpass("Confirm password: ")
    if not password:
        raise SystemExit("Password must not be empty.")
    if password != confirm:
        raise SystemExit("Passwords did not match.")
    raw_hash = generate_password_hash(password)
    print(base64.urlsafe_b64encode(raw_hash.encode()).decode())


if __name__ == "__main__":
    main()
