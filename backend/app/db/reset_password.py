"""Reset a user's password from the command line (local administration).

Usage (from backend/):
    ..\\.venv\\Scripts\\python.exe -m app.db.reset_password admin@roadguard.org

The new password is typed interactively (not echoed, not stored in shell history).
For automation, RESET_PASSWORD may be set in the environment instead.
"""

from __future__ import annotations

import getpass
import os
import sys

from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import create_db_engine, create_session_factory
from app.models.user import User

MIN_LENGTH = 10


def reset_password(email: str, password: str) -> bool:
    """Set a new password hash for `email`. Returns False when the user does not exist."""
    if len(password) < MIN_LENGTH:
        raise ValueError(f"Parola en az {MIN_LENGTH} karakter olmalıdır.")
    engine = create_db_engine(get_settings().database_url)
    try:
        with create_session_factory(engine)() as db:
            user = db.execute(
                select(User).where(User.email == email.strip().lower())
            ).scalar_one_or_none()
            if user is None:
                return False
            user.password_hash = hash_password(password)
            db.commit()
            return True
    finally:
        engine.dispose()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Kullanım: python -m app.db.reset_password <e-posta>", file=sys.stderr)
        return 2
    password = os.environ.get("RESET_PASSWORD")
    if not password:
        password = getpass.getpass("Yeni parola: ")
        if password != getpass.getpass("Yeni parola (tekrar): "):
            print("Parolalar eşleşmiyor.", file=sys.stderr)
            return 1
    try:
        changed = reset_password(args[0], password)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not changed:
        print(f"Kullanıcı bulunamadı: {args[0]}", file=sys.stderr)
        return 1
    print(f"Parola güncellendi: {args[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
