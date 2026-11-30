"""Idempotent initial admin user seed helper and CLI entrypoint."""

import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import create_db_engine, create_session_factory
from app.models.enums import UserRole
from app.models.user import User


def seed_admin_user(
    session: Session,
    *,
    email: str,
    name: str,
    password: str,
) -> tuple[User, bool]:
    """Create the initial ADMIN user if no user with `email` exists yet."""
    normalized_email = email.strip().lower()
    existing = session.execute(
        select(User).where(User.email == normalized_email)
    ).scalar_one_or_none()
    if existing is not None:
        return existing, False

    user = User(
        name=name.strip(),
        email=normalized_email,
        password_hash=hash_password(password),
        role=UserRole.ADMIN.value,
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user, True


def main() -> int:
    """Run admin user seed using environment settings."""
    settings = get_settings()
    if not settings.seed_admin_password or settings.seed_admin_password == "change-me":
        print(
            "SEED_ADMIN_PASSWORD must be set to a non-placeholder password in .env.",
            file=sys.stderr,
        )
        return 1

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            user, created = seed_admin_user(
                session,
                email=settings.seed_admin_email,
                name=settings.seed_admin_name,
                password=settings.seed_admin_password,
            )
            action = "created" if created else "already exists"
            print(f"Admin user '{user.email}' {action} (id={user.id}).")
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
