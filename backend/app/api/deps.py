"""FastAPI request dependencies for DB sessions, authentication, and RBAC."""

from collections.abc import Callable, Generator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import decode_access_token
from app.db.session import create_db_engine, create_session_factory
from app.models.enums import UserRole
from app.models.user import User


def get_settings_dep(request: Request) -> Settings:
    """Return active Settings from app state or cached defaults."""
    app_settings = getattr(request.app.state, "settings", None)
    if isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


def get_db(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> Generator[Session, None, None]:
    """Yield a SQLAlchemy Session per request and roll back cleanly on failure."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        engine = create_db_engine(settings.database_url)
        session_factory = create_session_factory(engine)
        request.app.state.engine = engine
        request.app.state.session_factory = session_factory

    session: Session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_current_user(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> User:
    """Authenticate the current user from the httpOnly JWT session cookie."""
    token = request.cookies.get(settings.auth_cookie_name)
    if not token:
        raise AppError(
            status_code=401,
            code="NOT_AUTHENTICATED",
            message="Bu işlem için oturum açmanız gerekiyor.",
        )

    payload = decode_access_token(token, settings)
    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError) as exc:
        raise AppError(
            status_code=401,
            code="INVALID_TOKEN",
            message="Oturum bilgisi geçersiz.",
        ) from exc

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise AppError(
            status_code=401,
            code="INVALID_TOKEN",
            message="Kullanıcı oturumu geçersiz veya hesap devre dışı.",
        )
    return user


def require_roles(*allowed_roles: UserRole) -> Callable[[User], User]:
    """Return a dependency enforcing that the authenticated user has one of allowed_roles."""
    allowed_values = {role.value for role in allowed_roles}

    def _check_role(current_user: Annotated[User, Depends(get_current_user)]) -> User:
        if current_user.role not in allowed_values:
            raise AppError(
                status_code=403,
                code="FORBIDDEN",
                message="Bu işlem için gerekli yetkiye sahip değilsiniz.",
            )
        return current_user

    return _check_role
