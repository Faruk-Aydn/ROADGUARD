"""Authentication routes using JWT inside an httpOnly cookie."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_settings_dep
from app.core.config import Settings
from app.core.csrf import generate_csrf_token
from app.core.errors import AppError
from app.core.rate_limit import LoginRateLimiter
from app.core.security import create_access_token, verify_password_or_dummy
from app.models.user import User
from app.schemas.auth import AuthMessageResponse, LoginRequest, UserPublic

router = APIRouter()


def get_login_limiter(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> LoginRateLimiter:
    limiter = getattr(request.app.state, "login_limiter", None)
    if limiter is None:
        limiter = LoginRateLimiter(
            max_failures=settings.login_max_failures,
            max_failures_per_ip=settings.login_max_failures_per_ip,
            window_seconds=float(settings.login_lockout_seconds),
        )
        request.app.state.login_limiter = limiter
    return limiter


@router.post("/login", response_model=UserPublic)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    limiter: Annotated[LoginRateLimiter, Depends(get_login_limiter)],
) -> UserPublic:
    """Authenticate user credentials and issue an httpOnly JWT session cookie."""
    normalized_email = payload.email.strip().lower()
    client_ip = request.client.host if request.client else "unknown"
    retry_after = limiter.retry_after(client_ip, normalized_email)
    if retry_after is not None:
        raise AppError(
            status_code=429,
            code="TOO_MANY_LOGIN_ATTEMPTS",
            message="Çok fazla başarısız giriş denemesi. Lütfen daha sonra tekrar deneyin.",
            details={"retry_after_seconds": retry_after},
        )

    user = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()

    if not verify_password_or_dummy(payload.password, user.password_hash if user else None):
        limiter.record_failure(client_ip, normalized_email)
        raise AppError(
            status_code=401,
            code="INVALID_CREDENTIALS",
            message="E-posta adresi veya parola hatalı.",
        )

    if not user.is_active:
        raise AppError(
            status_code=403,
            code="ACCOUNT_DISABLED",
            message="Kullanıcı hesabı devre dışı bırakılmış.",
        )

    assert user is not None
    limiter.reset(client_ip, normalized_email)
    token = create_access_token(user.id, user.role, settings)
    csrf_token = generate_csrf_token()
    max_age = settings.jwt_expire_minutes * 60
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.auth_cookie_secure,
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=csrf_token,
        httponly=False,
        samesite="lax",
        secure=settings.auth_cookie_secure,
        max_age=max_age,
        path="/",
    )
    return UserPublic.model_validate(user)


@router.post("/logout", response_model=AuthMessageResponse)
def logout(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AuthMessageResponse:
    """Clear both the httpOnly session cookie and CSRF token cookie."""
    response.delete_cookie(key=settings.auth_cookie_name, path="/")
    response.delete_cookie(key=settings.csrf_cookie_name, path="/")
    return AuthMessageResponse(message="Oturum kapatıldı.")


@router.get("/me", response_model=UserPublic)
def get_me(current_user: Annotated[User, Depends(get_current_user)]) -> UserPublic:
    """Return the currently authenticated user's profile."""
    return UserPublic.model_validate(current_user)
