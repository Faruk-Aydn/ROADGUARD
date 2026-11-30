"""Authentication routes using JWT inside an httpOnly cookie."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_settings_dep
from app.core.config import Settings
from app.core.csrf import generate_csrf_token
from app.core.errors import AppError
from app.core.security import create_access_token, verify_password
from app.models.user import User
from app.schemas.auth import AuthMessageResponse, LoginRequest, UserPublic

router = APIRouter()


@router.post("/login", response_model=UserPublic)
def login(
    payload: LoginRequest,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> UserPublic:
    """Authenticate user credentials and issue an httpOnly JWT session cookie."""
    normalized_email = payload.email.strip().lower()
    user = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()

    if user is None or not verify_password(payload.password, user.password_hash):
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
