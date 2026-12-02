"""ADMIN-only user management: list, create, update role/status/name, reset password."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_roles
from app.core.errors import AppError
from app.core.security import hash_password
from app.models.enums import UserRole
from app.models.user import User
from app.schemas.auth import UserPublic

router = APIRouter()

AdminUser = Annotated[User, Depends(require_roles(UserRole.ADMIN))]

_PASSWORD_FIELD = Field(min_length=10, max_length=256)


class UserCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = _PASSWORD_FIELD
    role: UserRole = UserRole.OPERATOR


class UserUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    role: UserRole | None = None
    is_active: bool | None = None


class PasswordResetRequest(BaseModel):
    password: str = _PASSWORD_FIELD


def _get_user_or_404(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise AppError(status_code=404, code="USER_NOT_FOUND", message="Kullanıcı bulunamadı.")
    return user


def _active_admin_count(db: Session) -> int:
    return int(
        db.execute(
            select(func.count(User.id)).where(
                User.role == UserRole.ADMIN.value, User.is_active.is_(True)
            )
        ).scalar_one()
    )


@router.get("", response_model=list[UserPublic])
def list_users(_admin: AdminUser, db: Annotated[Session, Depends(get_db)]) -> list[UserPublic]:
    rows = db.execute(select(User).order_by(User.created_at.asc(), User.id.asc())).scalars().all()
    return [UserPublic.model_validate(u) for u in rows]


@router.post("", response_model=UserPublic, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreateRequest, _admin: AdminUser, db: Annotated[Session, Depends(get_db)]
) -> UserPublic:
    user = User(
        name=payload.name.strip(),
        email=payload.email.strip().lower(),
        password_hash=hash_password(payload.password),
        role=payload.role.value,
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise AppError(
            status_code=409,
            code="EMAIL_TAKEN",
            message="Bu e-posta adresiyle kayıtlı bir kullanıcı zaten var.",
        ) from exc
    db.refresh(user)
    return UserPublic.model_validate(user)


@router.patch("/{user_id}", response_model=UserPublic)
def update_user(
    user_id: int,
    payload: UserUpdateRequest,
    admin: AdminUser,
    db: Annotated[Session, Depends(get_db)],
) -> UserPublic:
    user = _get_user_or_404(db, user_id)
    demotes = payload.role is not None and payload.role != UserRole.ADMIN
    deactivates = payload.is_active is False

    if user.id == admin.id and (demotes or deactivates):
        raise AppError(
            status_code=409,
            code="CANNOT_MODIFY_SELF",
            message="Kendi yönetici yetkinizi kaldıramaz veya hesabınızı kapatamazsınız.",
        )
    if (
        user.role == UserRole.ADMIN.value
        and user.is_active
        and (demotes or deactivates)
        and _active_admin_count(db) <= 1
    ):
        raise AppError(
            status_code=409,
            code="LAST_ADMIN",
            message="Sistemde en az bir aktif yönetici kalmalıdır.",
        )

    if payload.name is not None:
        user.name = payload.name.strip()
    if payload.role is not None:
        user.role = payload.role.value
    if payload.is_active is not None:
        user.is_active = payload.is_active
    db.commit()
    db.refresh(user)
    return UserPublic.model_validate(user)


@router.post("/{user_id}/password", response_model=UserPublic)
def reset_password(
    user_id: int,
    payload: PasswordResetRequest,
    _admin: AdminUser,
    db: Annotated[Session, Depends(get_db)],
) -> UserPublic:
    user = _get_user_or_404(db, user_id)
    user.password_hash = hash_password(payload.password)
    db.commit()
    db.refresh(user)
    return UserPublic.model_validate(user)
