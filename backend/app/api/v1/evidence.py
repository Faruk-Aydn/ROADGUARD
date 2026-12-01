"""Authorized, path-traversal-safe JPEG evidence streaming endpoint."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_storage_service
from app.api.v1.detections import ensure_detection_access
from app.core.errors import AppError
from app.models.detection import Detection
from app.models.evidence import Evidence
from app.models.user import User
from app.services.storage_service import StorageService

router = APIRouter()

EvidenceVariant = Literal["original", "annotated", "thumbnail"]


@router.get("/{evidence_id}/{variant}")
def get_evidence_image(
    evidence_id: int,
    variant: EvidenceVariant,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    storage_service: Annotated[StorageService, Depends(get_storage_service)],
) -> FileResponse:
    """Stream an authorized original, annotated, or thumbnail evidence JPEG safely."""
    evidence = db.get(Evidence, evidence_id)
    if evidence is None:
        raise AppError(
            status_code=404,
            code="EVIDENCE_NOT_FOUND",
            message="Kanıt kaydı bulunamadı.",
        )

    detection = db.get(Detection, evidence.detection_id)
    if detection is None:
        raise AppError(
            status_code=404,
            code="DETECTION_NOT_FOUND",
            message="İlişkili tespit kaydı bulunamadı.",
        )

    ensure_detection_access(db, detection, current_user)

    path_by_variant = {
        "original": evidence.original_image_path,
        "annotated": evidence.annotated_image_path,
        "thumbnail": evidence.thumbnail_path,
    }
    resolved_file = storage_service.resolve_relative_path(path_by_variant[variant])
    if not resolved_file.is_file():
        raise AppError(
            status_code=404,
            code="EVIDENCE_FILE_NOT_FOUND",
            message="Kanıt görsel dosyası depolama alanında bulunamadı.",
        )

    return FileResponse(
        path=resolved_file,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
