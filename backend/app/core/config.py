"""Application settings loaded from environment variables and root .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

REPO_ROOT = Path(__file__).resolve().parents[3]
_DEV_DEFAULT_JWT_SECRET = "dev-only-insecure-secret-change-in-production-32b"


class Settings(BaseSettings):
    """Central configuration for the RoadGuard backend."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    app_name: str = "roadguard-backend"
    app_version: str = "0.1.0"
    environment: str = "development"
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "roadguard"
    postgres_user: str = "roadguard"
    postgres_password: str | None = None
    database_url: str = ""
    test_database_url: str | None = None
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"
    storage_root: str = "./storage"
    max_image_upload_mb: int = 20
    max_video_upload_mb: int = 250
    min_free_disk_mb: int = 512
    max_pending_jobs_per_user: int = 5
    worker_stale_lock_seconds: int = 120
    default_max_job_attempts: int = 3
    priority_config_path: str = "./config/priority.yaml"
    model_weights_path: str = "./models/weights/rdd2022-yolov8s.pt"
    model_classes_config_path: str = "./vision/configs/model_classes.yaml"
    vision_device: str = "auto"
    # Optional class-wise fusion (e.g. crack model + pothole specialist); overrides the
    # single model_weights_path/model_classes_config_path pair when set.
    vision_fusion_config_path: str | None = None
    vision_min_track_frames: int = 3
    # Shared secret for the phone GPS logger (GPSLogger 'custom URL'); empty = live GPS off.
    gps_ingest_token: str | None = None
    # Phone stream latency to the worker (remote/Tailscale ~800-1500 ms; hotspot ~0).
    # Camera detections are located at detected_at minus this, matching phone GPS time.
    live_stream_delay_ms: int = Field(default=0, ge=0, le=10_000)
    # Save the annotated live camera view as MP4 (storage/recordings) for later playback.
    live_record_video: bool = True
    live_record_fps: int = Field(default=15, ge=1, le=30)
    # Also keep the unannotated camera frames (session_<id>_raw_partNNN.mp4) as field data for
    # evaluating and retraining the detectors; not shown in the UI. Needs live_record_video.
    live_record_raw: bool = True
    worker_poll_interval_seconds: float = 1.0
    worker_heartbeat_every_n_frames: int = 5
    worker_stale_check_interval_seconds: float = 30.0

    jwt_secret_key: str = _DEV_DEFAULT_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    login_max_failures: int = 5
    login_max_failures_per_ip: int = 30
    login_lockout_seconds: int = 900
    delete_uploads_after_processing: bool = True
    auth_cookie_name: str = "roadguard_session"
    auth_cookie_secure: bool = False
    csrf_cookie_name: str = "roadguard_csrf"
    csrf_header_name: str = "X-CSRF-Token"

    seed_admin_email: str = "admin@roadguard.org"
    seed_admin_name: str = "Sistem Yöneticisi"
    seed_admin_password: str | None = None

    @model_validator(mode="after")
    def validate_and_resolve(self) -> "Settings":
        """Resolve database_url and enforce production JWT secret hygiene."""
        if not self.database_url.strip():
            self.database_url = URL.create(
                drivername="postgresql+psycopg",
                username=self.postgres_user,
                password=self.postgres_password or "change-me",
                host=self.postgres_host,
                port=self.postgres_port,
                database=self.postgres_db,
            ).render_as_string(hide_password=False)
        else:
            self.database_url = self.database_url.strip()

        if self.environment.strip().lower() == "production":
            if (
                self.jwt_secret_key == _DEV_DEFAULT_JWT_SECRET
                or len(self.jwt_secret_key.strip()) < 32
            ):
                raise ValueError(
                    "JWT_SECRET_KEY must be set to at least 32 characters in production."
                )
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        """Return non-empty CORS origins parsed from comma-separated string."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_storage_root(self) -> Path:
        """Resolve storage root path relative to the repository root."""
        return self._resolve_repo_path(self.storage_root)

    @property
    def resolved_model_weights_path(self) -> Path:
        """Resolve YOLO weights path relative to the repository root."""
        return self._resolve_repo_path(self.model_weights_path)

    @property
    def resolved_model_classes_config_path(self) -> Path:
        """Resolve model class mapping YAML path relative to the repository root."""
        return self._resolve_repo_path(self.model_classes_config_path)

    @property
    def resolved_fusion_config_path(self) -> Path | None:
        if not self.vision_fusion_config_path:
            return None
        return self._resolve_repo_path(self.vision_fusion_config_path)

    @property
    def resolved_priority_config_path(self) -> Path:
        """Resolve priority scoring YAML path relative to the repository root."""
        return self._resolve_repo_path(self.priority_config_path)

    @staticmethod
    def _resolve_repo_path(raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (REPO_ROOT / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
