"""Browser E2E fixtures: seeded test DB + real backend (uvicorn) + built frontend (vite preview).

Runs only against TEST_DATABASE_URL (database name must end with `_test`). Needs:
    pip install -r e2e/requirements.txt && python -m playwright install chromium
    (cd frontend && npm run build)
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BACKEND = REPO / "backend"
FRONTEND = REPO / "frontend"
API_PORT = 8000  # vite.config.ts proxies /api to 127.0.0.1:8000 (preview inherits it)
WEB_PORT = 4173
E2E_EMAIL = "e2e@roadguard.org"
E2E_PASSWORD = "E2eTestPass123"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def _test_db_url() -> str:
    from sqlalchemy.engine import make_url

    from app.core.config import get_settings

    url = (os.environ.get("TEST_DATABASE_URL") or get_settings().test_database_url or "").strip()
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    if not (make_url(url).database or "").endswith("_test"):
        pytest.exit("E2E refuses to run on a database whose name does not end with _test")
    return url


def _seed(url: str) -> None:
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text

    from app.core.security import hash_password
    from app.db.session import create_db_engine, create_session_factory
    from app.models import AnalysisSession, Detection, User
    from app.models.enums import SessionStatus, UserRole

    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(cfg, "head")

    engine = create_db_engine(url)
    with create_session_factory(engine)() as db:
        for table in (
            "maintenance_records",
            "detection_status_history",
            "evidence",
            "detections",
            "analysis_sessions",
        ):
            db.execute(text(f"DELETE FROM {table}"))
        db.execute(text("DELETE FROM users WHERE email = :e"), {"e": E2E_EMAIL})
        user = User(
            name="E2E Yönetici",
            email=E2E_EMAIL,
            password_hash=hash_password(E2E_PASSWORD),
            role=UserRole.ADMIN.value,
            is_active=True,
        )
        db.add(user)
        db.flush()
        session = AnalysisSession(
            source_type="DEMO",
            source_name="e2e_yol.jpg",
            confidence_threshold=0.35,
            status=SessionStatus.COMPLETED.value,
            started_by=user.id,
        )
        db.add(session)
        db.flush()
        kinds = [
            ("POTHOLE", "pothole", "CRITICAL", 88.0),
            ("CRACK", "alligator_crack", "HIGH", 71.0),
            ("CRACK", "longitudinal_crack", "MEDIUM", 52.0),
            ("CRACK", "transverse_crack", "LOW", 24.0),
        ]
        for i in range(12):
            damage, raw, level, score = kinds[i % len(kinds)]
            db.add(
                Detection(
                    event_key=f"e2e-{session.id}-{i}",
                    session_id=session.id,
                    track_id=i,
                    damage_type=damage,
                    raw_class_name=raw,
                    confidence=0.4 + i / 40,
                    priority_score=score,
                    priority_level=level,
                    priority_breakdown={"components": {}},
                    bbox_x=10,
                    bbox_y=10,
                    bbox_width=80,
                    bbox_height=60,
                    frame_width=640,
                    frame_height=480,
                    latitude=39.9208 + (i % 4) * 0.004,
                    # 4 damage points ~440 m apart, 3 detections each ~4 m apart
                    longitude=32.8541 + (i // 4) * 0.00005,
                    detected_at=datetime.now(UTC) - timedelta(days=i),
                    source_type="DEMO",
                    source_name="e2e_yol.jpg",
                    status="PENDING",
                )
            )
        db.commit()
    engine.dispose()


def _wait_http(url: str, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Process exited early ({proc.returncode}) while waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"{url} did not come up in {timeout}s")


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.fixture(scope="session")
def base_url(tmp_path_factory: pytest.TempPathFactory) -> Generator[str, None, None]:
    url = _test_db_url()
    if not (FRONTEND / "dist" / "index.html").is_file():
        pytest.skip("frontend/dist missing: run `npm run build` in frontend/")
    for port in (API_PORT, WEB_PORT):
        if not _port_free(port):
            pytest.skip(f"Port {port} is busy (stop the dev servers first)")
    _seed(url)

    env = {
        **os.environ,
        "DATABASE_URL": url,
        "ENVIRONMENT": "test",
        "STORAGE_ROOT": str(tmp_path_factory.mktemp("storage")),
        "CORS_ORIGINS": f"http://127.0.0.1:{WEB_PORT},http://localhost:{WEB_PORT}",
    }
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(API_PORT)],
        cwd=BACKEND,
        env=env,
    )
    npm = shutil.which("npm") or "npm"
    web = subprocess.Popen(
        [
            npm,
            "run",
            "preview",
            "--",
            "--port",
            str(WEB_PORT),
            "--strictPort",
            "--host",
            "127.0.0.1",
        ],
        cwd=FRONTEND,
        env=env,
    )
    try:
        _wait_http(f"http://127.0.0.1:{API_PORT}/api/v1/system/health", api)
        _wait_http(f"http://127.0.0.1:{WEB_PORT}/", web)
        yield f"http://127.0.0.1:{WEB_PORT}"
    finally:
        for proc in (web, api):
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


@pytest.fixture(scope="session")
def browser() -> Generator:  # noqa: ANN201
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()
