"""Live camera sessions: graceful stop persists detections, pause/resume, frame publishing, API."""

import time
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.camera import CameraSource
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.security import hash_password
from app.main import create_app
from app.models import AnalysisSession, Detection, User
from app.models.enums import SessionStatus, UserRole
from app.services.analysis_service import AnalysisService
from app.services.job_queue import JobQueueService
from app.services.live_frames import LiveFrameStore
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionAdapter, parse_camera_index
from app.workers.vision_worker import VisionWorker
from tests.workers.test_vision_worker import _FakeWorkerDetector, pg_engine  # noqa: F401

EMAIL = "live@a9camera.org"


class _FakeCapture:
    """Endless synthetic camera feed for tests (no hardware required)."""

    def __init__(self) -> None:
        self._n = 0

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return True

    def set(self, *_args: object) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        self._n += 1
        return True, np.full((120, 160, 3), (self._n * 7) % 255, dtype=np.uint8)

    def release(self) -> None:
        return None


class _FakeRecorder:
    """Captures what the worker records (annotated or raw stream)."""

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.closed = False

    def write(self, image: np.ndarray) -> None:
        self.frames.append(image.copy())

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def db_factory(pg_engine: Engine) -> Generator[sessionmaker[Session], None, None]:  # noqa: F811
    from app.db.session import create_session_factory

    factory = create_session_factory(pg_engine)
    yield factory
    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM detection_status_history"))
        conn.execute(text("DELETE FROM evidence"))
        conn.execute(text("DELETE FROM detections"))
        conn.execute(text("DELETE FROM analysis_sessions"))
        conn.execute(text(f"DELETE FROM users WHERE email = '{EMAIL}'"))


def _user(db: Session) -> User:
    user = User(
        name="Live Op",
        email=EMAIL,
        password_hash=hash_password("LivePass123!"),
        role=UserRole.OPERATOR.value,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_parse_camera_index() -> None:
    assert parse_camera_index("camera:0") == 0
    assert parse_camera_index("camera:3") == 3
    for bad in ("camera:", "camera:-1", "camera:99", "video:1", "camera:1;rm"):
        with pytest.raises(SourceOpenError):
            parse_camera_index(bad)


def test_live_store_roundtrip_and_clear(tmp_path: Path) -> None:
    store = LiveFrameStore(tmp_path)
    assert store.read_frame(5) is None and store.read_meta(5) is None
    store.publish(5, b"\xff\xd8jpeg", {"fps": 12.5})
    mtime, data = store.read_frame(5)  # type: ignore[misc]
    assert data == b"\xff\xd8jpeg" and mtime > 0
    assert store.read_meta(5) == {"fps": 12.5}
    store.clear(5)
    assert store.read_frame(5) is None
    with pytest.raises(ValueError):
        store.session_dir(0)


def test_camera_stop_completes_and_persists_while_publishing_frames(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    detector = _FakeWorkerDetector()
    adapter = VisionAdapter(
        storage,
        detector=detector,
        camera_source_factory=lambda idx: CameraSource(
            idx, target_width=None, target_height=None, capture_factory=lambda _i: _FakeCapture()
        ),
    )
    live_store = LiveFrameStore(storage.storage_root)
    published: dict[str, object] = {}

    with db_factory() as db:
        user = _user(db)
        session = AnalysisService(storage, queue).create_live_session(
            db, user=user, camera_index=0, latitude=41.0082, longitude=28.9784
        )
        session_id = session.id
        with pytest.raises(Exception) as second:
            AnalysisService(storage, queue).create_live_session(db, user=user)
        assert getattr(second.value, "code", "") == "CAMERA_SESSION_ACTIVE"

    def _hook(frame_no: int) -> None:
        if frame_no == 4:
            published["t4"] = time.monotonic()
            published["frame"] = live_store.read_frame(session_id)
            published["meta"] = live_store.read_meta(session_id)
            with db_factory() as ctl:
                ctl.execute(
                    text("UPDATE analysis_sessions SET pause_requested = true WHERE id = :id"),
                    {"id": session_id},
                )
                ctl.commit()
        if frame_no == 5:
            published["t5"] = time.monotonic()
        if frame_no == 10:
            with db_factory() as ctl:
                published["persisted_before_stop"] = ctl.execute(
                    text("SELECT count(*) FROM detections WHERE session_id = :id"),
                    {"id": session_id},
                ).scalar_one()
        if frame_no == 12:
            with db_factory() as ctl:
                ctl.execute(
                    text("UPDATE analysis_sessions SET cancel_requested = true WHERE id = :id"),
                    {"id": session_id},
                )
                ctl.commit()

    detector.on_track_hook = _hook

    import threading

    def _resume_soon() -> None:
        threading.Event().wait(1.0)
        with db_factory() as ctl:
            ctl.execute(
                text("UPDATE analysis_sessions SET pause_requested = false WHERE id = :id"),
                {"id": session_id},
            )
            ctl.commit()

    resumer = threading.Thread(target=_resume_soon)
    resumer.start()
    recorders: dict[str, _FakeRecorder] = {}

    def _make_recorder(kind: str):  # noqa: ANN202
        def factory(_session_id: int) -> _FakeRecorder:
            recorders[kind] = _FakeRecorder()
            return recorders[kind]

        return factory

    worker = VisionWorker(
        db_factory,
        queue,
        adapter,
        worker_id="worker-live",
        heartbeat_every_n_frames=2,
        live_store=live_store,
        live_max_fps=1000.0,
        checkpoint_interval_seconds=0.0,
        result_handler=lambda db, s, r: _persist(db, s, r, storage),
        recorder_factory=_make_recorder("annotated"),  # type: ignore[arg-type]
        raw_recorder_factory=_make_recorder("raw"),  # type: ignore[arg-type]
    )
    try:
        worker.startup()
        assert worker.process_next_job() is True
    finally:
        worker.close()
        resumer.join()

    # Both streams got every processed frame and were closed; raw frames carry no overlay
    # (the fake camera yields uniform frames, the annotated copy has the HUD drawn on it).
    annotated, raw = recorders["annotated"], recorders["raw"]
    assert annotated.closed and raw.closed
    assert len(raw.frames) == len(annotated.frames) >= 12
    assert all(int(f.min()) == int(f.max()) for f in raw.frames)
    assert any(int(f.min()) != int(f.max()) for f in annotated.frames)

    # Camera events are checkpointed while running, not only when stopped.
    assert int(published["persisted_before_stop"]) >= 1

    frame = published["frame"]
    assert frame is not None and frame[1][:2] == b"\xff\xd8"  # real JPEG from annotated frame
    meta = published["meta"]
    assert isinstance(meta, dict) and meta["fps"] > 0 and meta["frame_index"] >= 0
    # Pause was requested after frame 4 and lifted ~1s later: frame 5 must wait for it.
    assert float(published["t5"]) - float(published["t4"]) >= 0.7

    with db_factory() as db:
        done = db.get(AnalysisSession, session_id)
        assert done is not None
        assert done.status == SessionStatus.COMPLETED.value  # stop != cancel for cameras
        assert done.frames_processed >= 12
        dets = db.execute(select(Detection).where(Detection.session_id == session_id)).scalars()
        rows = list(dets)
        assert rows and all(d.source_type == "CAMERA" for d in rows)
        assert rows[0].latitude == pytest.approx(41.0082)

    assert live_store.read_frame(session_id) is None  # cleared after the run


def _persist(db: Session, session: AnalysisSession, result, storage: StorageService) -> None:  # noqa: ANN001
    from app.services.detection_persistence import DetectionPersistenceService
    from app.services.priority_service import PriorityService

    yaml_path = Path(__file__).resolve().parents[3] / "config" / "priority.yaml"
    service = DetectionPersistenceService(storage, PriorityService.from_yaml(yaml_path))
    service.persist_execution_result(db, session, result, commit=False)


def test_live_api_start_pause_status_and_mjpeg(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.v1 import analyses as analyses_api

    url = str(db_factory.kw["bind"].url.render_as_string(hide_password=False))
    storage_root = tmp_path / "storage"
    settings = Settings(
        environment="test",
        database_url=url,
        test_database_url=url,
        storage_root=str(storage_root),
        min_free_disk_mb=0,
    )
    with db_factory() as db:
        _user(db)

    with TestClient(create_app(settings)) as client:
        assert client.post("/api/v1/analyses/live", json={}).status_code in {401, 403}
        login = client.post("/api/v1/auth/login", json={"email": EMAIL, "password": "LivePass123!"})
        headers = {"X-CSRF-Token": login.cookies.get("roadguard_csrf") or ""}

        bad = client.post("/api/v1/analyses/live", json={"camera_index": 99}, headers=headers)
        assert bad.status_code == 422

        started = client.post("/api/v1/analyses/live", json={"camera_index": 1}, headers=headers)
        assert started.status_code == 202
        body = started.json()
        sid = body["id"]
        assert body["source_type"] == "CAMERA" and body["source_name"] == "camera:1"

        conflict = client.post("/api/v1/analyses/live", json={}, headers=headers)
        assert conflict.status_code == 409

        paused = client.post(f"/api/v1/analyses/{sid}/pause", headers=headers)
        assert paused.status_code == 200 and paused.json()["pause_requested"] is True
        resumed = client.post(f"/api/v1/analyses/{sid}/resume", headers=headers)
        assert resumed.json()["pause_requested"] is False

        status_idle = client.get(f"/api/v1/analyses/{sid}/live").json()
        assert status_idle["streaming"] is False

        with db_factory() as db:
            db.execute(
                text("UPDATE analysis_sessions SET status = 'PROCESSING' WHERE id = :id"),
                {"id": sid},
            )
            db.commit()
        LiveFrameStore(storage_root).publish(
            sid,
            b"\xff\xd8fake-jpeg",
            {"fps": 14.2, "inference_ms": 31.0, "events_total": 2, "frame_index": 40},
        )
        live = client.get(f"/api/v1/analyses/{sid}/live").json()
        assert live["streaming"] is True and live["fps"] == 14.2 and live["events_total"] == 2

        monkeypatch.setattr(analyses_api, "_STREAM_IDLE_TIMEOUT_SECONDS", 0.3)
        stream = client.get(f"/api/v1/analyses/{sid}/stream.mjpg")
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("multipart/x-mixed-replace")
        assert b"--roadguardframe" in stream.content and b"\xff\xd8fake-jpeg" in stream.content

        stopped = client.post(f"/api/v1/analyses/{sid}/cancel", headers=headers)
        assert stopped.status_code == 200 and stopped.json()["cancel_requested"] is True


def test_demo_video_upload_is_processed_and_labeled_demo(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    import io

    from app.models.enums import SourceType
    from tests.workers.test_vision_worker import _avi_bytes

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    with db_factory() as db:
        user = _user(db)
        session = AnalysisService(storage, queue).create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_avi_bytes(tmp_path / "demo.avi", frame_count=8)),
            original_filename="sunum.avi",
            source_type=SourceType.DEMO,
            content_type="video/x-msvideo",
        )
        assert session.source_type == "DEMO"

    worker = VisionWorker(
        db_factory,
        queue,
        VisionAdapter(storage, detector=_FakeWorkerDetector()),
        worker_id="worker-demo",
        result_handler=lambda db, s, r: _persist(db, s, r, storage),
    )
    try:
        worker.startup()
        assert worker.process_next_job() is True
    finally:
        worker.close()

    with db_factory() as db:
        rows = list(
            db.execute(select(Detection).where(Detection.session_id == session.id)).scalars()
        )
    assert rows and all(d.source_type == "DEMO" for d in rows)


def test_video_upload_with_gpx_track_via_api(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    from tests.workers.test_vision_worker import _avi_bytes

    url = str(db_factory.kw["bind"].url.render_as_string(hide_password=False))
    settings = Settings(
        environment="test",
        database_url=url,
        test_database_url=url,
        storage_root=str(tmp_path / "storage"),
        min_free_disk_mb=0,
    )
    gpx = (
        b'<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>'
        b'<trkpt lat="41.01" lon="28.97"><time>2026-12-02T10:00:00Z</time></trkpt>'
        b'<trkpt lat="41.02" lon="28.98"><time>2026-12-02T10:00:20Z</time></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    with db_factory() as db:
        _user(db)
    with TestClient(create_app(settings)) as client:
        login = client.post("/api/v1/auth/login", json={"email": EMAIL, "password": "LivePass123!"})
        headers = {"X-CSRF-Token": login.cookies.get("roadguard_csrf") or ""}
        avi = _avi_bytes(tmp_path / "drive.avi")
        ok = client.post(
            "/api/v1/analyses",
            files={
                "file": ("drive.avi", avi, "video/x-msvideo"),
                "gps_track": ("drive.gpx", gpx, "application/gpx+xml"),
            },
            data={"source_type": "VIDEO"},
            headers=headers,
        )
        assert ok.status_code == 202, ok.text
        session = client.get(f"/api/v1/analyses/{ok.json()['session_id']}").json()
        assert session["location_source"] == "GPX"
        assert session["latitude"] == pytest.approx(41.01)

        bad = client.post(
            "/api/v1/analyses",
            files={
                "file": ("drive2.avi", avi, "video/x-msvideo"),
                "gps_track": ("x.gpx", b"<kml/>", "application/xml"),
            },
            data={"source_type": "VIDEO"},
            headers=headers,
        )
        assert bad.status_code == 422


def test_demo_image_upload_is_processed_as_single_frame_and_labeled_demo(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    import io

    from app.models.enums import SourceType
    from tests.workers.test_vision_worker import _png_bytes

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    with db_factory() as db:
        user = _user(db)
        session = AnalysisService(storage, queue).create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="ornek.png",
            source_type=SourceType.DEMO,
            content_type="image/png",
            latitude=39.92,
            longitude=32.85,
        )
        assert session.source_type == "DEMO" and session.total_frames == 1
        assert session.location_source == "MANUAL"

    worker = VisionWorker(
        db_factory,
        queue,
        VisionAdapter(storage, detector=_FakeWorkerDetector()),
        worker_id="worker-demo-img",
        result_handler=lambda db, s, r: _persist(db, s, r, storage),
    )
    try:
        worker.startup()
        assert worker.process_next_job() is True
    finally:
        worker.close()

    with db_factory() as db:
        rows = list(
            db.execute(select(Detection).where(Detection.session_id == session.id)).scalars()
        )
    assert rows and all(d.source_type == "DEMO" for d in rows)


def test_realtime_replay_plays_at_recorded_speed_checkpoints_and_stops_gracefully(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    import io

    from app.models.enums import SourceType
    from tests.workers.test_vision_worker import _avi_bytes

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    gpx = (
        b'<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>'
        b'<trkpt lat="38.67" lon="39.20"><time>2026-12-23T10:00:00Z</time></trkpt>'
        b'<trkpt lat="38.68" lon="39.21"><time>2026-12-23T10:00:10Z</time></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    with db_factory() as db:
        user = _user(db)
        session = AnalysisService(storage, queue).create_analysis(
            db,
            user=user,
            # 16 frames at 10 fps: 1.5 s of video
            file_stream=io.BytesIO(_avi_bytes(tmp_path / "walk.avi", frame_count=16)),
            original_filename="yuruyus.avi",
            source_type=SourceType.VIDEO,
            content_type="video/x-msvideo",
            gps_track_bytes=gpx,
            realtime_replay=True,
        )
        session_id = session.id
        assert session.realtime_replay is True

    detector = _FakeWorkerDetector()
    seen: dict[str, object] = {}

    def _hook(frame_no: int) -> None:
        if frame_no == 1:
            seen["t_first"] = time.monotonic()
        if frame_no == 9:
            seen["t_ninth"] = time.monotonic()
            with db_factory() as ctl:
                seen["persisted_while_playing"] = ctl.execute(
                    text("SELECT count(*) FROM detections WHERE session_id = :id"),
                    {"id": session_id},
                ).scalar_one()
        if frame_no == 10:
            with db_factory() as ctl:  # operator presses "stop" during the replay
                ctl.execute(
                    text("UPDATE analysis_sessions SET cancel_requested = true WHERE id = :id"),
                    {"id": session_id},
                )
                ctl.commit()

    detector.on_track_hook = _hook
    recorder_calls: list[int] = []
    worker = VisionWorker(
        db_factory,
        queue,
        VisionAdapter(storage, detector=detector),
        worker_id="worker-replay",
        heartbeat_every_n_frames=1,
        checkpoint_interval_seconds=0.0,
        result_handler=lambda db, s, r: _persist(db, s, r, storage),
        recorder_factory=lambda sid: recorder_calls.append(sid),  # type: ignore[arg-type,func-returns-value]
    )
    try:
        worker.startup()
        assert worker.process_next_job() is True
    finally:
        worker.close()

    # Paced like a live camera: 8 frame intervals at 10 fps take about 0.8 s, not milliseconds.
    assert float(seen["t_ninth"]) - float(seen["t_first"]) >= 0.6
    # Events reach the database (and the map) while the video is still playing.
    assert int(seen["persisted_while_playing"]) >= 1
    assert recorder_calls == []  # the source is already a recording

    with db_factory() as db:
        done = db.get(AnalysisSession, session_id)
        assert done is not None
        assert done.status == SessionStatus.COMPLETED.value  # stop keeps the replay's events
        rows = list(
            db.execute(select(Detection).where(Detection.session_id == session_id)).scalars()
        )
    assert rows and all(d.source_type == "VIDEO" for d in rows)
    assert all(d.latitude is not None for d in rows)  # positions come from the GPX track


def test_realtime_replay_flag_via_api_is_video_only(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    from tests.workers.test_vision_worker import _avi_bytes, _png_bytes

    url = str(db_factory.kw["bind"].url.render_as_string(hide_password=False))
    settings = Settings(
        environment="test",
        database_url=url,
        test_database_url=url,
        storage_root=str(tmp_path / "storage"),
        min_free_disk_mb=0,
    )
    with db_factory() as db:
        _user(db)
    with TestClient(create_app(settings)) as client:
        login = client.post("/api/v1/auth/login", json={"email": EMAIL, "password": "LivePass123!"})
        headers = {"X-CSRF-Token": login.cookies.get("roadguard_csrf") or ""}
        ok = client.post(
            "/api/v1/analyses",
            files={"file": ("walk.avi", _avi_bytes(tmp_path / "walk.avi"), "video/x-msvideo")},
            data={"source_type": "VIDEO", "realtime_replay": "true"},
            headers=headers,
        )
        assert ok.status_code == 202, ok.text
        session = client.get(f"/api/v1/analyses/{ok.json()['session_id']}").json()
        assert session["realtime_replay"] is True

        plain = client.post(
            "/api/v1/analyses",
            files={"file": ("walk2.avi", _avi_bytes(tmp_path / "walk2.avi"), "video/x-msvideo")},
            data={"source_type": "VIDEO"},
            headers=headers,
        )
        assert plain.status_code == 202, plain.text
        assert (
            client.get(f"/api/v1/analyses/{plain.json()['session_id']}").json()["realtime_replay"]
            is False
        )

        image = client.post(
            "/api/v1/analyses",
            files={"file": ("yol.png", _png_bytes(), "image/png")},
            data={"source_type": "IMAGE", "realtime_replay": "true"},
            headers=headers,
        )
        assert image.status_code == 422
        assert image.json()["error"]["code"] == "REPLAY_ONLY_FOR_VIDEO"


def test_worker_shutdown_during_replay_is_not_reported_as_completed(
    db_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    import io

    from app.models.enums import SourceType
    from tests.workers.test_vision_worker import _avi_bytes

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    with db_factory() as db:
        session = AnalysisService(storage, queue).create_analysis(
            db,
            user=_user(db),
            file_stream=io.BytesIO(_avi_bytes(tmp_path / "walk.avi", frame_count=16)),
            original_filename="yuruyus.avi",
            source_type=SourceType.VIDEO,
            content_type="video/x-msvideo",
            realtime_replay=True,
        )
        session_id = session.id
        assert session.max_attempts == 1  # a second run could not be merged with the first

    detector = _FakeWorkerDetector()
    worker = VisionWorker(
        db_factory,
        queue,
        VisionAdapter(storage, detector=detector),
        worker_id="worker-replay-shutdown",
        checkpoint_interval_seconds=60.0,  # nothing is saved before the shutdown itself
        discard_inputs=True,
        result_handler=lambda db, s, r: _persist(db, s, r, storage),
    )
    detector.on_track_hook = lambda n: worker.request_shutdown() if n == 6 else None
    try:
        worker.startup()
        assert worker.process_next_job() is True
    finally:
        worker.close()

    with db_factory() as db:
        done = db.get(AnalysisSession, session_id)
        assert done is not None
        assert done.status == SessionStatus.FAILED.value
        assert "yarıda kaldı" in (done.error_message or "")
        assert done.input_file_path  # the source video is kept
        assert storage.resolve_relative_path(done.input_file_path).is_file()
        saved = db.execute(select(Detection).where(Detection.session_id == session_id)).scalars()
        assert list(saved)
