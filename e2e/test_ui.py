"""Browser E2E: real backend + built frontend + seeded test DB (see conftest.py)."""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path

import pytest

from e2e.conftest import E2E_EMAIL, E2E_PASSWORD

PAGES = [
    "/",
    "/live-analysis",
    "/detections",
    "/map",
    "/reports",
    "/system",
    "/users",
    "/settings",
    "/maintenance",
]
VIEWPORTS = {"desktop": {"width": 1440, "height": 900}, "mobile": {"width": 390, "height": 844}}


def _shot(page, name: str) -> None:  # noqa: ANN001
    """Save a full-page screenshot when E2E_SCREENSHOTS=<dir> is set (manual visual review)."""
    out = os.environ.get("E2E_SCREENSHOTS")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(out) / f"{name}.png"), full_page=True)


def _login(page, base_url: str) -> None:  # noqa: ANN001
    page.goto(base_url + "/login")
    page.get_by_label("E-posta Adresi").fill(E2E_EMAIL)
    page.get_by_label("Parola").fill(E2E_PASSWORD)
    page.get_by_role("button", name="Giriş").click()
    page.wait_for_url(base_url + "/", timeout=15_000)


@pytest.fixture(params=list(VIEWPORTS))
def page(request, browser, base_url):  # noqa: ANN001, ANN201
    ctx = browser.new_context(viewport=VIEWPORTS[request.param], accept_downloads=True)
    pg = ctx.new_page()
    pg.errors = []  # type: ignore[attr-defined]
    pg.on("pageerror", lambda e: pg.errors.append(f"pageerror: {e}"))
    pg.on(
        "console",
        lambda m: (
            m.type == "error"
            and "401" not in m.text  # /auth/me before login is expected
            and pg.errors.append(f"console: {m.text[:200]}")
        ),
    )
    pg.on(
        "response",
        lambda r: r.status >= 500 and pg.errors.append(f"{r.status} {r.request.method} {r.url}"),
    )
    _login(pg, base_url)
    pg.viewport_name = request.param  # type: ignore[attr-defined]
    yield pg
    ctx.close()


def test_every_page_renders_without_errors_or_horizontal_overflow(page, base_url) -> None:  # noqa: ANN001
    width = VIEWPORTS[page.viewport_name]["width"]
    for path in PAGES:
        page.goto(base_url + path)
        page.wait_for_load_state("networkidle")
        overflow = page.evaluate("document.documentElement.scrollWidth")
        assert overflow <= width + 1, f"{page.viewport_name} {path}: scrollWidth {overflow}"
        assert "Bir hata oluştu" not in page.inner_text("body"), path
    assert page.errors == []


def test_detection_list_csv_detail_status_and_note(page, base_url, tmp_path: Path) -> None:  # noqa: ANN001
    if page.viewport_name != "desktop":
        pytest.skip("workflow checked once on desktop")
    page.goto(base_url + "/detections")
    page.wait_for_load_state("networkidle")
    rows = page.locator("tbody tr")
    assert rows.count() == 12

    with page.expect_download(timeout=10_000) as dl:
        page.get_by_role("link", name="CSV Dışa Aktar").click()
    text = Path(dl.value.path()).read_text(encoding="utf-8-sig")
    table = list(csv.reader(io.StringIO(text), delimiter=";"))
    assert table[0][:3] == ["id", "hasar_turu", "hasar_sinifi"]
    assert len(table) == 13
    assert {r[1] for r in table[1:]} == {"Çukur", "Çatlak"}

    with page.expect_download(timeout=20_000) as pdf_dl:
        page.get_by_role("link", name="PDF Rapor").click()
    assert pdf_dl.value.suggested_filename.endswith(".pdf")
    pdf = Path(pdf_dl.value.path()).read_bytes()
    assert pdf.startswith(b"%PDF") and len(pdf) > 5_000

    rows.first.locator("td").nth(2).click()
    page.wait_for_url("**/detections/*")
    page.wait_for_load_state("networkidle")
    page.get_by_role("button", name="Bakım Planla").click()
    page.get_by_role("button", name="Güncelle").click()
    page.get_by_text("İncelenecek → Bakım Planlandı").wait_for(timeout=10_000)
    page.get_by_label("İnceleme notu").fill("E2E: ekip yönlendirildi")
    page.get_by_role("button", name="Ekle").click()
    page.get_by_text("E2E: ekip yönlendirildi").first.wait_for(timeout=10_000)
    # Same damage point history (3 seeded detections within the 15 m radius)
    page.get_by_text("Aynı Noktadaki Tespit Geçmişi").wait_for()
    assert "Bu noktada toplam 3 tespit" in page.inner_text("body")

    # Work order -> maintenance plan (past date => overdue)
    detail_url = page.url
    page.get_by_label("Ekip").fill("Asfalt Ekibi 2")
    page.get_by_label("Planlanan tarih").fill("2020-01-15")
    page.get_by_label("Tahmini maliyet (₺)").fill("12500,50")
    page.get_by_role("button", name="İş Emri Oluştur").click()
    page.get_by_role("button", name="İş Emrini Güncelle").wait_for(timeout=10_000)
    _shot(page, "detail_work_order")
    page.goto(base_url + "/maintenance")
    page.wait_for_load_state("networkidle")
    body = page.inner_text("body")
    assert "Asfalt Ekibi 2" in body and "Gecikmiş" in body
    assert "12.500,50" in body
    _shot(page, "maintenance_plan")
    page.locator("tbody tr").first.click()
    page.wait_for_url(detail_url)
    assert page.errors == []


def test_map_shows_seeded_markers(page, base_url) -> None:  # noqa: ANN001
    page.goto(base_url + "/map")
    page.wait_for_load_state("networkidle")
    markers = page.locator(".leaflet-interactive, .leaflet-marker-icon")
    markers.first.wait_for(timeout=10_000)
    assert markers.count() > 0
    assert page.errors == []
