"""Turkish PDF damage report (reportlab). Pure rendering: callers pass plain data.

Fonts: DejaVu Sans is bundled (app/assets/fonts, Bitstream Vera/DejaVu license) because the
standard PDF fonts cannot encode Turkish letters (ğ, ş, ı, İ).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
TZ = ZoneInfo("Europe/Istanbul")

CLASS_LABELS = {
    "pothole": "Çukur",
    "longitudinal_crack": "Boyuna çatlak",
    "transverse_crack": "Enine çatlak",
    "alligator_crack": "Timsah sırtı çatlak",
}
PRIORITY_LABELS = {"CRITICAL": "Kritik", "HIGH": "Yüksek", "MEDIUM": "Orta", "LOW": "Düşük"}
STATUS_LABELS = {
    "PENDING": "İncelenecek",
    "PLANNED": "Bakım Planlandı",
    "COMPLETED": "Tamamlandı",
    "INVALID": "Geçersiz",
}
SOURCE_LABELS = {"IMAGE": "Görsel", "VIDEO": "Video", "CAMERA": "Kamera", "DEMO": "DEMO"}
PRIORITY_COLORS = {
    "CRITICAL": colors.HexColor("#DC2626"),
    "HIGH": colors.HexColor("#EA580C"),
    "MEDIUM": colors.HexColor("#CA8A04"),
    "LOW": colors.HexColor("#16A34A"),
}
NAVY = colors.HexColor("#14243A")
GREY = colors.HexColor("#64748B")
BORDER = colors.HexColor("#E2E8F0")


@dataclass
class ReportRow:
    id: int
    raw_class_name: str
    priority_level: str
    priority_score: float
    status: str
    confidence: float
    detected_at: datetime
    latitude: float | None
    longitude: float | None
    source_type: str
    source_name: str
    work_order: str | None = None  # "Ekip · 15.01.2027" when planned


@dataclass
class EvidenceItem:
    detection_id: int
    image_path: Path
    caption: str


@dataclass
class ReportData:
    generated_by: str
    generated_at: datetime
    filters: list[str]
    total: int
    by_priority: dict[str, int]
    by_status: dict[str, int]
    by_class: dict[str, int]
    demo_count: int
    rows: list[ReportRow]
    work_orders: dict[str, float] = field(default_factory=dict)
    evidence: list[EvidenceItem] = field(default_factory=list)


_FONTS_READY = False
_EVIDENCE_MAX_PX = 900


def _downscaled_jpeg(path: Path) -> io.BytesIO | None:
    """Evidence frames are full camera resolution; embed a 900 px JPEG to keep PDFs small."""
    import cv2
    import numpy as np

    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = min(1.0, _EVIDENCE_MAX_PX / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return io.BytesIO(buf.tobytes()) if ok else None


def _register_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
    _FONTS_READY = True


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("base", fontName="DejaVu", fontSize=9, leading=12, alignment=TA_LEFT)
    return {
        "base": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=10, textColor=GREY),
        "h1": ParagraphStyle(
            "h1", parent=base, fontName="DejaVu-Bold", fontSize=17, leading=21, textColor=NAVY
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base,
            fontName="DejaVu-Bold",
            fontSize=11.5,
            leading=15,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7.5, leading=9.5),
    }


def _fmt_dt(value: datetime) -> str:
    return value.astimezone(TZ).strftime("%d.%m.%Y %H:%M")


def _fmt_try(value: float) -> str:
    whole, frac = f"{value:,.2f}".split(".")
    return f"{whole.replace(',', '.')},{frac} ₺"


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _grid(data: list[list], widths: list[float], *, header_bg=NAVY) -> Table:  # noqa: ANN001
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "DejaVu", 8),
                ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", 8),
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _counts_table(title: str, counts: dict[str, int], labels: dict[str, str], total: int) -> Table:
    data = [[title, "Adet", "%"]]
    for key, n in counts.items():
        data.append([labels.get(key, key), str(n), f"%{round(100 * n / total) if total else 0}"])
    return _grid(data, [3.3 * cm, 1.3 * cm, 1.4 * cm])


def build_detection_report(data: ReportData) -> bytes:
    """Render the report to PDF bytes."""
    _register_fonts()
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.6 * cm,
        title="RoadGuard Hasar Raporu",
        author="RoadGuard",
        subject="Yol hasarı tespit raporu",
    )
    story: list = []
    story.append(Paragraph("RoadGuard — Yol Hasarı Raporu", st["h1"]))
    story.append(
        Paragraph(
            f"Oluşturulma: {_fmt_dt(data.generated_at)} · Hazırlayan: {_esc(data.generated_by)}",
            st["small"],
        )
    )
    filt = ", ".join(_esc(f) for f in data.filters) if data.filters else "Yok (tüm kayıtlar)"
    story.append(Paragraph(f"Filtreler: {filt}", st["small"]))
    if data.demo_count:
        story.append(
            Paragraph(
                f"<b>Not:</b> {data.demo_count} kayıt DEMO (sunum) verisidir; "
                "konumları sentetiktir.",
                st["small"],
            )
        )
    story.append(Spacer(1, 8))

    # Summary
    story.append(Paragraph("Özet", st["h2"]))
    open_critical = data.by_priority.get("CRITICAL", 0)
    kpi = [
        ["Toplam tespit", "Kritik", "Açık iş emri", "Geciken", "Açık işlerin tahmini maliyeti"],
        [
            str(data.total),
            str(open_critical),
            str(int(data.work_orders.get("open", 0))),
            str(int(data.work_orders.get("overdue", 0))),
            _fmt_try(data.work_orders.get("estimated_cost_open", 0.0)),
        ],
    ]
    kpi_table = _grid(kpi, [3.2 * cm, 2.6 * cm, 3.0 * cm, 2.6 * cm, 6.6 * cm])
    kpi_table.setStyle(TableStyle([("FONT", (0, 1), (-1, 1), "DejaVu-Bold", 12)]))
    story.append(kpi_table)
    story.append(Spacer(1, 8))
    counts = Table(
        [
            [
                _counts_table("Öncelik", data.by_priority, PRIORITY_LABELS, data.total),
                _counts_table("Durum", data.by_status, STATUS_LABELS, data.total),
                _counts_table("Hasar sınıfı", data.by_class, CLASS_LABELS, data.total),
            ]
        ],
        colWidths=[6 * cm, 6 * cm, 6 * cm],
    )
    counts.setStyle(
        TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])
    )
    story.append(counts)

    # Evidence
    if data.evidence:
        story.append(Paragraph("En Öncelikli Hasarların Kanıt Görselleri", st["h2"]))
        cells = []
        for item in data.evidence:
            try:
                jpeg = _downscaled_jpeg(item.image_path)
                if jpeg is None:
                    continue
                img = Image(jpeg)
                ratio = img.imageHeight / float(img.imageWidth or 1)
                img.drawWidth, img.drawHeight = 8.6 * cm, 8.6 * cm * ratio
                if img.drawHeight > 6 * cm:
                    img.drawHeight, img.drawWidth = 6 * cm, 6 * cm / ratio
            except Exception:  # noqa: BLE001 - unreadable image: skip it, keep the report
                continue
            cells.append([img, Paragraph(_esc(item.caption), st["small"])])
        grid_rows = []
        for i in range(0, len(cells), 2):
            pair = cells[i : i + 2] + ([["", ""]] if len(cells[i : i + 2]) == 1 else [])
            grid_rows.append([pair[0][0], pair[1][0]])
            grid_rows.append([pair[0][1], pair[1][1]])
        if grid_rows:
            ev = Table(grid_rows, colWidths=[9 * cm, 9 * cm])
            ev.setStyle(
                TableStyle(
                    [("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "LEFT")]
                )
            )
            story.append(ev)

    # Detection list
    story.append(Paragraph("Tespit Listesi (önceliğe göre)", st["h2"]))
    header = ["#", "Hasar", "Öncelik", "Durum", "Tespit zamanı", "Konum", "Kaynak", "İş emri"]
    body = [header]
    for r in data.rows:
        loc = (
            f"{r.latitude:.5f}, {r.longitude:.5f}"
            if r.latitude is not None and r.longitude is not None
            else "—"
        )
        body.append(
            [
                str(r.id),
                Paragraph(_esc(CLASS_LABELS.get(r.raw_class_name, r.raw_class_name)), st["cell"]),
                f"{PRIORITY_LABELS.get(r.priority_level, r.priority_level)} {r.priority_score:.0f}",
                Paragraph(_esc(STATUS_LABELS.get(r.status, r.status)), st["cell"]),
                _fmt_dt(r.detected_at),
                Paragraph(loc, st["cell"]),
                Paragraph(
                    _esc(f"{SOURCE_LABELS.get(r.source_type, r.source_type)} · {r.source_name}"),
                    st["cell"],
                ),
                Paragraph(_esc(r.work_order or "—"), st["cell"]),
            ]
        )
    widths = [0.9, 2.3, 1.9, 2.2, 2.8, 2.5, 3.0, 2.4]
    listing = _grid(body, [w * cm for w in widths])
    for i, r in enumerate(data.rows, start=1):
        color = PRIORITY_COLORS.get(r.priority_level)
        if color is not None:
            listing.setStyle(
                TableStyle(
                    [
                        ("TEXTCOLOR", (2, i), (2, i), color),
                        ("FONT", (2, i), (2, i), "DejaVu-Bold", 8),
                    ]
                )
            )
    story.append(listing)
    if data.total > len(data.rows):
        story.append(
            Paragraph(
                f"Listede en yüksek öncelikli {len(data.rows)} kayıt var; toplam {data.total}. "
                "Tamamı için CSV dışa aktarmayı kullanın.",
                st["small"],
            )
        )
    story.append(Spacer(1, 10))
    story.append(
        KeepTogether(
            Paragraph(
                "Öncelik puanı açıklanabilir bir karar destek skorudur (şiddet, büyüklük, tekrar, "
                "konum); mühendislik değerlendirmesi veya saha incelemesi yerine geçmez. Model "
                "güveni önceliğe dahil edilmez.",
                st["small"],
            )
        )
    )

    def _footer(canvas, doc_) -> None:  # noqa: ANN001
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(1.5 * cm, 1 * cm, "RoadGuard — Akıllı Yol Hasarı Tespit Platformu")
        canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"Sayfa {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def describe_filters(
    *,
    damage_type: str | None,
    priority_level: str | None,
    status: str | None,
    source_type: str | None,
    date_from: datetime | None,
    date_to: datetime | None,
    min_confidence: float | None,
    has_gps: bool | None,
    search: str | None,
) -> list[str]:
    """Human-readable Turkish filter list for the report header."""
    out: list[str] = []
    if damage_type:
        out.append(f"Tür: {'Çukur' if damage_type == 'POTHOLE' else 'Çatlak'}")
    if priority_level:
        out.append(f"Öncelik: {PRIORITY_LABELS.get(priority_level, priority_level)}")
    if status:
        out.append(f"Durum: {STATUS_LABELS.get(status, status)}")
    if source_type:
        out.append(f"Kaynak: {SOURCE_LABELS.get(source_type, source_type)}")
    if date_from:
        out.append(f"Başlangıç: {_fmt_dt(date_from)}")
    if date_to:
        out.append(f"Bitiş: {_fmt_dt(date_to)}")
    if min_confidence is not None:
        out.append(f"Min. güven: %{round(min_confidence * 100)}")
    if has_gps is not None:
        out.append("Konumlu" if has_gps else "Konumsuz")
    if search:
        out.append(f"Arama: “{search}”")
    return out


def plain_date(value: date | None) -> str:
    return value.strftime("%d.%m.%Y") if value else ""
