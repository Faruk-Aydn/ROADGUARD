"""Non-mutating frame annotation (Turkish labels) for real road damage detections."""

from collections.abc import Sequence

import cv2
import numpy as np

from roadguard_vision.pipeline.text import TextRenderer
from roadguard_vision.types import DamageType, Detection, FrameMetrics, TrackedDetection

# BGR palette aligned with RoadGuard status colors (#DC2626, #EA580C, #14243A)
_COLORS_BGR: dict[DamageType, tuple[int, int, int]] = {
    DamageType.POTHOLE: (38, 38, 220),
    DamageType.CRACK: (12, 88, 234),
}
_HUD_BG_BGR = (58, 36, 20)

# Same wording as the web UI / CSV export (backend/app/api/v1/detections.py).
CLASS_LABELS_TR: dict[str, str] = {
    "pothole": "Çukur",
    "longitudinal_crack": "Boyuna çatlak",
    "transverse_crack": "Enine çatlak",
    "alligator_crack": "Timsah sırtı çatlak",
}
DAMAGE_TYPE_LABELS_TR: dict[DamageType, str] = {
    DamageType.POTHOLE: "Çukur",
    DamageType.CRACK: "Çatlak",
}


def class_label(det: Detection) -> str:
    """Turkish label for a detection (specific class when known, else damage type)."""
    return CLASS_LABELS_TR.get(det.raw_class_name) or DAMAGE_TYPE_LABELS_TR.get(
        det.damage_type, det.damage_type.value
    )


class FrameAnnotator:
    """Draws bounding boxes, Turkish labels, confidence, track IDs and real metrics on copies."""

    def __init__(self, text_renderer: TextRenderer | None = None) -> None:
        self._text = text_renderer or TextRenderer()

    def annotate(
        self,
        image: np.ndarray,
        detections: Sequence[Detection | TrackedDetection],
        metrics: FrameMetrics | None = None,
    ) -> np.ndarray:
        """Return an annotated copy of `image` without mutating the source array."""
        if image is None or image.size == 0 or image.ndim < 2:
            raise ValueError("Cannot annotate an empty or invalid image.")

        canvas = image.copy()
        height, width = canvas.shape[:2]
        thickness = max(2, min(4, width // 480))
        font_size = max(13, min(28, width // 55))

        for item in detections:
            if isinstance(item, TrackedDetection):
                det = item.detection
                track_id: int | None = item.track_id if item.track_id >= 0 else None
            else:
                det = item
                track_id = None

            x1 = max(0, min(width - 1, det.bbox.x))
            y1 = max(0, min(height - 1, det.bbox.y))
            x2 = max(0, min(width - 1, det.bbox.x + det.bbox.width))
            y2 = max(0, min(height - 1, det.bbox.y + det.bbox.height))
            if x2 <= x1 or y2 <= y1:
                continue

            color = _COLORS_BGR.get(det.damage_type, (235, 99, 37))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            label = f"{class_label(det)} %{round(det.confidence * 100)}"
            if track_id is not None:
                label = f"{label} #{track_id}"
            _, label_h = self._text.measure(label, font_size)
            box_h = label_h + 6
            label_y = y1 - box_h if y1 - box_h >= 0 else y1
            self._text.draw_label(canvas, label, (x1, label_y), size=font_size, bg_bgr=color)

        if metrics is not None:
            hud_text = (
                f"FPS: {metrics.fps:.1f} | Çıkarım: {metrics.inference_ms:.1f} ms "
                f"| Toplam: {metrics.total_ms:.1f} ms"
            )
            self._text.draw_label(
                canvas, hud_text, (10, 10), size=font_size, bg_bgr=_HUD_BG_BGR, pad=(8, 5)
            )

        return canvas
