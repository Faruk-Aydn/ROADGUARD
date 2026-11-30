"""Non-mutating OpenCV frame annotation for real road damage detections."""

from collections.abc import Sequence

import cv2
import numpy as np

from roadguard_vision.types import DamageType, Detection, FrameMetrics, TrackedDetection

# BGR palette aligned with RoadGuard status colors (#DC2626, #EA580C, #14243A)
_COLORS_BGR: dict[DamageType, tuple[int, int, int]] = {
    DamageType.POTHOLE: (38, 38, 220),
    DamageType.CRACK: (12, 88, 234),
}
_HUD_BG_BGR = (58, 36, 20)
_WHITE_BGR = (255, 255, 255)


class FrameAnnotator:
    """Draws bounding boxes, labels, confidence, track IDs, and real metrics onto frame copies."""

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
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55 if width >= 640 else 0.45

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

            label = f"{det.damage_type.value} {det.confidence:.0%}"
            if track_id is not None:
                label = f"{label} #{track_id}"

            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
            pad_x, pad_y = 6, 4
            box_h = text_h + baseline + 2 * pad_y
            label_y1 = y1 - box_h if y1 - box_h >= 0 else min(height - box_h, y1)
            label_y2 = min(height - 1, label_y1 + box_h)
            label_x2 = min(width - 1, x1 + text_w + 2 * pad_x)

            cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), color, cv2.FILLED)
            cv2.putText(
                canvas,
                label,
                (x1 + pad_x, label_y2 - baseline - pad_y // 2),
                font,
                font_scale,
                _WHITE_BGR,
                1,
                cv2.LINE_AA,
            )

        if metrics is not None:
            hud_text = (
                f"FPS: {metrics.fps:.1f} | Inference: {metrics.inference_ms:.1f} ms "
                f"| Total: {metrics.total_ms:.1f} ms"
            )
            (hud_w, hud_h), hud_base = cv2.getTextSize(hud_text, font, 0.5, 1)
            hud_x2 = min(width - 1, 16 + hud_w + 16)
            hud_y2 = min(height - 1, 12 + hud_h + hud_base + 12)
            cv2.rectangle(canvas, (10, 10), (hud_x2, hud_y2), _HUD_BG_BGR, cv2.FILLED)
            cv2.putText(
                canvas,
                hud_text,
                (18, hud_y2 - hud_base - 4),
                font,
                0.5,
                _WHITE_BGR,
                1,
                cv2.LINE_AA,
            )

        return canvas
