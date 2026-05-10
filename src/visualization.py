from __future__ import annotations

import cv2
import numpy as np

from src.fd_types import Box, Detection


GT_COLOR = (255, 255, 255)
TITLE_COLOR = (0, 165, 255)
TITLE_SHADOW_COLOR = (20, 20, 20)
TITLE_FONT_SCALE = 1.70


def _draw_title(canvas: np.ndarray, title: str) -> None:
    cv2.putText(canvas, title, (15, 54), cv2.FONT_HERSHEY_SIMPLEX, TITLE_FONT_SCALE, TITLE_SHADOW_COLOR, 6)
    cv2.putText(canvas, title, (15, 54), cv2.FONT_HERSHEY_SIMPLEX, TITLE_FONT_SCALE, TITLE_COLOR, 3)


def draw_ground_truth(image: np.ndarray, gt_boxes: list[Box], title: str = "Ground Truth") -> np.ndarray:
    canvas = image.copy()
    for idx, (x, y, w, h) in enumerate(gt_boxes):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), GT_COLOR, 3)
        cv2.putText(canvas, f"GT {idx}", (x, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GT_COLOR, 2)
    _draw_title(canvas, title)
    return canvas


def draw_boxes(
    image: np.ndarray,
    gt_boxes: list[Box],
    detections: list[Detection],
    match: dict,
    title: str,
) -> np.ndarray:
    canvas = image.copy()
    matched_gt = set(match["matched_gt"])
    matched_pred = set(match["matched_pred"])

    for idx, det in enumerate(detections):
        x, y, w, h = det.box
        color = (245, 190, 40) if idx in matched_pred else (230, 30, 210)
        label = f"P {idx}"
        if 0.0 <= det.score <= 1.0:
            label = f"{label} {det.score:.2f}"
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, label, (x, min(canvas.shape[0] - 8, y + h + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    for idx, (x, y, w, h) in enumerate(gt_boxes):
        color = (40, 210, 40) if idx in matched_gt else (30, 30, 230)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
        cv2.putText(canvas, f"GT {idx}", (x, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    _draw_title(canvas, title)
    return canvas
