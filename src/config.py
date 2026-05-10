from __future__ import annotations

from src.fd_types import MethodConfig


METHODS = {
    "baseline": MethodConfig(
        name="baseline",
        scale_factor=1.10,
        min_neighbors=5,
        min_size=(30, 30),
        use_clahe=False,
        use_profile=False,
        nms_iou=0.30,
    ),
    "tuned": MethodConfig(
        name="tuned",
        scale_factor=1.10,
        min_neighbors=5,
        min_size=(30, 30),
        use_clahe=False,
        use_profile=False,
        nms_iou=0.25,
        max_area_ratio=0.02,
    ),
}

MTCNN_METHODS = {"mtcnn"}

ALL_METHODS = sorted([*METHODS.keys(), *MTCNN_METHODS])
