from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.fd_types import Detection


class MTCNNFaceDetector:
    def __init__(self, min_face_size: int = 20, confidence_threshold: float = 0.90):
        try:
            from facenet_pytorch import MTCNN
        except ImportError as exc:
            raise ImportError(
                "MTCNN method requires facenet-pytorch. Install dependencies with: "
                "python -m pip install -r requirements.txt"
            ) from exc

        self.confidence_threshold = confidence_threshold
        self.model = MTCNN(
            keep_all=True,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            device="cpu",
        )

    def detect(self, image: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        boxes, probs = self.model.detect(pil_image)
        if boxes is None or probs is None:
            return []

        detections = []
        height, width = image.shape[:2]
        for box, prob in zip(boxes, probs):
            if prob is None or float(prob) < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = box
            x1 = int(max(0, round(x1)))
            y1 = int(max(0, round(y1)))
            x2 = int(min(width, round(x2)))
            y2 = int(min(height, round(y2)))
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w > 0 and h > 0:
                detections.append(Detection((x1, y1, w, h), float(prob), "mtcnn"))
        return detections
