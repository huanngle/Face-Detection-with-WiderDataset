from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.fd_types import Detection, MethodConfig
from src.metrics import non_max_suppression


class HaarFaceDetector:
    def __init__(self, config: MethodConfig):
        self.config = config
        root = Path(cv2.data.haarcascades)
        self.frontal = cv2.CascadeClassifier(str(root / "haarcascade_frontalface_default.xml"))
        self.profile = cv2.CascadeClassifier(str(root / "haarcascade_profileface.xml"))
        if self.frontal.empty():
            raise RuntimeError("Could not load OpenCV frontal-face Haar cascade.")
        if self.config.use_profile and self.profile.empty():
            raise RuntimeError("Could not load OpenCV profile-face Haar cascade.")

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if not self.config.use_clahe:
            return gray
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _detect_with(self, cascade: cv2.CascadeClassifier, gray: np.ndarray, source: str) -> list[Detection]:
        boxes = cascade.detectMultiScale(
            gray,
            scaleFactor=self.config.scale_factor,
            minNeighbors=self.config.min_neighbors,
            minSize=self.config.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        detections = []
        for x, y, w, h in boxes:
            score = float(w * h)
            detections.append(Detection((int(x), int(y), int(w), int(h)), score, source))
        return detections

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = self._preprocess(image)
        detections = self._detect_with(self.frontal, gray, "frontal")
        if self.config.use_profile:
            detections.extend(self._detect_with(self.profile, gray, "profile"))
            flipped = cv2.flip(gray, 1)
            width = gray.shape[1]
            for det in self._detect_with(self.profile, flipped, "profile_flipped"):
                x, y, w, h = det.box
                detections.append(Detection((width - x - w, y, w, h), det.score, det.source))
        if self.config.max_area_ratio is not None:
            image_area = image.shape[0] * image.shape[1]
            max_area = image_area * self.config.max_area_ratio
            detections = [det for det in detections if det.box[2] * det.box[3] <= max_area]
        return non_max_suppression(detections, self.config.nms_iou)
