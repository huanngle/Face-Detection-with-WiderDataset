from __future__ import annotations

from src.config import METHODS, MTCNN_METHODS
from src.detector import HaarFaceDetector
from src.mtcnn_detector import MTCNNFaceDetector


def create_detector(method_name: str):
    if method_name in METHODS:
        return HaarFaceDetector(METHODS[method_name])
    if method_name in MTCNN_METHODS:
        return MTCNNFaceDetector()
    raise ValueError(f"Unknown method: {method_name}")
