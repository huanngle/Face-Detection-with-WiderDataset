from __future__ import annotations

from dataclasses import dataclass


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float
    source: str


@dataclass(frozen=True)
class MethodConfig:
    name: str
    scale_factor: float
    min_neighbors: int
    min_size: tuple[int, int]
    use_clahe: bool
    use_profile: bool
    nms_iou: float
    max_area_ratio: float | None = None
