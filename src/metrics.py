from __future__ import annotations

from typing import Iterable

from src.fd_types import Box, Detection


def iou(box_a: Box, box_b: Box) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def non_max_suppression(detections: Iterable[Detection], threshold: float) -> list[Detection]:
    detections = sorted(detections, key=lambda det: det.score, reverse=True)
    kept: list[Detection] = []
    for det in detections:
        if all(iou(det.box, prev.box) < threshold for prev in kept):
            kept.append(det)
    return kept


def match_detections(gt_boxes: list[Box], pred_boxes: list[Box], threshold: float) -> dict:
    candidates = []
    for gt_idx, gt in enumerate(gt_boxes):
        for pred_idx, pred in enumerate(pred_boxes):
            overlap = iou(gt, pred)
            if overlap >= threshold:
                candidates.append((overlap, gt_idx, pred_idx))

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches = []
    for overlap, gt_idx, pred_idx in sorted(candidates, reverse=True):
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matches.append({"gt_index": gt_idx, "pred_index": pred_idx, "iou": overlap})

    tp = len(matches)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matches": matches,
        "matched_gt": sorted(matched_gt),
        "matched_pred": sorted(matched_pred),
    }


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for method in sorted({row["method"] for row in rows}):
        part = [row for row in rows if row["method"] == method]
        tp = sum(int(row["tp"]) for row in part)
        fp = sum(int(row["fp"]) for row in part)
        fn = sum(int(row["fn"]) for row in part)
        runtime = sum(float(row["runtime_ms"]) for row in part) / len(part)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summaries.append(
            {
                "method": method,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mean_runtime_ms": runtime,
            }
        )
    return summaries
