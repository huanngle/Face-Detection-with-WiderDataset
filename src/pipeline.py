from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

from src.annotations import load_annotations
from src.detector_factory import create_detector
from src.io_utils import save_csv
from src.metrics import match_detections, summarize
from src.visualization import draw_boxes, draw_ground_truth


def run_pipeline(
    image_dir: Path,
    annotation_path: Path,
    output_dir: Path,
    iou_threshold: float,
    method_names: list[str],
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)

    annotations = load_annotations(annotation_path)
    rows: list[dict] = []
    all_predictions: dict[str, dict[str, list[dict]]] = {}

    for method_name in method_names:
        detector = create_detector(method_name)
        all_predictions[method_name] = {}
        for item in annotations:
            image_path = image_dir / item["file"]
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")

            gt_boxes = [tuple(face) for face in item["faces"]]
            if method_name == method_names[0]:
                gt_vis = draw_ground_truth(image, gt_boxes)
                gt_vis_name = f"{Path(item['file']).stem}_ground_truth.jpg"
                cv2.imwrite(str(output_dir / gt_vis_name), gt_vis)

            start = time.perf_counter()
            detections = detector.detect(image)
            runtime_ms = (time.perf_counter() - start) * 1000.0

            pred_boxes = [det.box for det in detections]
            match = match_detections(gt_boxes, pred_boxes, iou_threshold)
            rows.append(
                {
                    "image": item["file"],
                    "condition": item.get("condition", "manual ground-truth annotations"),
                    "method": method_name,
                    "gt_faces": len(gt_boxes),
                    "pred_faces": len(pred_boxes),
                    "tp": match["tp"],
                    "fp": match["fp"],
                    "fn": match["fn"],
                    "precision": f"{match['precision']:.4f}",
                    "recall": f"{match['recall']:.4f}",
                    "f1": f"{match['f1']:.4f}",
                    "runtime_ms": f"{runtime_ms:.2f}",
                }
            )
            all_predictions[method_name][item["file"]] = [
                {"box": list(det.box), "score": det.score, "source": det.source} for det in detections
            ]

            vis = draw_boxes(
                image,
                gt_boxes,
                detections,
                match,
                f"{method_name}: P={match['precision']:.2f} R={match['recall']:.2f}",
            )
            vis_name = f"{Path(item['file']).stem}_{method_name}.jpg"
            cv2.imwrite(str(output_dir / vis_name), vis)

    summary = summarize(rows)
    save_csv(
        output_dir / "metrics_per_image.csv",
        rows,
        ["image", "condition", "method", "gt_faces", "pred_faces", "tp", "fp", "fn", "precision", "recall", "f1", "runtime_ms"],
    )
    save_csv(
        output_dir / "metrics_summary.csv",
        [
            {
                "method": item["method"],
                "tp": item["tp"],
                "fp": item["fp"],
                "fn": item["fn"],
                "precision": f"{item['precision']:.4f}",
                "recall": f"{item['recall']:.4f}",
                "f1": f"{item['f1']:.4f}",
                "mean_runtime_ms": f"{item['mean_runtime_ms']:.2f}",
            }
            for item in summary
        ],
        ["method", "tp", "fp", "fn", "precision", "recall", "f1", "mean_runtime_ms"],
    )
    with (output_dir / "predictions.json").open("w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2)
    return summary
