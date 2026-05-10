import argparse
from pathlib import Path

from src.config import ALL_METHODS
from src.pipeline import run_pipeline


def run(args: argparse.Namespace) -> None:
    summary = run_pipeline(
        image_dir=Path(args.images),
        annotation_path=Path(args.annotations),
        output_dir=Path(args.output),
        iou_threshold=args.iou_threshold,
        method_names=args.methods,
    )

    print("Summary")
    for item in summary:
        print(
            f"{item['method']}: TP={item['tp']} FP={item['fp']} FN={item['fn']} "
            f"Precision={item['precision']:.3f} Recall={item['recall']:.3f} "
            f"F1={item['f1']:.3f} Runtime={item['mean_runtime_ms']:.1f} ms/image"
        )
    print(f"Saved outputs to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CSE 485 face detection final-project pipeline.")
    parser.add_argument("--images", default="images", help="Directory containing input images.")
    parser.add_argument("--annotations", default="annotations", help="Manual ground-truth annotation CSV folder or JSON file.")
    parser.add_argument("--output", default="outputs", help="Directory for metrics, predictions, and visualizations.")
    parser.add_argument("--iou-threshold", type=float, default=0.30, help="IoU threshold for a correct detection.")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=["baseline", "tuned", "mtcnn"], help="Methods to run.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
