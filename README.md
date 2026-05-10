# Pet computer vision project: Face detection with WiderDataset

This repository contains the runnable and tested code for the final project face-detection pipeline. The report contains the full problem setup, method explanation, results, and analysis

## Setup

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run
To run all methods:

```bash
python face_detection.py --images images --annotations annotations --output outputs
```

Run selected methods:

```bash
python face_detection.py --methods baseline
python face_detection.py --methods tuned
python face_detection.py --methods mtcnn
```

Optional IoU threshold:

```bash
python face_detection.py --iou-threshold 0.5
```

## Methods

- `baseline`: OpenCV frontal Haar cascade.
- `tuned`: baseline Haar plus non-maximum suppression and maximum-area filtering.
- `mtcnn`: pretrained MTCNN from `facenet-pytorch`.

No detector is trained from scratch.

## Outputs

The pipeline writes results to `outputs/`:

- `metrics_summary.csv`: aggregate TP, FP, FN, precision, recall, F1, and runtime.
- `metrics_per_image.csv`: per-image metrics for each method.
- `predictions.json`: predicted boxes and detector source labels.
- `*_ground_truth.jpg`: ground-truth-only overlays for each input image.
- `*_{method}.jpg`: method overlays for `baseline`, `tuned`, and `mtcnn`.

Visualization colors:

- White: ground-truth boxes in ground-truth-only images.
- Green: matched ground-truth face.
- Red: missed ground-truth face.
- Cyan/light blue: matched prediction.
- Magenta: false positive.
- Orange: method title text with per-image precision (`P`) and recall (`R`).

## Project Structure

- `face_detection.py`: command-line entry point.
- `src/config.py`: method configurations.
- `src/detector.py`: Haar detector wrapper.
- `src/mtcnn_detector.py`: MTCNN detector wrapper.
- `src/detector_factory.py`: detector selection.
- `src/metrics.py`: IoU, matching, NMS, and metric summaries.
- `src/pipeline.py`: end-to-end experiment pipeline.
- `src/visualization.py`: result overlays.
- `images/`: selected public dataset images.
- `annotations/`: manual ground-truth bounding boxes.
- `outputs/`: metrics, predictions, and generated result images.
