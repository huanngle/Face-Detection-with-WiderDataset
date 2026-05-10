from __future__ import annotations

import csv
import json
from pathlib import Path


IMAGE_CONDITIONS = {
    "1_Handshaking_Handshaking_1_666.jpg": "two large frontal faces, low indoor lighting",
    "22_Picnic_Picnic_22_364.jpg": "outdoor crowd, small faces, profile faces, strong sunlight and shade",
    "23_Shoppers_Shoppers_23_218.jpg": "street scene, mostly side profiles and small faces",
    "30_Surgeons_Surgeons_30_323.jpg": "masked faces, blur, partial patient face, unusual viewpoint",
    "49_Greeting_peoplegreeting_49_12.jpg": "large business faces, profile and tilted viewpoints, bright outdoor light",
}

REQUIRED_CSV_COLUMNS = {"bbox_x", "bbox_y", "bbox_width", "bbox_height", "image_name"}


def load_annotations(path: Path) -> list[dict]:
    if path.is_dir():
        return _load_csv_annotations(path)
    return _load_json_annotations(path)


def _load_json_annotations(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["images"]


def _load_csv_annotations(directory: Path) -> list[dict]:
    annotations_by_image: dict[str, list[list[int]]] = {}
    csv_paths = sorted(directory.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV annotation files found in {directory}")

    for csv_path in csv_paths:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"Missing CSV header in {csv_path}")

            missing = REQUIRED_CSV_COLUMNS - set(reader.fieldnames)
            if missing:
                missing_columns = ", ".join(sorted(missing))
                raise ValueError(f"{csv_path} is missing required columns: {missing_columns}")

            for row_number, row in enumerate(reader, start=2):
                label_name = row.get("label_name", "face").strip().lower()
                if label_name and label_name != "face":
                    continue

                image_name = row["image_name"].strip()
                box = [
                    _parse_int(row["bbox_x"], csv_path, row_number, "bbox_x"),
                    _parse_int(row["bbox_y"], csv_path, row_number, "bbox_y"),
                    _parse_int(row["bbox_width"], csv_path, row_number, "bbox_width"),
                    _parse_int(row["bbox_height"], csv_path, row_number, "bbox_height"),
                ]
                if box[2] <= 0 or box[3] <= 0:
                    raise ValueError(f"{csv_path}:{row_number} has a non-positive box size: {box}")

                annotations_by_image.setdefault(image_name, []).append(box)

    return [
        {
            "file": image_name,
            "condition": IMAGE_CONDITIONS.get(image_name, "manual CSV ground-truth annotations"),
            "faces": annotations_by_image[image_name],
        }
        for image_name in sorted(annotations_by_image)
    ]


def _parse_int(value: str, csv_path: Path, row_number: int, column: str) -> int:
    try:
        return int(round(float(value)))
    except ValueError as exc:
        raise ValueError(f"{csv_path}:{row_number} has invalid {column}: {value!r}") from exc
