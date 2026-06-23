# PCB Defect Detection for Automated Optical Inspection (AOI)

Object detection of printed circuit board (PCB) manufacturing defects using YOLOv8.
The detector localizes and classifies six common defect types, the kind of task used
in automated optical inspection (AOI) for hardware assurance.

## Motivation

Automated optical inspection looks for manufacturing defects on PCBs (opens, shorts,
and similar). Detecting small, subtle defects reliably is a core challenge, and class
imbalance between defect types makes it harder. This project trains a YOLOv8 detector
on a public PCB-defect dataset and analyzes where it succeeds and struggles.

## Dataset

A public PCB-defect dataset in YOLOv8 format, covering six defect classes: missing
hole, mouse bite, open circuit, short, spur, and spurious copper. Datasets of this type
are available on Roboflow Universe (search "PCB defect") and originate from the HRIPCB /
PKU-Market-PCB collection.

The dataset is **not redistributed in this repository**. Download it from the source you
choose and check that source's license before use.

## Approach

- YOLOv8 object detection with transfer learning from pretrained weights.
- Early stopping (patience) to avoid wasting epochs once accuracy plateaus.
- Evaluation on a held-out test split, reporting overall and per-class mAP.

## Results

mAP@0.50 on the held-out test set: **0.85** (mAP@0.50:0.95 = 0.46).

Per-class mAP@0.50:

| Defect | mAP@0.50 |
|---|---|
| missing_hole    | 0.96 |
| open_circuit    | 0.89 |
| spurious_copper | 0.87 |
| short           | 0.83 |
| mouse_bite      | 0.82 |
| spur            | 0.75 |

Detection is strongest on large, distinct features (missing hole) and weakest on small,
thin defects (spur). The small-defect difficulty is exactly the kind of challenge that
matters in automated optical inspection.

## Reproduce (Google Colab)

1. Install dependencies:
   ```bash
   pip install ultralytics roboflow
   ```
2. Download a PCB-defect dataset in YOLOv8 format (for example via the Roboflow snippet,
   which produces a `data.yaml`).
3. Train and evaluate:
   ```bash
   python train_defect.py --data /path/to/data.yaml --epochs 40 --model yolov8n.pt
   ```

## Files

- `train_defect.py` trains a YOLOv8 detector and reports test mAP.
- `requirements.txt` Python dependencies.

## Tools

Python, YOLOv8 (Ultralytics), OpenCV, Roboflow.
