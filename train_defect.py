"""
train_defect.py
Train and evaluate a YOLOv8 detector on a PCB-defect dataset (YOLOv8 format).

Usage:
    python train_defect.py --data /path/to/data.yaml --epochs 40 --model yolov8n.pt
"""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt (fast) or yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--patience", type=int, default=10)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, patience=args.patience)

    metrics = model.val(split="test")
    print("\n=== Test metrics ===")
    print("mAP@0.50     :", round(metrics.box.map50, 4))
    print("mAP@0.50:0.95:", round(metrics.box.map, 4))


if __name__ == "__main__":
    main()
