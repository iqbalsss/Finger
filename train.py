"""
Training model YOLO untuk deteksi gesture tangan.

Siapkan dataset format YOLO (lihat data.yaml), lalu jalankan:
    python train.py
    python train.py --model yolo11s.pt --epochs 100 --batch 16

Hasil terbaik tersimpan di: runs/detect/hand_gesture/weights/best.pt
"""

import argparse

import torch
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Training YOLO gesture tangan")
    p.add_argument("--model", type=str, default="yolo11n.pt",
                   help="Model pretrained: yolo11n.pt (cepat) / yolo11s.pt / yolo11m.pt (lebih akurat)")
    p.add_argument("--data", type=str, default="data.yaml", help="File konfigurasi dataset")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16,
                   help="Turunkan (mis. 8 atau 4) jika VRAM GPU kurang")
    p.add_argument("--workers", type=int, default=2,
                   help="Di Windows, nilai kecil (0-4) lebih aman")
    p.add_argument("--name", type=str, default="hand_gesture")
    return p.parse_args()


def main():
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Device: {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        name=args.name,
        patience=30,        # early stopping
        fliplr=0.0,         # matikan flip horizontal agar gesture kiri/kanan tidak tertukar
        degrees=10.0,       # rotasi ringan
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        plots=True,
    )

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    print("Model terbaik: runs/detect/%s/weights/best.pt" % args.name)


if __name__ == "__main__":
    # Wajib di Windows agar multiprocessing DataLoader tidak error
    main()
