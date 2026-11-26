"""
Training model YOLO khusus deteksi JARI (finger detection).

Dataset yang direkomendasikan:
  - Roboflow Universe: "finger detection" / "hand finger" (format YOLOv8)
  - Kaggle: "finger count dataset"

Kelas default (sesuaikan dengan dataset Anda di data_finger.yaml):
  0: thumb       (ibu jari)
  1: index       (telunjuk)
  2: middle      (jari tengah)
  3: ring        (jari manis)
  4: pinky       (kelingking)

Jalankan:
    python train_finger.py
    python train_finger.py --model yolo11s.pt --epochs 150 --batch 8
"""

import argparse
import torch
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Training YOLO untuk deteksi jari")
    p.add_argument("--model", type=str, default="yolo11n.pt",
                   help="Base model: yolo11n.pt (cepat) / yolo11s.pt / yolo11m.pt (akurat)")
    p.add_argument("--data", type=str, default="data_finger.yaml",
                   help="File konfigurasi dataset jari")
    p.add_argument("--epochs", type=int, default=150,
                   help="Jumlah epoch (lebih banyak = lebih akurat, tapi lebih lama)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16,
                   help="Turunkan ke 8 atau 4 jika VRAM kurang")
    p.add_argument("--workers", type=int, default=2,
                   help="Di Windows, pakai 0-2")
    p.add_argument("--name", type=str, default="finger_detection")
    p.add_argument("--lr0", type=float, default=0.01,
                   help="Learning rate awal")
    p.add_argument("--pretrained", action="store_true", default=True,
                   help="Mulai dari pretrained COCO weights")
    return p.parse_args()


def main():
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  GPU tidak tersedia, menggunakan CPU (training akan lambat)")

    model = YOLO(args.model)

    print(f"\n🚀 Mulai training: {args.epochs} epoch, batch={args.batch}, imgsz={args.imgsz}")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        name=args.name,
        lr0=args.lr0,
        patience=30,             # early stopping jika tidak ada perbaikan
        # Augmentasi untuk jari (tidak flip agar kiri/kanan tidak tertukar)
        fliplr=0.0,
        flipud=0.0,
        degrees=15.0,            # rotasi ±15°
        translate=0.1,
        scale=0.5,
        shear=5.0,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.1,
        plots=True,
        save=True,
        save_period=20,          # simpan checkpoint tiap 20 epoch
        val=True,
        verbose=True,
    )

    print("\n📊 Evaluasi model terbaik...")
    metrics = model.val()
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"mAP50-95 : {metrics.box.map:.4f}")
    print(f"\n✅ Model terbaik: runs/detect/{args.name}/weights/best.pt")
    print("Salin ke folder proyek sebagai 'best.pt' lalu jalankan:")
    print(f"  python finger_detect.py --mode yolo --weights best.pt")


if __name__ == "__main__":
    # WAJIB di Windows agar multiprocessing DataLoader tidak error
    main()
