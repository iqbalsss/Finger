"""
Deteksi gerakan tangan (hand gesture) real-time menggunakan YOLO + webcam.

Jalankan:
    python detect.py --weights best.pt
    python detect.py --weights best.pt --source 1 --conf 0.5
    python detect.py --weights best.pt --source video.mp4

Tombol:
    q / ESC : keluar
    s       : simpan screenshot
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Deteksi gesture tangan dengan YOLO")
    p.add_argument("--weights", type=str, default="best.pt",
                   help="Path model YOLO hasil training (.pt)")
    p.add_argument("--source", type=str, default="0",
                   help="Index webcam (0,1,..) atau path file video")
    p.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="IoU threshold untuk NMS")
    p.add_argument("--imgsz", type=int, default=640, help="Ukuran input inferensi")
    p.add_argument("--device", type=str, default=None,
                   help="'cpu', '0' (GPU pertama), dst. Default: otomatis")
    p.add_argument("--width", type=int, default=1280, help="Lebar frame webcam")
    p.add_argument("--height", type=int, default=720, help="Tinggi frame webcam")
    p.add_argument("--no-flip", action="store_true",
                   help="Matikan mirror (flip horizontal) pada webcam")
    return p.parse_args()


def open_capture(source: str, width: int, height: int) -> cv2.VideoCapture:
    if source.isdigit():
        # CAP_DSHOW membuat webcam terbuka lebih cepat di Windows
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def main():
    args = parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(
            f"Model '{args.weights}' tidak ditemukan. "
            "Latih dulu dengan train.py atau letakkan file best.pt di folder proyek."
        )

    model = YOLO(args.weights)
    is_webcam = args.source.isdigit()
    cap = open_capture(args.source, args.width, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka sumber video: {args.source}")

    print(f"Kelas model: {model.names}")
    print("Tekan 'q' atau ESC untuk keluar, 's' untuk screenshot.")

    prev_time = time.time()
    fps = 0.0
    shot_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if is_webcam and not args.no_flip:
            frame = cv2.flip(frame, 1)

        results = model.predict(
            frame,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()  # gambar bounding box + label

        # Ringkasan gesture yang terdeteksi
        detected = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            detected.append(f"{model.names[cls_id]} {float(box.conf[0]):.2f}")

        # Hitung FPS (dihaluskan)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now

        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        if detected:
            cv2.putText(annotated, "Gesture: " + ", ".join(detected), (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        cv2.imshow("Deteksi Gesture Tangan - YOLO", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            name = f"screenshot_{shot_id:03d}.jpg"
            cv2.imwrite(name, annotated)
            print(f"Disimpan: {name}")
            shot_id += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
