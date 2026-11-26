"""
Script bantu untuk mengumpulkan dataset jari dari webcam.

Cara pakai:
    python collect_dataset.py --class_name thumb --num_images 300
    python collect_dataset.py --class_name index --num_images 300
    (ulangi untuk tiap kelas jari)

Tombol:
    SPACE / c : capture gambar
    a         : auto-capture (tekan sekali, jeda 0.5 detik tiap foto)
    q / ESC   : keluar
"""

import argparse
import time
from pathlib import Path

import cv2


CLASS_IDS = {
    "thumb":  0,
    "index":  1,
    "middle": 2,
    "ring":   3,
    "pinky":  4,
    "zero":   0,
    "one":    1,
    "two":    2,
    "three":  3,
    "four":   4,
    "five":   5,
}


def parse_args():
    p = argparse.ArgumentParser(description="Kumpulkan dataset jari dari webcam")
    p.add_argument("--class_name", type=str, required=True,
                   choices=list(CLASS_IDS.keys()),
                   help="Nama kelas yang sedang difoto")
    p.add_argument("--split", type=str, default="train",
                   choices=["train", "val"],
                   help="Masuk ke folder train atau val")
    p.add_argument("--num_images", type=int, default=300,
                   help="Target jumlah gambar yang dikumpulkan")
    p.add_argument("--out_dir", type=str, default="dataset_finger",
                   help="Folder dataset output")
    p.add_argument("--source", type=str, default="0")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--auto_interval", type=float, default=0.5,
                   help="Jeda antar foto saat mode auto (detik)")
    return p.parse_args()


def main():
    args = parse_args()
    class_id = CLASS_IDS[args.class_name]

    img_dir = Path(args.out_dir) / "images" / args.split
    lbl_dir = Path(args.out_dir) / "labels" / args.split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # Hitung file yang sudah ada
    existing = list(img_dir.glob(f"{args.class_name}_*.jpg"))
    count = len(existing)

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source,
                           cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise RuntimeError("Tidak bisa membuka webcam.")

    auto_mode = False
    last_capture = 0.0

    print(f"Kelas: {args.class_name} (id={class_id})")
    print(f"Target: {args.num_images} gambar | Tersimpan: {count}")
    print("SPACE/c=capture | a=auto | q/ESC=keluar")

    while count < args.num_images:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        display = frame.copy()

        # Status bar
        cv2.rectangle(display, (0, 0), (frame.shape[1], 50), (30, 30, 30), -1)
        cv2.putText(display,
                    f"Kelas: {args.class_name}  |  {count}/{args.num_images}  |  "
                    f"{'AUTO' if auto_mode else 'MANUAL'}",
                    (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # ROI guide (kotak tengah)
        h, w = frame.shape[:2]
        margin_x, margin_y = w // 5, h // 6
        cv2.rectangle(display,
                      (margin_x, margin_y),
                      (w - margin_x, h - margin_y),
                      (0, 200, 255), 2)
        cv2.putText(display, "Posisikan jari di sini",
                    (margin_x + 5, margin_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

        now = time.time()
        do_capture = False

        if auto_mode and (now - last_capture) >= args.auto_interval:
            do_capture = True

        cv2.imshow("Kumpulkan Dataset Jari", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        if key in (ord("c"), ord(" ")):
            do_capture = True
        if key == ord("a"):
            auto_mode = not auto_mode
            print(f"Auto-capture: {'ON' if auto_mode else 'OFF'}")

        if do_capture:
            # Simpan gambar
            stem = f"{args.class_name}_{count:05d}"
            img_path = img_dir / f"{stem}.jpg"
            lbl_path = lbl_dir / f"{stem}.txt"
            cv2.imwrite(str(img_path), frame)

            # Label: bounding box = seluruh gambar (1 kelas per gambar)
            # Untuk anotasi bounding box detail, gunakan LabelImg setelah pengumpulan.
            # Format: class_id  x_center  y_center  width  height (ternormalisasi)
            with open(lbl_path, "w") as f:
                f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")

            count += 1
            last_capture = now
            print(f"  [{count}/{args.num_images}] Disimpan: {img_path.name}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSelesai! Total {count} gambar tersimpan di {img_dir}")
    print("Tips: Buka gambar di LabelImg untuk membuat bounding box yang lebih akurat.")


if __name__ == "__main__":
    main()
