"""
Otomatis pisahkan dataset dari folder train ke val (80/20).

Jalankan setelah semua foto sudah dilabel:
    python split_dataset.py
    python split_dataset.py --ratio 0.2   # 20% untuk val (default)
"""

import argparse
import random
import shutil
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="dataset_finger",
                   help="Folder root dataset")
    p.add_argument("--ratio", type=float, default=0.2,
                   help="Proporsi data validasi (default: 0.2 = 20%%)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    root      = Path(args.dataset)
    img_train = root / "images" / "train"
    lbl_train = root / "labels" / "train"
    img_val   = root / "images" / "val"
    lbl_val   = root / "labels" / "val"

    img_val.mkdir(parents=True, exist_ok=True)
    lbl_val.mkdir(parents=True, exist_ok=True)

    # Ambil semua gambar yang sudah punya label
    images = [f for f in img_train.glob("*.jpg")
              if (lbl_train / f.with_suffix(".txt").name).exists()]
    images += [f for f in img_train.glob("*.png")
               if (lbl_train / f.with_suffix(".txt").name).exists()]

    if not images:
        print("❌ Tidak ada gambar berlabel di", img_train)
        print("   Pastikan sudah labeling dengan LabelImg dulu.")
        return

    random.shuffle(images)
    n_val = max(1, int(len(images) * args.ratio))
    val_imgs = images[:n_val]

    print(f"Total gambar berlabel : {len(images)}")
    print(f"Dipindah ke val       : {n_val} ({args.ratio*100:.0f}%)")
    print(f"Tetap di train        : {len(images) - n_val} ({(1-args.ratio)*100:.0f}%)")
    print()

    for img_path in val_imgs:
        lbl_path = lbl_train / img_path.with_suffix(".txt").name

        shutil.move(str(img_path), str(img_val / img_path.name))
        if lbl_path.exists():
            shutil.move(str(lbl_path), str(lbl_val / lbl_path.name))

        print(f"  Pindah: {img_path.name}")

    print(f"\n✅ Selesai! Sekarang jalankan training:")
    print(f"   python train_finger.py")


if __name__ == "__main__":
    main()
