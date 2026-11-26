"""Test kamera tanpa window — simpan foto langsung ke file."""
import cv2

for idx in [0, 1]:
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        print(f"Index {idx}: tidak bisa dibuka")
        continue
    ret, frame = cap.read()
    cap.release()
    if ret:
        filename = f"test_cam_{idx}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Index {idx}: OK! Foto disimpan -> {filename}")
    else:
        print(f"Index {idx}: terbuka tapi gagal baca frame")
