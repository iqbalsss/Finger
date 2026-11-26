"""
Script test kamera sederhana.
Jalankan: python test_camera.py
"""
import cv2

print("=" * 40)
print("SCAN KAMERA...")
print("=" * 40)

found = []
for i in range(6):
    # Coba tanpa CAP_DSHOW
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        status = "OK - bisa baca frame" if ret else "Terbuka tapi GAGAL baca frame"
        print(f"  Index {i}: {status}")
        found.append((i, "normal"))
        cap.release()
    else:
        # Coba dengan CAP_DSHOW (khusus Windows)
        cap2 = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap2.isOpened():
            ret, frame = cap2.read()
            status = "OK (DSHOW) - bisa baca frame" if ret else "Terbuka (DSHOW) tapi GAGAL baca frame"
            print(f"  Index {i}: {status}")
            found.append((i, "dshow"))
            cap2.release()
        else:
            print(f"  Index {i}: tidak ada kamera")

print("=" * 40)

if not found:
    print("❌ TIDAK ADA KAMERA TERDETEKSI!")
    print("\nCek:")
    print("  1. Kabel USB webcam sudah terpasang?")
    print("  2. Buka Device Manager → Imaging Devices → ada webcam?")
    print("  3. Coba cabut & pasang ulang USB webcam")
else:
    idx, mode = found[0]
    print(f"✅ Kamera ditemukan di index: {[f[0] for f in found]}")
    print(f"\nCoba tampilkan kamera index {idx}...")

    if mode == "dshow":
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(idx)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Window kamera akan muncul. Tekan 'q' untuk keluar.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal baca frame!")
            break
        cv2.putText(frame, f"Kamera Index {idx} - Tekan Q untuk keluar",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Test Kamera", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSekarang jalankan:")
    print(f"  python finger_detect.py --mode mediapipe --source {idx}")
