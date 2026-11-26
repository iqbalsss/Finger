"""
Deteksi Jari Real-Time menggunakan YOLO + MediaPipe Tasks API (versi terbaru).

Mode:
  --mode mediapipe : MediaPipe HandLandmarker (tidak perlu training, langsung jalan)
  --mode yolo      : Model YOLO custom (butuh best.pt dari training)
  --mode hybrid    : YOLO deteksi tangan, MediaPipe hitung jari di ROI

Jalankan:
    python finger_detect.py --mode mediapipe
    python finger_detect.py --mode yolo --weights best.pt
    python finger_detect.py --mode hybrid --weights best.pt

Tombol:
    q / ESC : keluar
    s       : simpan screenshot
"""

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np


# ──────────────────────────────────────────────
#  Konstanta
# ──────────────────────────────────────────────

COLORS = {
    "green":  (0, 255, 0),
    "orange": (0, 165, 255),
    "white":  (255, 255, 255),
    "yellow": (0, 255, 255),
    "red":    (0, 0, 255),
    "cyan":   (255, 255, 0),
    "pink":   (147, 112, 219),
    "gray":   (180, 180, 180),
}

FINGER_NAMES  = ["Ibu Jari", "Telunjuk", "Tengah", "Manis", "Kelingking"]
TIP_IDS       = [4, 8, 12, 16, 20]   # ujung tiap jari
PIP_IDS       = [3, 6, 10, 14, 18]   # sendi kedua (untuk cek lipatan)

GESTURE_MAP = {
    0: "Kepalan",
    1: "Satu",
    2: "Dua / Peace",
    3: "Tiga",
    4: "Empat",
    5: "Lima / Open Palm",
}

# Koneksi tulang tangan untuk gambar skeleton
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),(0,17),
]

# URL model MediaPipe HandLandmarker
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path("hand_landmarker.task")


# ──────────────────────────────────────────────
#  Download model MediaPipe jika belum ada
# ──────────────────────────────────────────────

def ensure_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    print(f"Mengunduh model MediaPipe HandLandmarker (~9 MB)...")
    print(f"URL: {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, _progress_hook)
        print(f"\nModel tersimpan di: {MODEL_PATH}")
    except Exception as e:
        MODEL_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            f"Gagal mengunduh model: {e}\n"
            f"Unduh manual dari:\n  {MODEL_URL}\n"
            f"Simpan sebagai 'hand_landmarker.task' di folder {Path.cwd()}"
        )
    return MODEL_PATH


def _progress_hook(block, block_size, total_size):
    downloaded = block * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar = int(pct / 2)
        print(f"\r  [{'█'*bar}{'░'*(50-bar)}] {pct:.0f}%", end="", flush=True)


# ──────────────────────────────────────────────
#  Gambar skeleton tangan secara manual
# ──────────────────────────────────────────────

def draw_hand_skeleton(frame, landmarks_px: list[tuple]):
    """Gambar titik & koneksi landmark tangan."""
    # Koneksi
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, landmarks_px[a], landmarks_px[b], COLORS["gray"], 1)

    # Titik landmark
    for i, pt in enumerate(landmarks_px):
        color = COLORS["orange"] if i in TIP_IDS else COLORS["green"]
        radius = 7 if i in TIP_IDS else 4
        cv2.circle(frame, pt, radius, color, -1)
        cv2.circle(frame, pt, radius, COLORS["white"], 1)


def count_fingers(lm, handedness_label: str) -> tuple[int, list[int]]:
    """
    Hitung jari yang terangkat dari daftar landmark NormalizedLandmark.
    Mengembalikan (jumlah, [0/1 per jari]).
    """
    fingers = []

    # Ibu jari: bandingkan posisi X (kiri/kanan tangan berbeda)
    if handedness_label == "Right":
        fingers.append(1 if lm[TIP_IDS[0]].x < lm[TIP_IDS[0] - 1].x else 0)
    else:
        fingers.append(1 if lm[TIP_IDS[0]].x > lm[TIP_IDS[0] - 1].x else 0)

    # 4 jari lainnya: tip lebih tinggi dari PIP (y lebih kecil = lebih ke atas)
    for i in range(1, 5):
        fingers.append(1 if lm[TIP_IDS[i]].y < lm[PIP_IDS[i]].y else 0)

    return sum(fingers), fingers


# ──────────────────────────────────────────────
#  Panel HUD
# ──────────────────────────────────────────────

def draw_info_panel(frame, fps: float, mode: str, hand_results: list[dict]):
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (340, 130), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"FPS : {fps:5.1f}", (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLORS["green"], 2)
    cv2.putText(frame, f"Mode: {mode.upper()}", (15, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["yellow"], 2)

    if hand_results:
        total = sum(r["count"] for r in hand_results)
        gesture = GESTURE_MAP.get(total, f"{total} jari")
        cv2.putText(frame, f"Jari : {total}  ({gesture})", (15, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["orange"], 2)
        cv2.putText(frame, f"Tangan: {len(hand_results)}", (15, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["white"], 1)


# ──────────────────────────────────────────────
#  Mode MediaPipe (Tasks API — versi terbaru)
# ──────────────────────────────────────────────

def run_mediapipe(args):
    try:
        import mediapipe as mp
    except ImportError:
        raise ImportError("Jalankan: pip install mediapipe")

    # Coba Tasks API baru dulu, fallback ke solutions API lama
    try:
        BaseOptions          = mp.tasks.BaseOptions
        HandLandmarker       = mp.tasks.vision.HandLandmarker
        HandLandmarkerOpts   = mp.tasks.vision.HandLandmarkerOptions
        RunningMode          = mp.tasks.vision.RunningMode
        use_tasks_api        = True
    except AttributeError:
        use_tasks_api = False

    if use_tasks_api:
        _run_mediapipe_tasks(args, mp)
    else:
        _run_mediapipe_solutions(args, mp)


def _run_mediapipe_tasks(args, mp):
    """MediaPipe Tasks API — mediapipe >= 0.10.x terbaru."""
    model_path = ensure_model()

    BaseOptions        = mp.tasks.BaseOptions
    HandLandmarker     = mp.tasks.vision.HandLandmarker
    HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
    RunningMode        = mp.tasks.vision.RunningMode

    options = HandLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = _open_capture(args.source, args.width, args.height)
    fps, prev_time = 0.0, time.time()
    shot_id = 0

    print("MediaPipe Tasks API aktif. Tekan 'q'/ESC untuk keluar, 's' screenshot.")

    WIN_NAME = "Deteksi Jari - MediaPipe"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 960, 540)
    cv2.moveWindow(WIN_NAME, 100, 100)   # paksa muncul di pojok kiri atas

    with HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)

            hand_results = []

            for hand_lm, handedness_list in zip(
                result.hand_landmarks,
                result.handedness
            ):
                label = handedness_list[0].category_name  # "Left" / "Right"

                # Konversi ke koordinat piksel
                pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lm]

                # Gambar skeleton
                draw_hand_skeleton(frame, pts_px)

                # Hitung jari
                count, fingers_up = count_fingers(hand_lm, label)
                hand_results.append({"label": label, "count": count, "fingers": fingers_up})

                # Label nama jari yang terangkat
                for i, (tip_id, up) in enumerate(zip(TIP_IDS, fingers_up)):
                    if up:
                        cx, cy = pts_px[tip_id]
                        cv2.putText(frame, FINGER_NAMES[i], (cx + 10, cy - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["yellow"], 1)

                # Jumlah jari di pergelangan
                wx, wy = pts_px[0]
                cv2.putText(frame, f"{label}: {count}", (wx - 25, wy + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLORS["cyan"], 2)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_info_panel(frame, fps, "mediapipe", hand_results)
            cv2.imshow(WIN_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = f"screenshot_{shot_id:03d}.jpg"
                cv2.imwrite(name, frame)
                print(f"Disimpan: {name}")
                shot_id += 1

    cap.release()
    cv2.destroyAllWindows()


def _run_mediapipe_solutions(args, mp):
    """Fallback: MediaPipe solutions API — mediapipe <= 0.10.9."""
    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = _open_capture(args.source, args.width, args.height)
    fps, prev_time = 0.0, time.time()
    shot_id = 0

    print("MediaPipe Solutions API aktif. Tekan 'q'/ESC untuk keluar, 's' screenshot.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_flip:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand_results = []

        if result.multi_hand_landmarks:
            for hand_lm, handedness in zip(
                result.multi_hand_landmarks, result.multi_handedness
            ):
                label = handedness.classification[0].label
                mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

                lm    = hand_lm.landmark
                pts   = [(int(l.x * w), int(l.y * h)) for l in lm]
                count, fingers_up = count_fingers(lm, label)
                hand_results.append({"label": label, "count": count, "fingers": fingers_up})

                for i, (tip_id, up) in enumerate(zip(TIP_IDS, fingers_up)):
                    if up:
                        cx, cy = pts[tip_id]
                        cv2.putText(frame, FINGER_NAMES[i], (cx + 10, cy - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["yellow"], 1)

                wx, wy = pts[0]
                cv2.putText(frame, f"{label}: {count}", (wx - 25, wy + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLORS["cyan"], 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_info_panel(frame, fps, "mediapipe", hand_results)
        cv2.imshow("Deteksi Jari - MediaPipe", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            name = f"screenshot_{shot_id:03d}.jpg"
            cv2.imwrite(name, frame)
            print(f"Disimpan: {name}")
            shot_id += 1

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


# ──────────────────────────────────────────────
#  Mode YOLO
# ──────────────────────────────────────────────

def run_yolo(args):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("Jalankan: pip install ultralytics")

    if not Path(args.weights).exists():
        raise FileNotFoundError(
            f"Model '{args.weights}' tidak ditemukan.\n"
            "Latih dulu dengan: python train_finger.py\n"
            "Atau unduh model dari Roboflow Universe."
        )

    model = YOLO(args.weights)
    cap = _open_capture(args.source, args.width, args.height)
    fps, prev_time = 0.0, time.time()
    shot_id = 0

    print(f"YOLO aktif | Kelas: {model.names}")
    print("Tekan 'q'/ESC untuk keluar, 's' screenshot.")

    WIN_NAME = "Deteksi Jari - YOLO"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 960, 540)
    cv2.moveWindow(WIN_NAME, 100, 100)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_flip:
            frame = cv2.flip(frame, 1)

        results  = model.predict(frame, conf=args.conf, iou=args.iou,
                                 imgsz=args.imgsz, device=args.device, verbose=False)
        result   = results[0]
        annotated = result.plot()

        num_fingers  = len(result.boxes)
        hand_results = [{"count": num_fingers}]

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_info_panel(annotated, fps, "yolo", hand_results)
        cv2.imshow(WIN_NAME, annotated)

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


# ──────────────────────────────────────────────
#  Mode Hybrid: YOLO deteksi tangan + MediaPipe hitung jari
# ──────────────────────────────────────────────

def run_hybrid(args):
    try:
        from ultralytics import YOLO
        import mediapipe as mp
    except ImportError as e:
        raise ImportError(f"Paket hilang: {e}. Pasang: pip install ultralytics mediapipe")

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Model '{args.weights}' tidak ditemukan.")

    model = YOLO(args.weights)
    model_path = ensure_model()

    BaseOptions        = mp.tasks.BaseOptions
    HandLandmarker     = mp.tasks.vision.HandLandmarker
    HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
    RunningMode        = mp.tasks.vision.RunningMode

    options = HandLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )

    cap = _open_capture(args.source, args.width, args.height)
    fps, prev_time = 0.0, time.time()
    shot_id = 0

    with HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            # YOLO: deteksi bounding box tangan
            yolo_res = model.predict(frame, conf=args.conf, iou=args.iou,
                                     imgsz=args.imgsz, device=args.device, verbose=False)[0]

            hand_results = []

            for box in yolo_res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                pad = 20
                rx1 = max(0, x1 - pad); ry1 = max(0, y1 - pad)
                rx2 = min(w, x2 + pad);  ry2 = min(h, y2 + pad)

                roi     = frame[ry1:ry2, rx1:rx2]
                rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_roi)
                result  = detector.detect(mp_img)

                count = 0
                if result.hand_landmarks:
                    hand_lm   = result.hand_landmarks[0]
                    label     = result.handedness[0][0].category_name
                    rh, rw    = roi.shape[:2]
                    pts_local = [(int(lm.x * rw), int(lm.y * rh)) for lm in hand_lm]
                    pts_global = [(rx1 + x, ry1 + y) for x, y in pts_local]

                    draw_hand_skeleton(frame, pts_global)
                    count, fingers_up = count_fingers(hand_lm, label)
                    hand_results.append({"count": count})

                # Gambar box YOLO
                cls_id   = int(box.cls[0])
                conf_val = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS["orange"], 2)
                cv2.putText(frame,
                            f"{model.names[cls_id]} {conf_val:.2f} | Jari: {count}",
                            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["yellow"], 2)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_info_panel(frame, fps, "hybrid", hand_results)
            cv2.imshow("Deteksi Jari - Hybrid", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = f"screenshot_{shot_id:03d}.jpg"
                cv2.imwrite(name, frame)
                print(f"Disimpan: {name}")
                shot_id += 1

    cap.release()
    cv2.destroyAllWindows()


# ──────────────────────────────────────────────
#  Helper
# ──────────────────────────────────────────────

def _open_capture(source: str, width: int, height: int) -> cv2.VideoCapture:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka sumber video: {source}")
    return cap


def parse_args():
    p = argparse.ArgumentParser(description="Deteksi Jari - YOLO / MediaPipe / Hybrid")
    p.add_argument("--mode", choices=["mediapipe", "yolo", "hybrid"], default="mediapipe")
    p.add_argument("--weights", type=str, default="best.pt")
    p.add_argument("--source",  type=str, default="0")
    p.add_argument("--conf",    type=float, default=0.5)
    p.add_argument("--iou",     type=float, default=0.45)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--device",  type=str,   default=None)
    p.add_argument("--width",   type=int,   default=1280)
    p.add_argument("--height",  type=int,   default=720)
    p.add_argument("--no-flip", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    {"mediapipe": run_mediapipe, "yolo": run_yolo, "hybrid": run_hybrid}[args.mode](args)
