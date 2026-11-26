"""
Interactive Finger Gesture Visual Effects (AR Magic Hands).

Setiap pola jari memicu efek visual khusus:
  1. ☝️ Telunjuk Saja    -> Laser Beam & Sparks
  2. ✌️ Peace / V-Sign   -> Sparkle & Star Particles
  3. 🤟 Spider-Man/Rock -> Electric Lightning Web
  4. 🖐️ Telapak Terbuka  -> Doctor Strange Rotating Magic Shield
  5. ✊ Kepalan         -> Fire Aura Energy

Jalankan di CMD:
    python finger_magic_effects.py
"""

import math
import random
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ──────────────────────────────────────────────
#  Model Download & Setup
# ──────────────────────────────────────────────
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path("hand_landmarker.task")

def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        print("Mengunduh model hand_landmarker.task...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH

TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [3, 6, 10, 14, 18]

# ──────────────────────────────────────────────
#  Particle System
# ──────────────────────────────────────────────
class Particle:
    def __init__(self, x, y, color, vx=None, vy=None, size=None, life=None):
        self.x = float(x)
        self.y = float(y)
        self.color = color
        self.vx = vx if vx is not None else random.uniform(-3, 3)
        self.vy = vy if vy is not None else random.uniform(-4, 1)
        self.size = size if size is not None else random.uniform(3, 7)
        self.life = life if life is not None else random.randint(15, 30)
        self.max_life = self.life

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 1
        self.size = max(0.5, self.size * 0.95)

    def draw(self, frame):
        if self.life > 0:
            alpha = self.life / self.max_life
            c = tuple(int(ch * alpha) for ch in self.color)
            cv2.circle(frame, (int(self.x), int(self.y)), int(self.size), c, -1)


particles = []


# ──────────────────────────────────────────────
#  Efek-Efek Khusus
# ──────────────────────────────────────────────

def effect_laser(frame, tip_pt):
    """Laser menembak ke atas dari ujung jari telunjuk + percikan."""
    x, y = tip_pt
    # Gambar glow sinar laser
    cv2.line(frame, (x, y), (x, 0), (255, 255, 255), 8)
    cv2.line(frame, (x, y), (x, 0), (0, 255, 255), 4)
    cv2.line(frame, (x, y), (x, 0), (0, 140, 255), 2)
    # Orb cahaya di ujung jari
    cv2.circle(frame, (x, y), 16, (0, 255, 255), -1)
    cv2.circle(frame, (x, y), 10, (255, 255, 255), -1)

    # Spawn percikan spark
    for _ in range(4):
        particles.append(Particle(x, y, (0, 255, 255), vx=random.uniform(-4, 4), vy=random.uniform(-5, 2)))


def effect_sparkles(frame, tip_pts):
    """Partikel warna-warni keluar dari ujung 2 jari (Peace)."""
    palette = [(255, 105, 180), (0, 255, 255), (147, 112, 219), (50, 205, 50), (255, 255, 255)]
    for pt in tip_pts:
        cv2.circle(frame, pt, 12, (255, 255, 255), -1)
        cv2.circle(frame, pt, 18, (255, 105, 180), 2)
        for _ in range(3):
            particles.append(Particle(pt[0], pt[1], random.choice(palette),
                                      vx=random.uniform(-3, 3), vy=random.uniform(-3, 3), size=random.uniform(4, 8)))


def effect_lightning(frame, tip_pts):
    """Petir listrik menyambar antar jari (Spider-Man / Rock sign)."""
    if len(tip_pts) < 2:
        return
    for i in range(len(tip_pts) - 1):
        pt1, pt2 = tip_pts[i], tip_pts[i + 1]
        # Gambar garis petir bergerigi
        steps = 6
        curr = list(pt1)
        for s in range(1, steps + 1):
            t = s / steps
            tx = int(pt1[0] + (pt2[0] - pt1[0]) * t + random.randint(-15, 15))
            ty = int(pt1[1] + (pt2[1] - pt1[1]) * t + random.randint(-15, 15))
            if s == steps:
                tx, ty = pt2
            cv2.line(frame, tuple(curr), (tx, ty), (255, 255, 200), 2)
            cv2.line(frame, tuple(curr), (tx, ty), (255, 200, 0), 4)
            curr = [tx, ty]


shield_angle = 0.0

def effect_magic_shield(frame, center, radius=90):
    """Perisai sihir mistis berputar gaya Doctor Strange."""
    global shield_angle
    cx, cy = center
    shield_angle += 0.08

    # Cincin luar
    cv2.circle(frame, (cx, cy), radius, (0, 165, 255), 3)
    cv2.circle(frame, (cx, cy), radius - 15, (0, 215, 255), 2)
    cv2.circle(frame, (cx, cy), radius + 10, (0, 100, 255), 1)

    # Poligon segi-8 di dalam perisai yang berputar
    num_points = 8
    poly_pts = []
    for i in range(num_points):
        a = shield_angle + i * (2 * math.pi / num_points)
        px = int(cx + (radius - 20) * math.cos(a))
        py = int(cy + (radius - 20) * math.sin(a))
        poly_pts.append([px, py])
    poly_pts = np.array(poly_pts, np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [poly_pts], isClosed=True, color=(0, 230, 255), thickness=2)

    # Bintang rune dalam
    for i in range(4):
        a1 = -shield_angle + i * (math.pi / 2)
        a2 = a1 + math.pi
        p1 = (int(cx + (radius - 35) * math.cos(a1)), int(cy + (radius - 35) * math.sin(a1)))
        p2 = (int(cx + (radius - 35) * math.cos(a2)), int(cy + (radius - 35) * math.sin(a2)))
        cv2.line(frame, p1, p2, (0, 140, 255), 2)

    # Percikan api melayang di sekeliling perisai
    for _ in range(2):
        rand_a = random.uniform(0, 2 * math.pi)
        sp_x = int(cx + radius * math.cos(rand_a))
        sp_y = int(cy + radius * math.sin(rand_a))
        particles.append(Particle(sp_x, sp_y, (0, random.randint(140, 255), 255),
                                  vx=random.uniform(-1, 1), vy=random.uniform(-2, 0), size=random.uniform(2, 5)))


def effect_fire_aura(frame, center):
    """Aura energi api membara dari kepalan tangan."""
    cx, cy = center
    for _ in range(6):
        c = random.choice([(0, 69, 255), (0, 140, 255), (0, 215, 255)])
        particles.append(Particle(
            cx + random.randint(-30, 30),
            cy + random.randint(-20, 20),
            color=c,
            vx=random.uniform(-2, 2),
            vy=random.uniform(-7, -2),
            size=random.uniform(5, 12),
            life=random.randint(15, 25)
        ))


# ──────────────────────────────────────────────
#  Deteksi Pola Jari (Classification)
# ──────────────────────────────────────────────

def classify_gesture(lm, handedness: str):
    """
    Mengembalikan pola 5 jari [thumb, index, middle, ring, pinky]
    dan nama gesturnya.
    """
    fingers = []

    # Ibu Jari
    if handedness == "Right":
        fingers.append(1 if lm[TIP_IDS[0]].x < lm[TIP_IDS[0] - 1].x else 0)
    else:
        fingers.append(1 if lm[TIP_IDS[0]].x > lm[TIP_IDS[0] - 1].x else 0)

    # 4 Jari lainnya
    for i in range(1, 5):
        fingers.append(1 if lm[TIP_IDS[i]].y < lm[PIP_IDS[i]].y else 0)

    # Pola Gestur
    if fingers == [0, 1, 0, 0, 0]:
        return "LASER", fingers          # ☝️ 1 Jari
    elif fingers == [0, 1, 1, 0, 0]:
        return "PEACE", fingers          # ✌️ 2 Jari
    elif fingers == [1, 1, 0, 0, 1] or fingers == [0, 1, 0, 0, 1]:
        return "LIGHTNING", fingers      # 🤟 Spider-Man / Rock
    elif sum(fingers) == 5:
        return "SHIELD", fingers         # 🖐️ Buka 5 Jari
    elif sum(fingers) == 0:
        return "FIRE", fingers           # ✊ Kepalan
    else:
        return "NORMAL", fingers


# ──────────────────────────────────────────────
#  Main Loop
# ──────────────────────────────────────────────

def main():
    import mediapipe as mp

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

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    WIN_NAME = "AR Magic Hands - Finger Gesture Effects"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 960, 540)
    cv2.moveWindow(WIN_NAME, 100, 100)

    print("=" * 55)
    print("✨ AR MAGIC HANDS AKTIF ✨")
    print("Cobalah pola jari berikut ke kamera:")
    print("  1. ☝️ Telunjuk Saja    -> Laser Beam")
    print("  2. ✌️ Dua Jari (Peace) -> Sparkle Magic")
    print("  3. 🤟 Rock / Spidey   -> Electric Lightning")
    print("  4. 🖐️ Lima Jari Buka   -> Magic Shield")
    print("  5. ✊ Kepalan Tangan   -> Fire Energy Aura")
    print("Tekan 'q' untuk keluar.")
    print("=" * 55)

    with HandLandmarker.create_from_options(options) as detector:
        prev_time = time.time()
        fps = 0.0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)

            active_gesture_text = "Tunjukkan Gestur Jari!"

            if result.hand_landmarks:
                for hand_lm, handedness_list in zip(result.hand_landmarks, result.handedness):
                    label = handedness_list[0].category_name
                    pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lm]

                    gesture, fingers = classify_gesture(hand_lm, label)

                    # Pusat telapak tangan (rata-rata pergelangan dan pangkal jari)
                    palm_cx = int((pts_px[0][0] + pts_px[9][0]) / 2)
                    palm_cy = int((pts_px[0][1] + pts_px[9][1]) / 2)

                    if gesture == "LASER":
                        effect_laser(frame, pts_px[8])  # ujung telunjuk
                        active_gesture_text = "⚡ LASER BEAM!"
                    elif gesture == "PEACE":
                        effect_sparkles(frame, [pts_px[8], pts_px[12]])  # telunjuk & tengah
                        active_gesture_text = "✨ SPARKLE STARS!"
                    elif gesture == "LIGHTNING":
                        # Ujung jari yang terangkat
                        raised_tips = [pts_px[t] for i, t in enumerate(TIP_IDS) if fingers[i] == 1]
                        effect_lightning(frame, raised_tips)
                        active_gesture_text = "⚡ ELECTRIC LIGHTNING!"
                    elif gesture == "SHIELD":
                        effect_magic_shield(frame, (palm_cx, palm_cy), radius=100)
                        active_gesture_text = "🛡️ DOCTOR STRANGE SHIELD!"
                    elif gesture == "FIRE":
                        effect_fire_aura(frame, (palm_cx, palm_cy))
                        active_gesture_text = "🔥 FIRE AURA ENERGY!"

            # Update & Gambar semua partikel
            global particles
            particles = [p for p in particles if p.life > 0]
            for p in particles:
                p.update()
                p.draw(frame)

            # Hitung FPS
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
            prev_time = now

            # HUD Display
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (450, 75), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, active_gesture_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 215, 255), 2)

            cv2.imshow(WIN_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
