import os
import warnings

os.environ['GLOG_minloglevel'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '0'
warnings.filterwarnings('ignore')

import cv2
from ultralytics import YOLO
import torch
import time
import collections
import numpy as np
import threading
import queue
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import urllib.request

# ════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════
MODEL_PATH = 'yolov8s.pt'
CAMERA_INDEX = 0
RESOLUTION = (1280, 720)
CONF_THRESH = 0.45
IOU_THRESH = 0.45
FILTER_CLASSES = None

DRAW_COLOR = (0, 255, 180)
DRAW_THICKNESS = 4
ERASE_RADIUS = 60

# ── Smoothing ──────────────────────────────────────────────
# Kalman-style EMA — 0.0 = সবচেয়ে smooth (lag বেশি)
#                    1.0 = raw (jitter বেশি)
SMOOTH_ALPHA = 0.40  # tip position smoothing
MIN_MOVE_PX = 4  # এর কম নড়লে draw করবে না (jitter block)
INTERPOLATE_STEPS = 3  # দুই point এর মাঝে extra points (gap fill)


# ════════════════════════════════════════════════════════════
#  ASYNC CAMERA
# ════════════════════════════════════════════════════════════
class AsyncCamera:
    def __init__(self, index, width, height):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.q = queue.Queue(maxsize=2)
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        try:
            return True, self.q.get(timeout=0.5)
        except:
            return False, None

    def release(self):
        self.running = False
        self.thread.join()
        self.cap.release()


# ════════════════════════════════════════════════════════════
#  SMOOTH POINTER  — EMA + jitter filter + gap interpolation
# ════════════════════════════════════════════════════════════
class SmoothPointer:
    def __init__(self, alpha=SMOOTH_ALPHA, min_move=MIN_MOVE_PX):
        self.alpha = alpha
        self.min_move = min_move
        self.sx = None  # smoothed x
        self.sy = None  # smoothed y

    def update(self, raw_x, raw_y):
        """Returns smoothed (x, y)"""
        if self.sx is None:
            self.sx, self.sy = float(raw_x), float(raw_y)
        else:
            self.sx = self.alpha * raw_x + (1 - self.alpha) * self.sx
            self.sy = self.alpha * raw_y + (1 - self.alpha) * self.sy
        return int(self.sx), int(self.sy)

    def moved_enough(self, new_x, new_y):
        """Jitter block — tiny শব্দ ignore করো"""
        if self.sx is None:
            return True
        dx = new_x - self.sx
        dy = new_y - self.sy
        return (dx * dx + dy * dy) ** 0.5 >= self.min_move

    def reset(self):
        self.sx = self.sy = None


def interpolate(p1, p2, steps=INTERPOLATE_STEPS):
    """দুই point এর মাঝে smooth intermediate points তৈরি করো"""
    pts = []
    for i in range(1, steps + 1):
        t = i / (steps + 1)
        px = int(p1[0] + t * (p2[0] - p1[0]))
        py = int(p1[1] + t * (p2[1] - p1[1]))
        pts.append((px, py))
    return pts


# ════════════════════════════════════════════════════════════
#  HAND GESTURE DETECTOR
# ════════════════════════════════════════════════════════════
class HandGestureDetector:
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    MODEL_FILE = "hand_landmarker.task"

    def __init__(self):
        if not os.path.exists(self.MODEL_FILE):
            print("📥 Downloading hand_landmarker.task ...")
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_FILE)
            print("✅ Downloaded")

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=self.MODEL_FILE
            ),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.75,
            min_hand_presence_confidence=0.70,
            min_tracking_confidence=0.65,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)

    def process(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_img)

        if not result.hand_landmarks:
            return None, None, None

        lm = result.hand_landmarks[0]

        def tip_up(tip_idx, pip_idx):
            return lm[tip_idx].y < lm[pip_idx].y

        index_up = tip_up(8, 6)
        middle_up = tip_up(12, 10)
        ring_up = tip_up(16, 14)
        pinky_up = tip_up(20, 18)
        fingers_up = sum([index_up, middle_up, ring_up, pinky_up])

        if fingers_up == 0:
            gesture = 'erase'
        elif index_up and not middle_up and not ring_up and not pinky_up:
            gesture = 'draw'
        else:
            gesture = 'idle'

        tip_px = (int(lm[8].x * w), int(lm[8].y * h))
        return gesture, tip_px, lm

    def draw_landmarks(self, frame, lm_list):
        if lm_list is None:
            return
        h, w = frame.shape[:2]
        CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        ]
        pts = [(int(l.x * w), int(l.y * h)) for l in lm_list]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (80, 200, 120), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
            cv2.circle(frame, (x, y), 4, (0, 180, 100), 1)


# ════════════════════════════════════════════════════════════
#  HUD
# ════════════════════════════════════════════════════════════
def draw_hud(frame, fps, gesture, flags):
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 42), (15, 15, 15), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)

    fps_color = (0, 255, 120) if fps >= 20 else \
        (0, 165, 255) if fps >= 12 else \
            (0, 0, 255)
    cv2.putText(frame, f"FPS  {fps:5.1f}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, fps_color, 2, cv2.LINE_AA)

    gesture_map = {
        'draw': ("[ DRAW  ]", (0, 255, 180)),
        'erase': ("[ ERASE ]", (0, 100, 255)),
        'idle': ("[  IDLE  ]", (160, 160, 160)),
        None: ("[ ---- ]", (80, 80, 80)),
    }
    g_text, g_color = gesture_map.get(gesture, ("", (255, 255, 255)))
    cv2.putText(frame, g_text, (w // 2 - 70, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, g_color, 2, cv2.LINE_AA)

    cv2.putText(frame, "M4  MPS", (w - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 130, 255), 2, cv2.LINE_AA)

    if flags['yolo_on']:
        cv2.putText(frame, "YOLO", (w - 220, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 100), 2, cv2.LINE_AA)

    hints = "[Q]Quit  [Y]YOLO  [C]Clear  [S]Screenshot  [+/-]Smooth"
    cv2.putText(frame, hints, (10, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 110, 110), 1, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════
def main():
    assert torch.backends.mps.is_available(), "MPS not available!"
    device = 'mps'
    print(f"✅ Device : {device}")

    model = YOLO(MODEL_PATH)
    model.to(device)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    model.predict(dummy, verbose=False)
    print("✅ YOLO   : MPS warm-up done")

    hand_det = HandGestureDetector()
    print("✅ MediaPipe Hands ready")

    cam = AsyncCamera(CAMERA_INDEX, *RESOLUTION)
    W, H = RESOLUTION
    print(f"✅ Camera : {W}×{H} async ready\n")

    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    pointer = SmoothPointer(alpha=SMOOTH_ALPHA, min_move=MIN_MOVE_PX)

    fps_buf = collections.deque(maxlen=30)
    prev_tip = None
    flags = dict(yolo_on=True)

    win = "Hand Draw + YOLO — M4"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, W, H)

    print("🎬 Ready!  index finger=draw  fist=erase  [C]clear  [+/-]smooth\n")

    while True:
        ok, frame = cam.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        t0 = time.perf_counter()

        # ── YOLO ────────────────────────────────────────────
        if flags['yolo_on']:
            results = model.track(
                frame, persist=True, conf=CONF_THRESH,
                iou=IOU_THRESH, classes=FILTER_CLASSES,
                device=device, half=False, verbose=False, imgsz=640,
            )
            display = results[0].plot(line_width=2)
        else:
            display = frame.copy()

        # ── Hand gesture ─────────────────────────────────────
        gesture, raw_tip, lm_list = hand_det.process(frame)
        hand_det.draw_landmarks(display, lm_list)

        # ── Smooth pointer ───────────────────────────────────
        if raw_tip is not None:
            smooth_tip = pointer.update(*raw_tip)
        else:
            smooth_tip = None
            pointer.reset()

        # ── Canvas update ─────────────────────────────────────
        if gesture == 'draw' and smooth_tip is not None:
            if prev_tip is not None and pointer.moved_enough(*smooth_tip):
                # Interpolate — gap fill করো
                mid_pts = interpolate(prev_tip, smooth_tip, INTERPOLATE_STEPS)
                all_pts = mid_pts + [smooth_tip]
                for pt in all_pts:
                    cv2.line(canvas, prev_tip, pt, DRAW_COLOR, DRAW_THICKNESS,
                             lineType=cv2.LINE_AA)
                    prev_tip = pt
            elif prev_tip is None:
                prev_tip = smooth_tip

        elif gesture == 'erase' and smooth_tip is not None:
            cv2.circle(canvas, smooth_tip, ERASE_RADIUS, (0, 0, 0), -1)
            prev_tip = None

        else:
            prev_tip = None

        # Cursor indicator
        if smooth_tip and gesture == 'draw':
            cv2.circle(display, smooth_tip, 8, DRAW_COLOR, -1)
            cv2.circle(display, smooth_tip, 10, (255, 255, 255), 1)
        elif smooth_tip and gesture == 'erase':
            cv2.circle(display, smooth_tip, ERASE_RADIUS, (0, 80, 255), 2)
            cv2.circle(display, smooth_tip, 6, (0, 80, 255), -1)

        # ── Blend canvas ──────────────────────────────────────
        mask = canvas.astype(bool).any(axis=2)
        blended = cv2.addWeighted(display, 0.25, canvas, 0.75, 0)
        display[mask] = blended[mask]

        # ── FPS ──────────────────────────────────────────────
        fps_buf.append(time.perf_counter() - t0)
        fps = 1.0 / (sum(fps_buf) / len(fps_buf) + 1e-9)

        draw_hud(display, fps, gesture, flags)
        cv2.imshow(win, display)

        # ── Keys ─────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas[:] = 0
            print("🗑️  Canvas cleared")
        elif key == ord('y'):
            flags['yolo_on'] = not flags['yolo_on']
            print(f"YOLO {'ON' if flags['yolo_on'] else 'OFF'}")
        elif key == ord('s'):
            fname = f"drawing_{int(time.time())}.jpg"
            cv2.imwrite(fname, display)
            print(f"📸 Saved: {fname}")
        elif key == ord('+') or key == ord('='):
            pointer.alpha = min(1.0, pointer.alpha + 0.05)
            print(f"Smooth alpha: {pointer.alpha:.2f}  (more responsive)")
        elif key == ord('-'):
            pointer.alpha = max(0.05, pointer.alpha - 0.05)
            print(f"Smooth alpha: {pointer.alpha:.2f}  (more smooth)")

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
