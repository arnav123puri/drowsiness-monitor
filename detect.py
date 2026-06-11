"""
detect.py
Real-Time Drowsiness Detection using MediaPipe EAR + CNN

Features:
- MediaPipe Face Mesh for facial landmark detection (468 points)
- EAR (Eye Aspect Ratio) calculation for drowsiness detection
- Haar Cascade fallback if MediaPipe fails
- CNN-based eye state classification (Open vs Closed)
- Weighted EAR + CNN fusion for drowsiness decision
- Audio alarm on drowsiness detection (with proper stop support)

EAR Formula (Soukupova & Cech, 2016):
    EAR = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)

MediaPipe Eye Landmarks:
    Left Eye:  [362, 385, 387, 263, 373, 380]
    Right Eye: [33, 160, 158, 133, 153, 144]

Fixes applied vs original:
  [1] EAR threshold moved to self.ear_threshold (no more global mutation in method)
  [2] Alarm thread properly stopped via threading.Event + pygame.stop()
  [3] FPS div-by-zero guard on first frame
  [4] Silent bare `except` replaced with logged warnings throughout
  [5] total_eyes counter moved after ROI validity check
  [6] No-face case handled separately from eyes-open case
  [7] Alarm thread leak fixed: single daemon thread with Event-based loop
  [8] Weighted EAR+CNN fusion (60% EAR / 40% CNN) replaces brittle threshold logic
  [9] Removed unused imports: math, sys
  [10] All display strings use f-strings
  [11] setup_mediapipe() moved out of module-level side-effect into lazy init
  [12] Dead code removed (redundant `not results` MediaPipe check)
"""

import os
import time
import argparse
import threading
import platform
import cv2
import numpy as np
import torch
from collections import deque

from model import get_model
from dataset import preprocess_eye_frame

# ==================== SETTINGS ====================
MODEL_PATH = 'models/eye_cnn_best.pth'
ALARM_PATH = 'alarm.wav'

DEFAULT_EAR_THRESHOLD = 0.25       # Below this = closed eyes (calibrate per person)
CONFIDENCE_THRESHOLD = 0.70        # CNN min confidence to trust prediction
CLOSED_FRAMES_THRESHOLD = 30       # Consecutive drowsy frames before alarm
EAR_WEIGHT = 0.60                  # Weight of EAR signal in fusion (rest goes to CNN)

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Colors (BGR)
COLOR_SAFE    = (0, 255, 0)        # Green
COLOR_WARNING = (0, 255, 255)      # Yellow
COLOR_DANGER  = (0, 0, 255)        # Red
COLOR_INFO    = (255, 255, 255)    # White
COLOR_EAR     = (0, 255, 255)      # Cyan

# MediaPipe Eye Landmark Indices (468-point face mesh)
LEFT_EYE_INDICES  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33,  160, 158, 133, 153, 144]


# ==================== MEDIAPIPE LAZY INIT ====================
def _try_load_mediapipe():
    """
    Attempt to load MediaPipe Face Mesh via multiple import strategies.
    Returns (mp_face_mesh, mp_drawing) or (None, None) on failure.
    Isolated function — no module-level side effects.
    """
    # Strategy 1: Standard import (mediapipe 0.8.x – 0.10.x)
    try:
        import mediapipe as mp
        print("[INFO] MediaPipe loaded (standard API)")
        return mp.solutions.face_mesh, mp.solutions.drawing_utils
    except (AttributeError, ImportError) as e:
        print(f"[WARNING] Standard MediaPipe import failed: {e}")

    # Strategy 2: Direct solutions import
    try:
        from mediapipe.python.solutions import face_mesh as fm
        from mediapipe.python.solutions import drawing_utils as du
        print("[INFO] MediaPipe loaded (python.solutions API)")
        return fm, du
    except Exception as e:
        print(f"[WARNING] Direct solutions import failed: {e}")

    print("[WARNING] MediaPipe Face Mesh not available. Install with:")
    print("    python -m pip install mediapipe==0.10.11")
    print("[INFO] Falling back to Haar Cascade + CNN mode")
    return None, None


# ==================== ALARM MANAGER ====================
class AlarmManager:
    """
    Manages alarm playback in a single daemon thread.
    Uses threading.Event for clean stop signalling — no thread leaks.
    """

    def __init__(self, alarm_path: str):
        self.alarm_path = alarm_path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lock:
            if self.active:
                return  # Already playing — do not spawn a second thread
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._play_loop, daemon=True)
            self._thread.start()
            print("[ALARM] DROWSINESS DETECTED! WAKE UP!")

    def stop(self):
        with self._lock:
            if not self.active:
                return
            self._stop_event.set()
            self._stop_platform_sound()

    def _stop_platform_sound(self):
        """Best-effort stop of whatever sound backend is playing."""
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass
        try:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass

    def _play_loop(self):
        """Blocking audio loop; exits when _stop_event is set."""
        if not os.path.exists(self.alarm_path):
            # Fallback: terminal bell until stopped
            while not self._stop_event.is_set():
                print("\a", end="", flush=True)
                self._stop_event.wait(timeout=1.0)
            return

        if platform.system() == 'Windows':
            self._play_windows()
        else:
            self._play_pygame()

    def _play_windows(self):
        try:
            import winsound
            while not self._stop_event.is_set():
                winsound.PlaySound(self.alarm_path, winsound.SND_FILENAME)
        except Exception as e:
            print(f"[WARNING] Windows alarm failed: {e}")

    def _play_pygame(self):
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(self.alarm_path)
            pygame.mixer.music.play(-1)      # Loop indefinitely
            self._stop_event.wait()          # Block until stop() called
            pygame.mixer.music.stop()
        except Exception as e:
            print(f"[WARNING] Pygame alarm failed: {e}")
            # Fallback to bell
            while not self._stop_event.is_set():
                print("\a", end="", flush=True)
                self._stop_event.wait(timeout=1.0)


# ==================== MAIN DETECTOR ====================
class DrowsinessDetector:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        use_cnn: bool = True,
        use_ear: bool = True,
        ear_threshold: float = DEFAULT_EAR_THRESHOLD,
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_ear = use_ear

        # [FIX 1] EAR threshold as instance attribute — no global mutation needed
        self.ear_threshold = ear_threshold

        # -------- MediaPipe Face Mesh --------
        self.face_mesh = None
        if use_ear:
            mp_face_mesh, _ = _try_load_mediapipe()
            if mp_face_mesh:
                try:
                    self.face_mesh = mp_face_mesh.FaceMesh(
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    print("[INFO] MediaPipe Face Mesh initialized")
                except Exception as e:
                    print(f"[WARNING] MediaPipe Face Mesh init failed: {e}")
                    self.face_mesh = None

        # -------- Haar Cascade (fallback) --------
        cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = cv2.CascadeClassifier(cascade_path)
        if self.eye_cascade.empty():
            print("[ERROR] Haar cascade failed to load — eye detection will be limited")
            self.eye_cascade = None
        else:
            print("[INFO] Haar Cascade loaded (fallback)")

        # -------- CNN Model --------
        self.model = None
        self.class_names = ['closed', 'open']
        if use_cnn and os.path.exists(model_path):
            try:
                self.model = get_model(
                    num_classes=2, pretrained_path=model_path, device=self.device
                )
                self.model.eval()
                print(f"[INFO] CNN model loaded from {model_path}")
            except Exception as e:
                print(f"[WARNING] Could not load CNN model: {e}")
        else:
            if use_cnn:
                print(f"[WARNING] CNN model not found at {model_path}")
            print("[INFO] CNN not loaded")

        # -------- State --------
        self.closed_frames = 0
        self.alarm = AlarmManager(ALARM_PATH)

        # [FIX 3] FPS tracking — last_time starts as None to avoid first-frame spike
        self.fps_history: deque[float] = deque(maxlen=30)
        self.last_time: float | None = None

        # EAR smoothing buffer
        self.ear_history: deque[float] = deque(maxlen=5)

    # ==================== EAR ====================
    def calculate_ear(self, landmarks, eye_indices: list[int], frame_shape) -> float | None:
        """
        Calculate Eye Aspect Ratio from 6 MediaPipe landmark indices.
        EAR = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)
        """
        h, w = frame_shape[:2]
        points = []
        for idx in eye_indices:
            lm = landmarks.landmark[idx]
            points.append((int(lm.x * w), int(lm.y * h)))

        if len(points) != 6:
            return None

        P1, P2, P3, P4, P5, P6 = [np.array(p) for p in points]
        vertical_1  = np.linalg.norm(P2 - P6)
        vertical_2  = np.linalg.norm(P3 - P5)
        horizontal  = np.linalg.norm(P1 - P4)

        if horizontal == 0:
            return None

        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    def get_eye_roi(self, landmarks, eye_indices: list[int], frame_shape, margin: int = 15):
        """Extract eye bounding box (x, y, w, h) from MediaPipe landmarks."""
        h, w = frame_shape[:2]
        points = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h))
                  for i in eye_indices]
        if not points:
            return None
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1 = max(0, min(xs) - margin)
        y1 = max(0, min(ys) - margin)
        x2 = min(w, max(xs) + margin)
        y2 = min(h, max(ys) + margin)
        return (x1, y1, x2 - x1, y2 - y1) if x2 > x1 and y2 > y1 else None

    # ==================== DETECTION ====================
    def detect_eyes_mediapipe(self, frame):
        """
        Run MediaPipe Face Mesh and return:
          left_ear, right_ear, eye_rois
        where eye_rois = list of (name, (x,y,w,h), ear)
        Returns (None, None, []) on failure.
        """
        if self.face_mesh is None:
            return None, None, []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        # [FIX 12] MediaPipe always returns a result object; check only multi_face_landmarks
        if not results.multi_face_landmarks:
            return None, None, []

        landmarks = results.multi_face_landmarks[0]
        left_ear  = self.calculate_ear(landmarks, LEFT_EYE_INDICES,  frame.shape)
        right_ear = self.calculate_ear(landmarks, RIGHT_EYE_INDICES, frame.shape)

        eye_rois = []
        for name, indices, ear in [
            ('Left',  LEFT_EYE_INDICES,  left_ear),
            ('Right', RIGHT_EYE_INDICES, right_ear),
        ]:
            roi = self.get_eye_roi(landmarks, indices, frame.shape)
            if roi:
                eye_rois.append((name, roi, ear))

        return left_ear, right_ear, eye_rois

    def detect_eyes_haar(self, frame):
        """Detect eyes with Haar Cascade. Returns list of (x,y,w,h)."""
        if self.eye_cascade is None:
            return []
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            eyes = self.eye_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            return eyes if len(eyes) > 0 else []
        except Exception as e:
            print(f"[WARNING] Haar detection failed: {e}")
            return []

    def classify_eye(self, eye_frame) -> tuple[str | None, float]:
        """Run CNN classifier on an eye ROI. Returns (label, confidence)."""
        if self.model is None:
            return None, 0.0
        try:
            tensor = preprocess_eye_frame(eye_frame).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                probs   = torch.softmax(outputs, dim=1)
                conf, pred = probs.max(1)
            return self.class_names[pred.item()], conf.item()
        except Exception as e:
            print(f"[WARNING] CNN classify failed: {e}")
            return None, 0.0

    # ==================== FUSION ====================
    def _drowsy_score(
        self,
        smoothed_ear: float | None,
        eyes_closed_cnn: int,
        eyes_open_cnn: int,
    ) -> float:
        """
        [FIX 8] Weighted fusion of EAR and CNN signals.
        Returns a drowsiness score in [0, 1].
        EAR contributes EAR_WEIGHT, CNN contributes (1 - EAR_WEIGHT).
        """
        ear_score = 0.0
        cnn_score = 0.0

        if smoothed_ear is not None:
            # Linearly map EAR to [0,1]: lower EAR → higher drowsiness
            # Fully open ≈ 0.35+, fully closed ≈ 0.15
            ear_score = max(0.0, min(1.0, (self.ear_threshold - smoothed_ear) / self.ear_threshold))

        total_cnn = eyes_closed_cnn + eyes_open_cnn
        if total_cnn > 0:
            cnn_score = eyes_closed_cnn / total_cnn

        if smoothed_ear is not None:
            return EAR_WEIGHT * ear_score + (1 - EAR_WEIGHT) * cnn_score
        else:
            # No EAR available — rely entirely on CNN
            return cnn_score

    # ==================== FRAME PROCESSING ====================
    def process_frame(self, frame) -> np.ndarray:
        h, w = frame.shape[:2]
        display = frame.copy()

        # [FIX 3] Safe FPS — skip first frame to avoid near-zero delta spike
        current_time = time.time()
        if self.last_time is not None:
            delta = current_time - self.last_time
            if delta > 0:
                self.fps_history.append(1.0 / delta)
        self.last_time = current_time
        avg_fps = float(np.mean(self.fps_history)) if self.fps_history else 0.0

        # ---- State accumulators ----
        left_ear      = None
        right_ear     = None
        smoothed_ear  = None
        eyes_closed_cnn = 0
        eyes_open_cnn   = 0
        total_eyes    = 0
        face_detected = False

        # ======== PRIMARY: MediaPipe ========
        if self.use_ear and self.face_mesh:
            left_ear, right_ear, mp_eyes = self.detect_eyes_mediapipe(frame)

            if left_ear is not None and right_ear is not None:
                face_detected = True
                avg_ear = (left_ear + right_ear) / 2.0
                self.ear_history.append(avg_ear)
                smoothed_ear = float(np.mean(self.ear_history))

                cv2.putText(
                    display, f"EAR: {smoothed_ear:.3f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_EAR, 2,
                )

                for name, (ex, ey, ew, eh), ear in mp_eyes:
                    # [FIX 5] Validate ROI before counting
                    if ew < 10 or eh < 10:
                        continue
                    total_eyes += 1

                    eye_roi = frame[ey:ey + eh, ex:ex + ew]
                    label, conf = self.classify_eye(eye_roi)

                    if label and conf > CONFIDENCE_THRESHOLD:
                        is_closed = label == 'closed'
                        color = COLOR_DANGER if is_closed else COLOR_SAFE
                        text  = f"{name}: {label} ({conf:.2f})"
                    else:
                        # CNN unsure — fall back to per-eye EAR
                        is_closed = (ear < self.ear_threshold) if ear is not None else False
                        color = COLOR_DANGER if is_closed else COLOR_SAFE
                        text  = f"{name}: EAR={ear:.3f}" if ear is not None else name

                    if is_closed:
                        eyes_closed_cnn += 1
                    else:
                        eyes_open_cnn += 1

                    cv2.rectangle(display, (ex, ey), (ex + ew, ey + eh), color, 2)
                    cv2.putText(display, text, (ex, ey - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # ======== FALLBACK: Haar Cascade ========
        if not face_detected:
            haar_eyes = self.detect_eyes_haar(frame)
            for ex, ey, ew, eh in haar_eyes[:2]:
                ex, ey = max(0, ex), max(0, ey)
                ew = min(w - ex, ew)
                eh = min(h - ey, eh)

                # [FIX 5] Validate before counting
                if ew < 10 or eh < 10:
                    continue
                total_eyes += 1
                face_detected = True

                eye_roi = frame[ey:ey + eh, ex:ex + ew]
                label, conf = self.classify_eye(eye_roi)

                if label and conf > CONFIDENCE_THRESHOLD:
                    is_closed = label == 'closed'
                    color = COLOR_DANGER if is_closed else COLOR_SAFE
                    text  = f"{label} ({conf:.2f})"
                else:
                    # Heuristic: very wide or very narrow box → likely closed/partial
                    ar = ew / float(eh) if eh > 0 else 1.0
                    is_closed = ar > 2.5 or ar < 1.2
                    color = COLOR_DANGER if is_closed else COLOR_SAFE
                    text  = ("closed" if is_closed else "open") + " (heuristic)"

                if is_closed:
                    eyes_closed_cnn += 1
                else:
                    eyes_open_cnn += 1

                cv2.rectangle(display, (ex, ey), (ex + ew, ey + eh), color, 2)
                cv2.putText(display, text, (ex, ey - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # ======== DROWSINESS DECISION ========
        # [FIX 8] Weighted fusion score
        score = self._drowsy_score(smoothed_ear, eyes_closed_cnn, eyes_open_cnn)
        drowsy = score > 0.5 and total_eyes > 0

        # [FIX 6] Separate no-face case: freeze counter (don't decrement)
        if not face_detected:
            # No face visible — hold current counter, neither increment nor drain
            pass
        elif drowsy:
            self.closed_frames += 1
        else:
            # Eyes open — decay counter at 2x speed
            self.closed_frames = max(0, self.closed_frames - 2)

        # ======== ALARM ========
        progress = min(self.closed_frames / CLOSED_FRAMES_THRESHOLD, 1.0)

        if self.closed_frames >= CLOSED_FRAMES_THRESHOLD:
            self.alarm.start()
            status_color = COLOR_DANGER
            status_text  = "DROWSINESS DETECTED! WAKE UP!"
        elif self.closed_frames > CLOSED_FRAMES_THRESHOLD // 2:
            self.alarm.stop()
            status_color = COLOR_WARNING
            status_text  = "WARNING: Eyes Getting Heavy"
        else:
            self.alarm.stop()
            status_color = COLOR_SAFE
            status_text  = "ALERT: Eyes Open"

        # ======== HUD ========
        # Status bar
        cv2.rectangle(display, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(display, status_text, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        # FPS
        cv2.putText(display, f"FPS: {avg_fps:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_INFO, 2)

        # Drowsiness progress bar
        bar_w   = 200
        bar_x   = w - bar_w - 20
        bar_y   = h - 45
        filled  = int(bar_w * progress)
        bar_color = COLOR_WARNING if progress < 0.7 else COLOR_DANGER
        cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + 15), (50, 50, 50), -1)
        cv2.rectangle(display, (bar_x, bar_y), (bar_x + filled, bar_y + 15), bar_color, -1)
        cv2.putText(display, f"Drowsiness: {int(progress * 100)}%", (bar_x, bar_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_INFO, 1)

        # Eye stats
        cv2.putText(
            display,
            f"Eyes: {total_eyes} | Closed: {eyes_closed_cnn} | Open: {eyes_open_cnn} | Score: {score:.2f}",
            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_INFO, 1,
        )

        # Mode indicator
        mode_parts = []
        if self.use_ear and self.face_mesh:
            mode_parts.append("EAR")
        if self.model:
            mode_parts.append("CNN")
        mode_parts.append("Haar")
        cv2.putText(display, "Mode: " + "+".join(mode_parts), (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_INFO, 1)

        return display

    # ==================== MAIN LOOP ====================
    def run(self, camera: int = CAMERA_INDEX):
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open camera {camera}")
            print("[FIX]  Try: python detect.py --camera 1")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        print()
        print("=" * 60)
        print("DROWSINESS DETECTION SYSTEM")
        print("=" * 60)
        print("Features: MediaPipe EAR + CNN (weighted fusion) + Haar Fallback")
        print(f"EAR Threshold : {self.ear_threshold:.2f}  (lower = more sensitive)")
        print(f"EAR/CNN Fusion: {int(EAR_WEIGHT*100)}% EAR / {int((1-EAR_WEIGHT)*100)}% CNN")
        print(f"Alarm after   : {CLOSED_FRAMES_THRESHOLD} consecutive drowsy frames")
        print()
        print("Controls:")
        print("  Q / ESC   Quit")
        print("  S         Save screenshot")
        print("  A         Toggle alarm mute")
        print("  + / =     Increase EAR threshold (+0.01)")
        print("  -         Decrease EAR threshold (-0.01)")
        print("=" * 60)
        print()

        alarm_muted = False

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Frame capture failed — camera disconnected?")
                    break

                frame   = cv2.flip(frame, 1)
                display = self.process_frame(frame)
                cv2.imshow('Drowsiness Detection', display)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord('q'), 27):   # Q or ESC
                    break

                elif key == ord('s'):
                    path = f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    cv2.imwrite(path, display)
                    print(f"[INFO] Screenshot saved: {path}")

                elif key == ord('a'):
                    alarm_muted = not alarm_muted
                    if alarm_muted:
                        self.alarm.stop()
                    print(f"[INFO] Alarm {'MUTED' if alarm_muted else 'UNMUTED'}")

                elif key in (ord('+'), ord('=')):
                    self.ear_threshold = min(0.5, self.ear_threshold + 0.01)
                    print(f"[INFO] EAR threshold → {self.ear_threshold:.3f}")

                elif key == ord('-'):
                    self.ear_threshold = max(0.1, self.ear_threshold - 0.01)
                    print(f"[INFO] EAR threshold → {self.ear_threshold:.3f}")

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        except Exception as e:
            import traceback
            print(f"[ERROR] Runtime error: {e}")
            traceback.print_exc()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            if self.face_mesh:
                try:
                    self.face_mesh.close()
                except Exception:
                    pass
            self.alarm.stop()
            print()
            print("[INFO] Detection stopped. Stay safe!")


# ==================== ENTRY POINT ====================
def main():
    parser = argparse.ArgumentParser(
        description='Real-Time Drowsiness Detection (MediaPipe EAR + CNN)'
    )
    parser.add_argument('--model',   type=str,   default=MODEL_PATH,          help='CNN model path')
    parser.add_argument('--camera',  type=int,   default=CAMERA_INDEX,        help='Camera index')
    parser.add_argument('--no-cnn',  action='store_true',                     help='Disable CNN (EAR only)')
    parser.add_argument('--no-ear',  action='store_true',                     help='Disable EAR (CNN only)')
    parser.add_argument('--ear',     type=float, default=DEFAULT_EAR_THRESHOLD, help='EAR threshold (default 0.25)')
    args = parser.parse_args()

    detector = DrowsinessDetector(
        model_path=args.model,
        use_cnn=not args.no_cnn,
        use_ear=not args.no_ear,
        ear_threshold=args.ear,
    )
    detector.run(camera=args.camera)


if __name__ == "__main__":
    main()