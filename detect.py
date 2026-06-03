"""
detect.py
Real-Time Drowsiness Detection System
Primary: Haar Cascade Face + Eye Detection + CNN Classification
Optional: MediaPipe Face Mesh (if available)
"""
import os
import sys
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

# ==================== CONFIGURATION ====================
DEFAULT_CONFIG = {
    'model_path': 'models/eye_cnn_best.pth',
    'alarm_path': 'alarm.wav',
    'confidence_threshold': 0.7,
    'closed_frames_threshold': 30,
    'camera_index': 0,
    'resolution': (640, 480),
    'fps': 30,
    'use_mediapipe': True,
    'use_cnn': True,
}

# Try to import MediaPipe (optional)
MP_AVAILABLE = False
mp_face_mesh = None
mp_drawing = None
mp_drawing_styles = None

if DEFAULT_CONFIG['use_mediapipe']:
    try:
        import mediapipe as mp
        try:
            mp_face_mesh = mp.solutions.face_mesh
            mp_drawing = mp.solutions.drawing_utils
            mp_drawing_styles = mp.solutions.drawing_styles
            MP_AVAILABLE = True
            print("[INFO] MediaPipe loaded (legacy API)")
        except AttributeError:
            try:
                from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
                from mediapipe.tasks.python.core import BaseOptions
                MP_AVAILABLE = True
                print("[INFO] MediaPipe loaded (task API)")
            except ImportError:
                print("[WARNING] MediaPipe task API not available")
    except ImportError:
        print("[WARNING] MediaPipe not installed")

if not MP_AVAILABLE:
    print("[INFO] Running in Haar Cascade mode (no MediaPipe)")


class DrowsinessDetector:
    def __init__(self, config=None):
        self.config = config or DEFAULT_CONFIG
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize Face Cascade (detect face first)
        face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = None
        if os.path.exists(face_cascade_path):
            self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
            if self.face_cascade.empty():
                print("[ERROR] Face cascade failed to load!")
                self.face_cascade = None
            else:
                print("[INFO] Face Cascade loaded: " + face_cascade_path)
        else:
            print("[ERROR] Face cascade not found at: " + face_cascade_path)

        # Initialize Eye Cascade (search within face ROI only)
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = None
        if os.path.exists(eye_cascade_path):
            self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
            if self.eye_cascade.empty():
                print("[ERROR] Eye cascade failed to load!")
                self.eye_cascade = None
            else:
                print("[INFO] Eye Cascade loaded: " + eye_cascade_path)
        else:
            print("[ERROR] Eye cascade not found at: " + eye_cascade_path)

        # Initialize MediaPipe (optional enhancement)
        self.face_mesh = None
        if MP_AVAILABLE and mp_face_mesh:
            try:
                self.face_mesh = mp_face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                print("[INFO] MediaPipe Face Mesh initialized")
            except Exception as e:
                print("[WARNING] Could not init MediaPipe Face Mesh: " + str(e))

        # Load CNN model
        self.model = None
        self.class_names = ['closed', 'open']
        if self.config['use_cnn'] and os.path.exists(self.config['model_path']):
            try:
                self.model = get_model(num_classes=2, pretrained_path=self.config['model_path'], device=self.device)
                self.model.eval()
                print("[INFO] CNN model loaded from " + self.config['model_path'])
            except Exception as e:
                print("[WARNING] Could not load CNN model: " + str(e))
        else:
            print("[INFO] CNN not loaded. Using heuristic mode only.")

        # State tracking
        self.closed_frames = 0
        self.alarm_active = False
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()

        # Colors (BGR)
        self.COLOR_SAFE    = (0, 255, 0)
        self.COLOR_WARNING = (0, 255, 255)
        self.COLOR_DANGER  = (0, 0, 255)
        self.COLOR_INFO    = (255, 255, 255)
        self.COLOR_FACE    = (255, 200, 0)

    # ------------------------------------------------------------------
    # HAAR DETECTION  (face first -> top-half ROI -> eyes)
    # ------------------------------------------------------------------
    def detect_face_haar(self, gray):
        """Return the largest detected face as (fx, fy, fw, fh), or None."""
        if self.face_cascade is None:
            return None
        try:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )
            if len(faces) == 0:
                return None
            # Pick largest face
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            return faces[0]
        except Exception as e:
            print("[ERROR] Face detection failed: " + str(e))
            return None

    def detect_eyes_haar(self, frame):
        """
        Detect face first, then detect eyes only within the
        top half of the face ROI to avoid nose/mouth false positives.
        Returns (list of eye rects in full-frame coords, face_rect or None).
        """
        if self.eye_cascade is None or self.face_cascade is None:
            return [], None

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Step 1: find face
            face = self.detect_face_haar(gray)
            if face is None:
                return [], None

            fx, fy, fw, fh = face

            # Step 2: crop to TOP HALF of face (eyes live here)
            face_roi_gray = gray[fy: fy + fh // 2, fx: fx + fw]

            # Step 3: find eyes inside that ROI
            eyes_raw = self.eye_cascade.detectMultiScale(
                face_roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(25, 25)
            )

            # Step 4: convert back to full-frame coords
            adjusted_eyes = []
            for (ex, ey, ew, eh) in eyes_raw:
                adjusted_eyes.append((fx + ex, fy + ey, ew, eh))

            return adjusted_eyes, face

        except Exception as e:
            print("[ERROR] Haar detection failed: " + str(e))
            return [], None

    # ------------------------------------------------------------------
    # MEDIAPIPE DETECTION
    # ------------------------------------------------------------------
    def detect_eyes_mediapipe(self, frame):
        """Detect eyes using MediaPipe (if available). Returns eye ROIs."""
        if self.face_mesh is None:
            return []
        try:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            eye_rois = []
            if results and results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                LEFT_EYE_INDICES  = [362, 385, 387, 263, 373, 380]
                RIGHT_EYE_INDICES = [33,  160, 158, 133, 153, 144]

                for eye_indices in [LEFT_EYE_INDICES, RIGHT_EYE_INDICES]:
                    points = []
                    for idx in eye_indices:
                        lm = landmarks.landmark[idx]
                        points.append((int(lm.x * w), int(lm.y * h)))

                    if points:
                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]
                        margin = 15
                        x1 = max(0, min(xs) - margin)
                        y1 = max(0, min(ys) - margin)
                        x2 = min(w, max(xs) + margin)
                        y2 = min(h, max(ys) + margin)
                        if x2 > x1 and y2 > y1:
                            eye_rois.append((x1, y1, x2 - x1, y2 - y1))
            return eye_rois
        except Exception as e:
            print("[ERROR] MediaPipe detection failed: " + str(e))
            return []

    # ------------------------------------------------------------------
    # CNN CLASSIFICATION
    # ------------------------------------------------------------------
    def classify_eye(self, eye_frame):
        """Classify eye state using CNN."""
        if self.model is None:
            return None, 0.0
        try:
            tensor = preprocess_eye_frame(eye_frame).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = probabilities.max(1)
            label = self.class_names[predicted.item()]
            conf  = confidence.item()
            return label, conf
        except Exception as e:
            return None, 0.0

    # ------------------------------------------------------------------
    # ALARM
    # ------------------------------------------------------------------
    def play_alarm(self):
        """Play alarm sound."""
        try:
            if os.path.exists(self.config['alarm_path']):
                if platform.system() == 'Windows':
                    try:
                        import winsound
                        winsound.PlaySound(
                            self.config['alarm_path'],
                            winsound.SND_FILENAME | winsound.SND_LOOP | winsound.SND_ASYNC
                        )
                    except Exception as e:
                        print("[ALARM ERROR] winsound failed: " + str(e))
                        print("\a", end="", flush=True)
                else:
                    try:
                        import pygame
                        pygame.mixer.init()
                        pygame.mixer.music.load(self.config['alarm_path'])
                        pygame.mixer.music.play(-1)
                    except Exception as e:
                        print("[ALARM ERROR] pygame failed: " + str(e))
                        print("\a", end="", flush=True)
            else:
                print("[ALARM ERROR] alarm.wav not found at: " + self.config['alarm_path'])
                print("\a", end="", flush=True)
        except Exception as e:
            print("[ALARM ERROR] " + str(e))
            print("\a", end="", flush=True)

    def start_alarm(self):
        if not self.alarm_active:
            self.alarm_active = True
            thread = threading.Thread(target=self.play_alarm, daemon=True)
            thread.start()
            print("[ALARM] DROWSINESS DETECTED! WAKE UP!")

    def stop_alarm(self):
        if self.alarm_active:
            self.alarm_active = False
            if platform.system() == 'Windows':
                try:
                    import winsound
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except:
                    pass
            else:
                try:
                    import pygame
                    pygame.mixer.music.stop()
                except:
                    pass

    # ------------------------------------------------------------------
    # FRAME PROCESSING
    # ------------------------------------------------------------------
    def process_frame(self, frame):
        """Process a single frame for drowsiness detection."""
        h, w = frame.shape[:2]
        display_frame = frame.copy()

        # FPS
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time) if self.last_time else 0
        self.fps_history.append(fps)
        self.last_time = current_time
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0

        # ── Detect eyes ──────────────────────────────────────────────
        eyes      = []
        face_rect = None

        if MP_AVAILABLE and self.face_mesh:
            # MediaPipe path (handles face+eye internally)
            mp_eyes = self.detect_eyes_mediapipe(frame)
            if len(mp_eyes) >= 2:
                eyes = mp_eyes
            # Fall through to Haar if MediaPipe found < 2 eyes
            if len(eyes) < 2:
                eyes, face_rect = self.detect_eyes_haar(frame)
        else:
            # Haar path: face -> top-half -> eyes
            eyes, face_rect = self.detect_eyes_haar(frame)

        # ── Draw face bounding box ───────────────────────────────────
        if face_rect is not None:
            fx, fy, fw, fh = face_rect
            cv2.rectangle(display_frame, (fx, fy), (fx + fw, fy + fh),
                          self.COLOR_FACE, 2)
            cv2.putText(display_frame, "Face", (fx, fy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_FACE, 2)

        # ── Classify each eye ────────────────────────────────────────
        eyes_closed = 0
        eyes_open   = 0
        total_eyes  = 0

        for (ex, ey, ew, eh) in eyes[:2]:
            total_eyes += 1
            ex = max(0, ex);  ey = max(0, ey)
            ew = min(w - ex, ew);  eh = min(h - ey, eh)

            if ew < 10 or eh < 10:
                continue

            eye_roi = frame[ey:ey + eh, ex:ex + ew]
            label, conf = self.classify_eye(eye_roi)

            if label is not None and conf > self.config['confidence_threshold']:
                if label == 'closed':
                    eyes_closed += 1
                    color = self.COLOR_DANGER
                else:
                    eyes_open += 1
                    color = self.COLOR_SAFE

                cv2.rectangle(display_frame, (ex, ey), (ex + ew, ey + eh), color, 2)
                cv2.putText(display_frame, label + " " + str(round(conf, 2)),
                            (ex, ey - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            else:
                # Heuristic fallback (aspect ratio)
                aspect_ratio = ew / float(eh) if eh > 0 else 1
                is_closed = aspect_ratio > 2.5 or aspect_ratio < 1.2
                color = self.COLOR_DANGER if is_closed else self.COLOR_SAFE
                label = "closed" if is_closed else "open"

                if is_closed:
                    eyes_closed += 1
                else:
                    eyes_open += 1

                cv2.rectangle(display_frame, (ex, ey), (ex + ew, ey + eh), color, 2)
                cv2.putText(display_frame, label + " (heuristic)",
                            (ex, ey - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # ── Drowsiness logic ─────────────────────────────────────────
        drowsy = False
        if total_eyes > 0:
            if eyes_closed >= 2:
                drowsy = True
            elif total_eyes == 1 and eyes_closed == 1:
                drowsy = True

        if drowsy and total_eyes > 0:
            self.closed_frames += 1
        else:
            self.closed_frames = max(0, self.closed_frames - 2)

        # ── Alarm threshold ──────────────────────────────────────────
        if self.closed_frames >= self.config['closed_frames_threshold']:
            self.start_alarm()
            status_color = self.COLOR_DANGER
            status_text  = "DROWSINESS DETECTED! WAKE UP!"
        elif self.closed_frames > self.config['closed_frames_threshold'] // 2:
            status_color = self.COLOR_WARNING
            status_text  = "WARNING: Eyes Getting Heavy"
        else:
            self.stop_alarm()
            status_color = self.COLOR_SAFE
            status_text  = "ALERT: Eyes Open"

        # ── No face detected message ─────────────────────────────────
        if face_rect is None and not (MP_AVAILABLE and self.face_mesh):
            cv2.putText(display_frame, "No face detected", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_WARNING, 2)

        # ── HUD ───────────────────────────────────────────────────────
        cv2.rectangle(display_frame, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(display_frame, status_text, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        cv2.putText(display_frame, "FPS: " + str(round(avg_fps, 1)), (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_INFO, 2)

        # Progress bar
        bar_width    = 200
        bar_x        = w - bar_width - 20
        bar_y        = h - 45
        progress     = min(self.closed_frames / self.config['closed_frames_threshold'], 1.0)
        filled_width = int(bar_width * progress)

        cv2.rectangle(display_frame, (bar_x, bar_y),
                      (bar_x + bar_width, bar_y + 15), (50, 50, 50), -1)
        bar_color = self.COLOR_WARNING if progress < 0.7 else self.COLOR_DANGER
        cv2.rectangle(display_frame, (bar_x, bar_y),
                      (bar_x + filled_width, bar_y + 15), bar_color, -1)
        cv2.putText(display_frame, "Drowsiness: " + str(int(progress * 100)) + "%",
                    (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_INFO, 1)

        cv2.putText(display_frame,
                    "Eyes: " + str(total_eyes) +
                    " | Closed: " + str(eyes_closed) +
                    " | Open: "   + str(eyes_open),
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_INFO, 1)

        mode = "CNN+Haar" if self.model else "Haar Only"
        if MP_AVAILABLE and self.face_mesh:
            mode += "+MediaPipe"
        cv2.putText(display_frame, "Mode: " + mode, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_INFO, 1)

        return display_frame

    # ------------------------------------------------------------------
    # MAIN LOOP
    # ------------------------------------------------------------------
    def run(self):
        """Main detection loop."""
        cap = cv2.VideoCapture(self.config['camera_index'])

        if not cap.isOpened():
            print("[ERROR] Cannot open camera index " + str(self.config['camera_index']))
            print("[FIX] Try: python detect.py --camera 1")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.config['resolution'][0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config['resolution'][1])
        cap.set(cv2.CAP_PROP_FPS,          self.config['fps'])

        print("")
        print("=" * 60)
        print("DROWSINESS DETECTION SYSTEM")
        print("=" * 60)
        print("Press 'Q' to quit | 'S' to screenshot | 'A' toggle alarm")
        print("Camera: "        + str(self.config['camera_index']) +
              " | Resolution: " + str(self.config['resolution']))
        print("Alarm after: "   + str(self.config['closed_frames_threshold']) + " closed frames")
        print("Pipeline: Face Detection -> Eye Detection -> CNN Classification")
        print("=" * 60)
        print("")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to capture frame")
                    break

                frame         = cv2.flip(frame, 1)
                display_frame = self.process_frame(frame)

                cv2.imshow('Drowsiness Detection', display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = "screenshot_" + time.strftime('%Y%m%d_%H%M%S') + ".png"
                    cv2.imwrite(screenshot_path, display_frame)
                    print("[INFO] Screenshot saved: " + screenshot_path)
                elif key == ord('a'):
                    if self.alarm_active:
                        self.stop_alarm()
                    else:
                        self.alarm_active = True
                    print("[INFO] Alarm " + ('enabled' if self.alarm_active else 'disabled'))

        except Exception as e:
            print("[ERROR] Runtime error: " + str(e))
            import traceback
            traceback.print_exc()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            if self.face_mesh:
                try:
                    self.face_mesh.close()
                except:
                    pass
            self.stop_alarm()
            print("")
            print("[INFO] Detection stopped. Stay safe!")


def main():
    parser = argparse.ArgumentParser(description='Real-Time Drowsiness Detection')
    parser.add_argument('--model',  type=str, default='models/eye_cnn_best.pth', help='Model path')
    parser.add_argument('--alarm',  type=str, default='alarm.wav',               help='Alarm sound path')
    parser.add_argument('--frames', type=int, default=30,                         help='Closed frames before alarm')
    parser.add_argument('--camera', type=int, default=0,                          help='Camera index')
    parser.add_argument('--no-cnn', action='store_true',                          help='Disable CNN')

    args = parser.parse_args()

    # Start from DEFAULT_CONFIG so all keys are always present,
    # then override with CLI arguments.
    config = {**DEFAULT_CONFIG}
    config['model_path']              = args.model
    config['alarm_path']              = args.alarm
    config['closed_frames_threshold'] = args.frames
    config['camera_index']            = args.camera
    config['use_cnn']                 = not args.no_cnn

    detector = DrowsinessDetector(config)
    detector.run()


if __name__ == "__main__":
    main()