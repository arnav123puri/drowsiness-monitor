"""
debug_eyes.py
Extract and save eye images from webcam for building your dataset.
Uses Haar Cascade (always works) + optional MediaPipe.
Press SPACE to save detected eyes, 'Q' to quit.
Saves to debug_eyes/closed/ and debug_eyes/open/ folders.
"""
import os
import cv2
import numpy as np
from datetime import datetime

# Create output folders
for folder in ['debug_eyes/closed', 'debug_eyes/open']:
    os.makedirs(folder, exist_ok=True)

# Load Haar Cascade (primary method - always works)
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Optional MediaPipe
try:
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
    MP_AVAILABLE = True
    print("[INFO] MediaPipe available (optional enhancement)")
except:
    face_mesh = None
    MP_AVAILABLE = False
    print("[INFO] MediaPipe not available - using Haar Cascade only")

cap = cv2.VideoCapture(0)
saved_count = 0
mode = "closed"  # Toggle between closed/open

print("[INFO] Press SPACE to save eyes | C to toggle Closed/Open mode | Q to quit")
print("[INFO] Current mode: CLOSED - close your eyes and press SPACE")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Camera not accessible")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    display = frame.copy()

    eyes_roi = []

    # Method 1: Haar Cascade (always works)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (fx, fy, fw, fh) in faces:
        cv2.rectangle(display, (fx, fy), (fx+fw, fy+fh), (255, 0, 0), 2)
        roi_gray = gray[fy:fy+fh, fx:fx+fw]
        roi_color = frame[fy:fy+fh, fx:fx+fw]

        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):  # Max 2 eyes per face
            # Convert to full frame coordinates
            abs_x, abs_y = fx + ex, fy + ey
            eyes_roi.append((abs_x, abs_y, ew, eh))

            color = (0, 255, 0) if mode == "open" else (0, 0, 255)
            cv2.rectangle(display, (abs_x, abs_y), (abs_x+ew, abs_y+eh), color, 2)
            cv2.putText(display, f"Eye {i+1}", (abs_x, abs_y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Method 2: MediaPipe (if available - for comparison)
    if MP_AVAILABLE and face_mesh and len(eyes_roi) < 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results and results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            LEFT_EYE = [362, 385, 387, 263, 373, 380]
            RIGHT_EYE = [33, 160, 158, 133, 153, 144]

            for eye_indices in [LEFT_EYE, RIGHT_EYE]:
                points = []
                for idx in eye_indices:
                    lm = landmarks.landmark[idx]
                    points.append((int(lm.x * w), int(lm.y * h)))

                if points:
                    xs = [p[0] for p in points]
                    ys = [p[1] for p in points]
                    margin = 15
                    x1, y1 = max(0, min(xs) - margin), max(0, min(ys) - margin)
                    x2, y2 = min(w, max(xs) + margin), min(h, max(ys) + margin)

                    if x2 > x1 and y2 > y1:
                        eyes_roi.append((x1, y1, x2-x1, y2-y1))
                        cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 0), 2)

    # HUD
    mode_color = (0, 255, 0) if mode == "open" else (0, 0, 255)
    cv2.putText(display, f"Mode: {mode.upper()}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
    cv2.putText(display, f"Saved: {saved_count} | Eyes: {len(eyes_roi)} | SPACE=Save | C=Toggle | Q=Quit", 
               (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow('Eye Capture (Haar Cascade + Optional MediaPipe)', display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        mode = "open" if mode == "closed" else "closed"
        print(f"[INFO] Switched to {mode.upper()} mode")
    elif key == ord(' ') and eyes_roi:
        for i, (ex, ey, ew, eh) in enumerate(eyes_roi[:2]):
            # Ensure valid crop
            ex, ey = max(0, ex), max(0, ey)
            ew, eh = min(w-ex, ew), min(h-ey, eh)

            if ew > 20 and eh > 20:
                eye_img = frame[ey:ey+eh, ex:ex+ew]
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                path = os.path.join(f"debug_eyes/{mode}", f"eye_{timestamp}_{i}.png")
                cv2.imwrite(path, eye_img)
                saved_count += 1

        print(f"[INFO] Saved {min(len(eyes_roi), 2)} eyes to debug_eyes/{mode}/ (Total: {saved_count})")

cap.release()
cv2.destroyAllWindows()
if face_mesh:
    face_mesh.close()

print(f"\n[INFO] Captured {saved_count} eye images total.")
print(f"[INFO] Images saved in:")
print(f"       - debug_eyes/closed/  (for closed eye training data)")
print(f"       - debug_eyes/open/    (for open eye training data)")
print(f"[INFO] Next steps:")
print(f"       1. Review images and delete bad ones")
print(f"       2. Run: python prepare_dataset.py --source debug_eyes --output dataset")
print(f"       3. Run: python train.py --data_dir dataset")