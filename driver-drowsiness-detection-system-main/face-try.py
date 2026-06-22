# -- coding: utf-8 --
import os
import cv2
import sys
import numpy as np
import mediapipe as mp
import pygame
from threading import Thread
from scipy.spatial import distance as dist

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sound_path = "alarm.wav"
WINDOW_NAME = "Face Detection"
CALIB_WINDOW = "Calibrating..."
# ── Haar Cascade ──────────────────────────────────────────────────
cascade_path = os.path.join(BASE_DIR, 'models', 'haarcascade_frontalface_default.xml')
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print(f"[ERROR] Failed to load cascade from {cascade_path}")
    sys.exit(1)

# ── MediaPipe ─────────────────────────────────────────────────────
mp_face   = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# ── Landmark indices ──────────────────────────────────────────────
MOUTH_INDEX = [61, 37, 0, 267, 291, 17]

# ── Yawn config ───────────────────────────────────────────────────
RESIZE_HEIGHT    = 460
YAWN_FRAMES      = 15
MAR_THRESH       = None   # set after calibration
yawnCount        = 0
yawnState        = 0
current_mar      = 0.0
yawn_sound_playing = False

sound_path_yawn  = os.path.join(BASE_DIR, "yawn_alert.wav")


def set_fullscreen(window_name, enabled):
    mode = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)

# ── Audio ─────────────────────────────────────────────────────────
def play_yawn_sound():
    try:
        pygame.mixer.init()
        yawn_sound = pygame.mixer.Sound(sound_path_yawn)
        yawn_sound.play()
    except Exception as e:
        print(f"Yawn audio error: {e}")

# ── Helpers ───────────────────────────────────────────────────────
def histogram_equalization(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def resize_frame(f):
    h, _ = f.shape[:2]
    s = np.float32(h) / RESIZE_HEIGHT
    return cv2.resize(f, None, fx=1/s, fy=1/s, interpolation=cv2.INTER_LINEAR)

def mouth_aspect_ratio(pts):
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def getLandmarks(im):
    results = face_mesh.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None
    h, w = im.shape[:2]
    return [(int(l.x * w), int(l.y * h))
            for l in results.multi_face_landmarks[0].landmark]

def checkYawnStatus(landmarks, frame):
    global current_mar, yawnCount, yawnState, MAR_THRESH
    mouth_pts = [landmarks[i] for i in MOUTH_INDEX]
    mar = mouth_aspect_ratio(mouth_pts)
    current_mar = mar

    for pt in mouth_pts:
        cv2.circle(frame, pt, 2, (0, 255, 255), -1, cv2.LINE_AA)

    if mar > MAR_THRESH:
        yawnState += 1
    else:
        if yawnState >= YAWN_FRAMES:
            yawnCount += 1
        yawnState = 0

    return yawnState >= YAWN_FRAMES, mar

# ── Webcam init ───────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Cannot access webcam.")
    sys.exit(1)

# ── MAR Calibration ───────────────────────────────────────────────
print("MAR Calibration: keep mouth CLOSED for 2 seconds...")
mar_samples      = []
mar_calib_frames = 60
ret, frame       = cap.read()
cv2.namedWindow(CALIB_WINDOW, cv2.WINDOW_NORMAL)

while len(mar_samples) < mar_calib_frames:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    frame    = resize_frame(frame)
    adjusted = histogram_equalization(frame)
    lm       = getLandmarks(adjusted)

    if lm is not None:
        mouth_pts = [lm[i] for i in MOUTH_INDEX]
        mar_samples.append(mouth_aspect_ratio(mouth_pts))

    progress = int((len(mar_samples) / mar_calib_frames) * 300)
    cv2.rectangle(frame, (10, 50), (310, 72), (40, 40, 40), -1)
    cv2.rectangle(frame, (10, 50), (10 + progress, 72), (0, 220, 0), -1)
    cv2.putText(frame, "Keep mouth CLOSED",
                (10, 42), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imshow(CALIB_WINDOW, frame)
    if cv2.getWindowProperty(CALIB_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        break
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord('q')):
        break

cv2.destroyWindow(CALIB_WINDOW)

resting_mar = np.mean(mar_samples) if mar_samples else 0.55
MAR_THRESH  = resting_mar * 1.40
print(f"Resting MAR: {resting_mar:.3f}  ->  Yawn threshold: {MAR_THRESH:.3f}")
 

# ── Main loop ─────────────────────────────────────────────────────
try:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    is_fullscreen = False
    while True:
        ret, img = cap.read()
        if not ret or img is None:
            print("[WARNING] Failed to read frame.")
            continue

        img      = resize_frame(img)
        adjusted = histogram_equalization(img)
        gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # ── Face detection (Haar) ──────────────────────────────────
        try:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        except cv2.error as e:
            print(f"[ERROR] detectMultiScale failed: {e}")
            continue

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 3)

        # ── Yawn detection (MediaPipe) ─────────────────────────────
        landmarks = getLandmarks(adjusted)
        isYawning = False

        if landmarks is not None:
            isYawning, mar = checkYawnStatus(landmarks, img)

            if isYawning:
                cv2.putText(img, "! YAWNING DETECTED !", (50, 60),
                            cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
                if not yawn_sound_playing:
                    yawn_sound_playing = True
                    t = Thread(target=play_yawn_sound)
                    t.daemon = True
                    t.start()
            else:
                yawn_sound_playing = False

            # HUD
            cv2.putText(img, f"Yawns : {yawnCount}", (10, 20),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 165, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"MAR:{mar:.2f}  Thr:{MAR_THRESH:.2f}", (10, 45),
                        cv2.FONT_HERSHEY_COMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "No face — check lighting",
                        (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 1)

        cv2.putText(img, "Keys: f=fullscreen, q/ESC=exit", (10, img.shape[0] - 10),
                    cv2.FONT_HERSHEY_COMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, img)

        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            print("[INFO] Window closed by user.")
            break

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            print("[INFO] Exiting on user request.")
            break
        if key == ord('f'):
            is_fullscreen = not is_fullscreen
            set_fullscreen(WINDOW_NAME, is_fullscreen)

except KeyboardInterrupt:
    print("\n[INFO] Exiting on Ctrl+C")

finally:
    cap.release()
    cv2.destroyAllWindows()