# -*- coding: utf-8 -*-

import mediapipe as mp
import sys
import cv2
import time
import numpy as np
from scipy.spatial import distance as dist
from threading import Thread
import pygame
import queue
from datetime import datetime


RESIZE_HEIGHT   = 460
thresh          = 0.27   # EAR threshold → eye closed
MAR_THRESH      = None   # set dynamically during MAR calibration
YAWN_FRAMES     = 15     # frames mouth must stay open to count as yawn

sound_path = "alarm.wav"
WINDOW_NAME = "Blink & Yawn Detection"
CALIB_WINDOW = "Calibrating..."

# ── MediaPipe ─────────────────────────────────────────────────────
mp_face   = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# ── Landmark indices ──────────────────────────────────────────────
leftEyeIndex  = [362, 385, 387, 263, 373, 380]
rightEyeIndex = [33,  160, 158, 133, 153, 144]
MOUTH_INDEX   = [61,  37,  0,   267, 291, 17 ]

# ── State variables ───────────────────────────────────────────────
blinkCount = 0
yawnCount  = 0
drowsy     = 0
state      = 0
yawnState  = 0

blinkTime  = 0.15
drowsyTime = 1.5
ALARM_ON   = False
threadStatusQ = queue.Queue()

current_ear        = 0.0
current_mar        = 0.0
session_ear_values = []
session_alerts     = 0
session_start_time = None
session_active     = False


class TempSessionTracker:
    def __init__(self):
        global session_start_time, session_active
        session_start_time = datetime.now()
        session_active = True
        print(f"Session started at: {session_start_time}")

    def add_ear_value(self, ear_value):
        global session_ear_values, current_ear
        current_ear = ear_value
        session_ear_values.append({
            "value": round(ear_value, 4),
            "timestamp": datetime.now().isoformat()
        })

    def add_alert(self):
        global session_alerts
        session_alerts += 1
        print(f"Alert #{session_alerts} at: {datetime.now()}")

    def end_session(self):
        global session_active
        if session_active:
            duration = (datetime.now() - session_start_time).total_seconds() / 60
            avg_ear  = (sum(i["value"] for i in session_ear_values)
                        / len(session_ear_values)) if session_ear_values else 0
            print(f"\n=== Session Summary ===")
            print(f"Duration     : {duration:.2f} min")
            print(f"Average EAR  : {avg_ear:.4f}")
            print(f"Alerts       : {session_alerts}")
            print(f"Blinks       : {blinkCount}")
            print(f"Yawns        : {yawnCount}")
            session_active = False


session_tracker = None


def set_fullscreen(window_name, enabled):
    mode = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)


# ── Image helper ──────────────────────────────────────────────────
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


# ── Audio ─────────────────────────────────────────────────────────
def soundAlert(path, q):
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if not q.empty() and q.get():
                pygame.mixer.music.stop()
                break
            time.sleep(0.1)
    except Exception as e:
        print(f"Audio error: {e}")


# ── EAR / MAR ─────────────────────────────────────────────────────
def eye_aspect_ratio(pts):
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(pts):
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)


# ── Landmark extractor ────────────────────────────────────────────
def getLandmarks(im):
    results = face_mesh.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None
    h, w = im.shape[:2]
    return [(int(l.x * w), int(l.y * h))
            for l in results.multi_face_landmarks[0].landmark]


# ── Eye status ────────────────────────────────────────────────────
def checkEyeStatus(landmarks):
    global current_ear, session_tracker, frame
    hullL = [landmarks[i] for i in leftEyeIndex]
    hullR = [landmarks[i] for i in rightEyeIndex]
    ear = (eye_aspect_ratio(hullL) + eye_aspect_ratio(hullR)) / 2.0
    current_ear = ear
    if session_tracker:
        session_tracker.add_ear_value(ear)
    return 0 if ear < thresh else 1


# ── Yawn status ───────────────────────────────────────────────────
def checkYawnStatus(landmarks):
    global current_mar, yawnCount, yawnState, MAR_THRESH, frame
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


# ── Blink status ──────────────────────────────────────────────────
def checkBlinkStatus(eyeStatus):
    global state, blinkCount, drowsy, session_tracker

    if 0 <= state <= falseBlinkLimit:
        state = 0 if eyeStatus else state + 1
    elif falseBlinkLimit < state < drowsyLimit:
        if eyeStatus:
            blinkCount += 1
            state = 0
        else:
            state += 1
    else:
        if eyeStatus:
            state = 0
            drowsy = 0  # Reset drowsy when eyes open
            blinkCount += 1
        else:
            drowsy = 3
        if session_tracker:
            session_tracker.add_alert()

    #Also reduce drowsy gradually when eyes are open
    if eyeStatus and drowsy > 0:
        drowsy = max(0, drowsy - 1)

# ── Webcam init ───────────────────────────────────────────────────
capture = cv2.VideoCapture(0)
for _ in range(10):
    ret, frame = capture.read()

if not capture.isOpened():
    print("Error: Could not open webcam.")
    sys.exit()


# ── Phase 1: SPF Calibration ──────────────────────────────────────
totalTime   = 0.0
validFrames = 0
dummyFrames = 100

print("Caliberation in Progress!")
cv2.namedWindow(CALIB_WINDOW, cv2.WINDOW_NORMAL)
while validFrames < dummyFrames:
    t = time.time()
    ret, frame = capture.read()
    if not ret or frame is None:
        break

    frame     = resize_frame(frame)
    adjusted  = histogram_equalization(frame)
    landmarks = getLandmarks(adjusted)

    if landmarks is None:
        cv2.putText(frame, "No face — check lighting",
                    (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imshow(CALIB_WINDOW, frame)
        if cv2.getWindowProperty(CALIB_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
    else:
        totalTime  += time.time() - t
        validFrames += 1

print("Caliberation Complete!")
spf = totalTime / dummyFrames
print(f"Current SPF: {spf * 1000:.2f} ms")

drowsyLimit     = drowsyTime / spf
falseBlinkLimit = blinkTime  / spf
print(f"Drowsy limit: {drowsyLimit:.1f}  False blink limit: {falseBlinkLimit:.1f}")


# ── Phase 2: MAR Calibration ─────────────────────────────────────
# Measures YOUR resting closed-mouth MAR so threshold adapts to your face
print("MAR Calibration: keep mouth CLOSED for 2 seconds...")
mar_samples      = []
mar_calib_frames = 60

while len(mar_samples) < mar_calib_frames:
    ret, frame = capture.read()
    if not ret or frame is None:
        break
    frame     = resize_frame(frame)
    adjusted  = histogram_equalization(frame)
    landmarks = getLandmarks(adjusted)

    if landmarks is not None:
        mouth_pts = [landmarks[i] for i in MOUTH_INDEX]
        mar_samples.append(mouth_aspect_ratio(mouth_pts))

    # Progress bar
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
# Yawn threshold = resting MAR + 40% headroom
# e.g. your face: resting=0.68 → threshold=0.95  (fixes false positives)
MAR_THRESH  = resting_mar * 1.40
print(f"Resting MAR: {resting_mar:.3f}  →  Yawn threshold: {MAR_THRESH:.3f}")

session_tracker = TempSessionTracker()


# ── Main loop ─────────────────────────────────────────────────────
if __name__ == "__main__":
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    is_fullscreen = False
    vid_writer = cv2.VideoWriter(
        'output.avi', cv2.VideoWriter_fourcc(*'MJPG'),
        15, (frame.shape[1], frame.shape[0])
    )

    while True:
        try:
            ret, frame = capture.read()
            if not ret or frame is None:
                break

            frame     = resize_frame(frame)
            adjusted  = histogram_equalization(frame)
            landmarks = getLandmarks(adjusted)

            if landmarks is None:
                cv2.putText(frame, "No face — check lighting",
                            (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 1)
                cv2.putText(frame, "Keys: f=fullscreen, q/ESC=exit", (10, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_COMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord('q')):
                    break
                if k == ord('f'):
                    is_fullscreen = not is_fullscreen
                    set_fullscreen(WINDOW_NAME, is_fullscreen)
                continue

            eyeStatus      = checkEyeStatus(landmarks)
            checkBlinkStatus(eyeStatus)
            isYawning, mar = checkYawnStatus(landmarks) 
            if eyeStatus and state == 0:
             drowsy = 0

            # Draw eye landmarks
            for i in leftEyeIndex:
                cv2.circle(frame, landmarks[i], 2, (0, 255, 0), -1, cv2.LINE_AA)
            for i in rightEyeIndex:
                cv2.circle(frame, landmarks[i], 2, (0, 255, 0), -1, cv2.LINE_AA)

            # Alerts
            alert_triggered = drowsy or isYawning
            if drowsy:
                cv2.putText(frame, "! DROWSINESS ALERT !", (60, 50),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            if isYawning:
                cv2.putText(frame, "! YAWNING DETECTED !", (60, 95),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 165, 255), 2, cv2.LINE_AA)

            if alert_triggered:
                if not ALARM_ON:
                    ALARM_ON = True
                    threadStatusQ.put(not ALARM_ON)
                    t = Thread(target=soundAlert, args=(sound_path, threadStatusQ))
                    t.daemon = True
                    t.start()
                    if session_tracker:
                        session_tracker.add_alert()
            else:
                ALARM_ON = False

            # HUD
            cv2.putText(frame, f"Blinks : {blinkCount}", (10, 20),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Yawns  : {yawnCount}", (10, 45),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 165, 255), 1, cv2.LINE_AA)
            cv2.putText(frame,
                        f"EAR:{current_ear:.2f}  MAR:{mar:.2f}  Thr:{MAR_THRESH:.2f}",
                        (10, 70), cv2.FONT_HERSHEY_COMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, "Keys: f=fullscreen, q/ESC=exit", (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_COMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)
            vid_writer.write(frame)

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            k = cv2.waitKey(1) & 0xFF
            if k == ord('r'):
                state, drowsy, yawnState, ALARM_ON = 0, 0, 0, False
                threadStatusQ.put(not ALARM_ON)
            elif k in (27, ord('q')):
                break
            elif k == ord('f'):
                is_fullscreen = not is_fullscreen
                set_fullscreen(WINDOW_NAME, is_fullscreen)

        except Exception as e:
            print(e)

    if session_tracker:
        session_tracker.end_session()

    capture.release()
    vid_writer.release()
    cv2.destroyAllWindows()
