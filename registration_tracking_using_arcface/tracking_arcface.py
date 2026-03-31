
        
import cv2
import pickle
import threading
import time
import os
import numpy as np
from numpy.linalg import norm
from collections import deque
import warnings

# --- LATENCY FIX: FFMPEG NO-BUFFER FLAGS ---
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay"

from insightface.app import FaceAnalysis
from ultralytics import YOLO
from deepface import DeepFace
from onvif import ONVIFCamera

warnings.filterwarnings("ignore")

# --- Configuration ---
RTSP_URL = "rtsp://tapoc230:tapoc230@192.168.138.233:554/stream1"
ONVIF_IP = "192.168.138.233"
ONVIF_PORT = 2020
USERNAME = "tapoc230"
PASSWORD = "tapoc230"

current_state = "Initializing AI..."
analysis_data = None
analysis_lock = threading.Lock()

# --- SWEEP CONFIGURATION ---
# Tapo cameras max ~180 deg per direction.
# We sweep RIGHT for LEG_DURATION secs, then LEFT for LEG_DURATION secs = full room coverage.
SWEEP_SPEED        = 0.6   # Pan speed (0.1 - 1.0). Raise if camera moves too slowly.
SWEEP_LEG_DURATION = 8.0   # Seconds per direction leg. Tune this to your room size.


class VideoStream:
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        threading.Thread(target=self.update, args=(), daemon=True).start()

    def update(self):
        while not self.stopped:
            self.stream.grab()
            self.ret, self.frame = self.stream.retrieve()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()


def setup_onvif_ptz():
    mycam = ONVIFCamera(ONVIF_IP, ONVIF_PORT, USERNAME, PASSWORD)
    media = mycam.create_media_service()
    ptz = mycam.create_ptz_service()
    media_profile = media.GetProfiles()[0]

    request = ptz.create_type('ContinuousMove')
    request.ProfileToken = media_profile.token
    if request.Velocity is None:
        request.Velocity = ptz.GetStatus({'ProfileToken': media_profile.token}).Position

    if hasattr(request.Velocity, 'Zoom') and request.Velocity.Zoom is not None:
        request.Velocity.Zoom.x = 0.0

    return ptz, request


def create_smart_tracker():
    try:
        return cv2.TrackerKCF_create()
    except AttributeError:
        return cv2.legacy.TrackerKCF_create()


def send_ptz_command_async(ptz, request, vx, vy):
    def worker():
        try:
            if vx == 0.0 and vy == 0.0:
                ptz.Stop({'ProfileToken': request.ProfileToken, 'PanTilt': True, 'Zoom': False})
            else:
                request.Velocity.PanTilt.x = vx
                request.Velocity.PanTilt.y = vy
                ptz.ContinuousMove(request)
        except Exception as e:
            print(f"[PTZ Error] {e}")
    threading.Thread(target=worker, daemon=True).start()


def analyzer_worker():
    global current_state, analysis_data
    yolo_model = YOLO('yolov8n.pt')

    while True:
        with analysis_lock:
            data = analysis_data
            analysis_data = None

        if data is None:
            time.sleep(0.05)
            continue

        frame, bbox, history_q = data
        x, y, w, h = bbox

        movement = 0.0
        if len(history_q) > 1:
            dx = history_q[-1][0] - history_q[0][0]
            dy = history_q[-1][1] - history_q[0][1]
            movement = np.sqrt(dx**2 + dy**2)

        if movement > 100:
            current_state = "Suspicious movement"
            continue

        pad_x, pad_y_up, pad_y_down = 100, 80, 250
        cy1, cy2 = max(0, y - pad_y_up), min(frame.shape[0], y + h + pad_y_down)
        cx1, cx2 = max(0, x - pad_x), min(frame.shape[1], x + w + pad_x)
        crop = frame[cy1:cy2, cx1:cx2]

        if crop.size > 0:
            results = yolo_model(crop, conf=0.45, verbose=False)[0]
            classes = [int(cls) for cls in results.boxes.cls.cpu().numpy()]

            new_state = None
            if 67 in classes:
                new_state = "Using phone"
            elif any(c in classes for c in [63, 76]):
                new_state = "Working on laptop"
            elif 73 in classes:
                new_state = "Reading"
            elif any(c in classes for c in [41, 39, 40]):
                new_state = "Drinking"
            elif any(c in classes for c in [43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]):
                new_state = "Eating"
            elif any(c in classes for c in [68, 69, 70, 71, 72]):
                new_state = "Cooking"
            elif classes.count(0) > 1:
                new_state = "Talking to someone"

            if new_state:
                current_state = new_state
                continue

            try:
                analysis = DeepFace.analyze(crop, actions=['emotion'], enforce_detection=False, silent=True)
                emotion = analysis[0]['dominant_emotion']
                emotion_map = {
                    'happy': 'Happy', 'sad': 'Sad', 'angry': 'Angry',
                    'surprise': 'Surprised', 'fear': 'Suspicious'
                }
                if emotion == 'neutral':
                    new_state = "Tired / Idle" if movement < 5 else "Focused / Working"
                else:
                    new_state = emotion_map.get(emotion, "Idle")
                current_state = new_state
                continue
            except:
                pass

        current_state = "Idle"


# Global flag to cancel a sweep mid-way when target is found
sweep_cancel = threading.Event()

# --- SWEEP CONFIGURATION ---
SWEEP_SPEED        = 0.6
SWEEP_LEG_DURATION = 8.0   # Time to reach one wall from center


def do_sweep(ptz, ptz_request):
    """
    3-leg sweep to cover full 360 degrees:
      Leg 1: RIGHT for LEG_DURATION      → hits right wall
      Leg 2: LEFT  for LEG_DURATION * 2  → sweeps all the way to left wall
      Leg 3: RIGHT for LEG_DURATION      → returns to original center position
    """
    sweep_cancel.clear()

    legs = [
        ( SWEEP_SPEED, SWEEP_LEG_DURATION),       # Leg 1: go right
        (-SWEEP_SPEED, SWEEP_LEG_DURATION * 2),   # Leg 2: sweep full left
        ( SWEEP_SPEED, SWEEP_LEG_DURATION),        # Leg 3: return to center
    ]

    for i, (speed, duration) in enumerate(legs):
        if sweep_cancel.is_set():
            print("[SWEEP] Cancelled.")
            return

        direction = "RIGHT" if speed > 0 else "LEFT"
        print(f"[SWEEP] Leg {i+1}: {direction} for {duration}s")

        try:
            ptz_request.Velocity.PanTilt.x = speed
            ptz_request.Velocity.PanTilt.y = 0.0
            ptz.ContinuousMove(ptz_request)
        except Exception as e:
            print(f"[SWEEP] ContinuousMove error: {e}")
            return

        for _ in range(int(duration * 10)):
            if sweep_cancel.is_set():
                print("[SWEEP] Cancelled (target found).")
                return
            time.sleep(0.1)

    print("[SWEEP] Complete. Stopping motor.")
    try:
        ptz.Stop({'ProfileToken': ptz_request.ProfileToken, 'PanTilt': True, 'Zoom': False})
    except Exception as e:
        print(f"[SWEEP] Stop error: {e}")


def track_and_analyze(target_name):
    global analysis_data

    try:
        with open(f"faces/{target_name}.pkl", "rb") as f:
            target_encoding = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Profile '{target_name}.pkl' not found.")
        return

    ptz, ptz_request = setup_onvif_ptz()
    vs = VideoStream(RTSP_URL)
    time.sleep(1.0)

    face_app = FaceAnalysis(
        name='buffalo_l',
        allowed_modules=['detection', 'recognition'],
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640))

    threading.Thread(target=analyzer_worker, daemon=True).start()

    first_frame = vs.read()
    if first_frame is None:
        return

    first_frame = cv2.resize(first_frame, (960, 540))
    FRAME_HEIGHT, FRAME_WIDTH = first_frame.shape[:2]
    CENTER_X, CENTER_Y = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
    DEADZONE_X = int(FRAME_WIDTH * 0.15)
    DEADZONE_Y = int(FRAME_HEIGHT * 0.15)

    tracker = create_smart_tracker()
    current_vx, current_vy = 0.0, 0.0
    history = deque(maxlen=30)
    frame_count = 0

    # States: 0 = Standby, 1 = Tracking, 2 = Sweeping
    tracking_state = 2
    sweep_thread = None

    def start_sweep():
        nonlocal sweep_thread
        t = threading.Thread(target=do_sweep, args=(ptz, ptz_request), daemon=True)
        t.start()
        sweep_thread = t

    # Kick off initial sweep
    start_sweep()
    print(f"Initiating sweep for {target_name}... Press 'q' to quit.")

    while True:
        raw_frame = vs.read()
        if raw_frame is None:
            continue

        frame = cv2.resize(raw_frame, (960, 540))
        frame_count += 1

        # -------------------------------------------------------
        # SWEEPING / STANDBY — scan for face every frame
        # -------------------------------------------------------
        if tracking_state != 1:

            # If sweep thread finished naturally → enter standby
            if tracking_state == 2 and sweep_thread is not None and not sweep_thread.is_alive():
                print("[STATE] Sweep done. Standby.")
                tracking_state = 0
                sweep_thread = None

            faces = face_app.get(frame)
            for face in faces:
                sim = np.dot(target_encoding, face.embedding) / (
                    norm(target_encoding) * norm(face.embedding)
                )
                if sim > 0.45:
                    # Cancel sweep immediately
                    sweep_cancel.set()
                    try:
                        ptz.Stop({'ProfileToken': ptz_request.ProfileToken,
                                  'PanTilt': True, 'Zoom': False})
                    except:
                        pass

                    left, top, right, bottom = [int(c) for c in face.bbox]
                    pad = 30
                    bbox = (
                        max(0, left - pad),
                        max(0, top - pad),
                        (right - left) + pad * 2,
                        (bottom - top) + pad * 2
                    )
                    tracker = create_smart_tracker()
                    tracker.init(frame, bbox)
                    tracking_state = 1
                    history.clear()
                    current_vx, current_vy = 0.0, 0.0
                    print(f"[TARGET] Acquired! Confidence: {sim:.2f}")
                    break

        # -------------------------------------------------------
        # TRACKING
        # -------------------------------------------------------
        else:
            success, bbox = tracker.update(frame)

            if success:
                x, y, w, h = [int(v) for v in bbox]

                if frame_count % 10 == 0:
                    with analysis_lock:
                        analysis_data = (frame.copy(), (x, y, w, h), list(history))

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, current_state, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                offset_x = (x + w // 2) - CENTER_X
                offset_y = (y + h // 2) - CENTER_Y

                vx, vy = 0.0, 0.0
                if abs(offset_x) > DEADZONE_X:
                    vx = (0.8 if abs(offset_x) > DEADZONE_X * 2 else 0.2) * (1 if offset_x > 0 else -1)
                if abs(offset_y) > DEADZONE_Y:
                    vy = (0.8 if abs(offset_y) > DEADZONE_Y * 2 else 0.2) * (-1 if offset_y > 0 else 1)

                if vx != current_vx or vy != current_vy:
                    send_ptz_command_async(ptz, ptz_request, vx, vy)
                    current_vx, current_vy = vx, vy

            else:
                print("[TARGET] Lost. Starting sweep...")
                tracking_state = 2
                send_ptz_command_async(ptz, ptz_request, 0.0, 0.0)
                current_vx, current_vy = 0.0, 0.0
                time.sleep(0.4)   # Let motor fully stop before sweep
                start_sweep()

        # -------------------------------------------------------
        # HUD
        # -------------------------------------------------------
        labels = {0: "STANDBY", 1: "TRACKING", 2: "SWEEPING"}
        colors = {0: (128, 128, 128), 1: (0, 255, 0), 2: (0, 165, 255)}
        cv2.putText(frame, f"Mode: {labels.get(tracking_state, '')}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    colors.get(tracking_state, (255, 255, 255)), 2)

        cv2.imshow("Jetson Smart Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            sweep_cancel.set()
            try:
                ptz.Stop({'ProfileToken': ptz_request.ProfileToken, 'PanTilt': True, 'Zoom': False})
            except:
                pass
            break

    vs.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    track_and_analyze(input("Enter name to track: "))
