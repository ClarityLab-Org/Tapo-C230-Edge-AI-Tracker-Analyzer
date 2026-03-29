import cv2
import face_recognition
import pickle
import threading
import time
import numpy as np
from collections import deque
from onvif import ONVIFCamera
from ultralytics import YOLO
from deepface import DeepFace
import warnings

warnings.filterwarnings("ignore")

RTSP_URL = "rtsp://tapoc230:tapoc230@192.168.138.233:554/stream1"
ONVIF_IP = "192.168.138.233"
ONVIF_PORT = 2020
USERNAME = "tapoc230"
PASSWORD = "tapoc230"

current_state = "Initializing AI..."
analysis_data = None
analysis_lock = threading.Lock()

class VideoStream:
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src)
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        threading.Thread(target=self.update, args=(), daemon=True).start()

    def update(self):
        while not self.stopped:
            self.ret, self.frame = self.stream.read()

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
        if vx == 0.0 and vy == 0.0:
            ptz.Stop({'ProfileToken': request.ProfileToken, 'PanTilt': True, 'Zoom': False})
        else:
            request.Velocity.PanTilt.x = vx
            request.Velocity.PanTilt.y = vy
            ptz.ContinuousMove(request)
    threading.Thread(target=worker, daemon=True).start()

def analyzer_worker():
    global current_state, analysis_data
    yolo_model = YOLO('../yolov8n.pt')
    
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
            
        if movement > 150:
            current_state = "Suspicious movement"
            continue

        pad_x = 150
        pad_y_up = 100
        pad_y_down = 400 
        
        cy1, cy2 = max(0, y - pad_y_up), min(frame.shape[0], y + h + pad_y_down)
        cx1, cx2 = max(0, x - pad_x), min(frame.shape[1], x + w + pad_x)
        crop = frame[cy1:cy2, cx1:cx2]
        
        if crop.size > 0:
            results = yolo_model(crop, conf=0.45, verbose=False)[0]
            classes = [int(cls) for cls in results.boxes.cls.cpu().numpy()]
            
            new_state = None
            if 67 in classes: new_state = "Using phone"
            elif any(c in classes for c in [63, 76]): new_state = "Working on laptop"
            elif 73 in classes: new_state = "Reading"
            elif any(c in classes for c in [41, 39, 40]): new_state = "Drinking"
            elif any(c in classes for c in [43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]): new_state = "Eating" 
            elif any(c in classes for c in [68, 69, 70, 71, 72]): new_state = "Cooking"
            elif classes.count(0) > 1: new_state = "Talking to someone"
            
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
                    if movement < 5:
                        new_state = "Tired / Idle"
                    else:
                        new_state = "Focused / Working"
                else:
                    new_state = emotion_map.get(emotion, "Idle")
                    
                current_state = new_state
                continue
            except:
                pass
                
        current_state = "Idle"

def track_and_analyze(target_name):
    global analysis_data
    
    try:
        with open(f"faces/{target_name}.pkl", "rb") as f:
            target_encoding = pickle.load(f)
    except FileNotFoundError:
        return

    ptz, ptz_request = setup_onvif_ptz()
    vs = VideoStream(RTSP_URL)
    time.sleep(1.0)

    threading.Thread(target=analyzer_worker, daemon=True).start()

    first_frame = vs.read()
    FRAME_HEIGHT, FRAME_WIDTH = first_frame.shape[:2]
    CENTER_X, CENTER_Y = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
    DEADZONE_X, DEADZONE_Y = 200, 200

    tracker = create_smart_tracker()
    tracking_active = False

    current_vx, current_vy = 0.0, 0.0
    history = deque(maxlen=30)
    frame_count = 0

    while True:
        frame = vs.read()
        if frame is None: continue
        frame_count += 1

        if not tracking_active:
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            for location, encoding in zip(face_locations, face_encodings):
                if face_recognition.compare_faces([target_encoding], encoding, tolerance=0.5)[0]:
                    top, right, bottom, left = [c * 4 for c in location]
                    pad = 30
                    bbox = (max(0, left - pad), max(0, top - pad), (right - left) + (pad*2), (bottom - top) + (pad*2))
                    tracker = create_smart_tracker()
                    tracker.init(frame, bbox)
                    tracking_active = True
                    history.clear()
                    break
        else:
            success, bbox = tracker.update(frame)

            if success:
                x, y, w, h = [int(v) for v in bbox]
                
                if frame_count % 10 == 0:
                    with analysis_lock:
                        analysis_data = (frame.copy(), (x, y, w, h), list(history))

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, current_state, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                offset_x = (x + (w // 2)) - CENTER_X
                offset_y = (y + (h // 2)) - CENTER_Y

                vx, vy = 0.0, 0.0
                if abs(offset_x) > DEADZONE_X:
                    vx = (0.8 if abs(offset_x) > (DEADZONE_X * 2) else 0.15) * (1 if offset_x > 0 else -1)
                if abs(offset_y) > DEADZONE_Y:
                    vy = (0.8 if abs(offset_y) > (DEADZONE_Y * 2) else 0.15) * (-1 if offset_y > 0 else 1)

                if vx != current_vx or vy != current_vy:
                    send_ptz_command_async(ptz, ptz_request, vx, vy)
                    current_vx, current_vy = vx, vy
            else:
                tracking_active = False
                if current_vx != 0.0 or current_vy != 0.0:
                    send_ptz_command_async(ptz, ptz_request, 0.0, 0.0)
                    current_vx, current_vy = 0.0, 0.0

        cv2.imshow("Advanced Async AI Tracking", cv2.resize(frame, (0, 0), fx=0.5, fy=0.5))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            if current_vx != 0.0 or current_vy != 0.0:
                send_ptz_command_async(ptz, ptz_request, 0.0, 0.0)
            break

    vs.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    track_and_analyze(input("Enter name to track: "))
