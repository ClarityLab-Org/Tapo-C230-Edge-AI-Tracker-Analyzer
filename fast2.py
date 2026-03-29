import cv2
import face_recognition
import pickle
import threading
import time
import os
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from onvif import ONVIFCamera

RTSP_URL = "rtsp://tapoc230:tapoc230@192.168.138.233:554/stream1"
ONVIF_IP = "192.168.138.233"
ONVIF_PORT = 2020
USERNAME = "tapoc230"
PASSWORD = "tapoc230"

app = FastAPI()

latest_frame = None
frame_lock = threading.Lock()

tracking_active_flag = False
target_person = None
system_status = "Idle"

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

def core_loop():
    global latest_frame, tracking_active_flag, target_person, system_status
    
    vs = VideoStream(RTSP_URL)
    time.sleep(1.0)
    
    ptz, ptz_request = None, None
    tracker = None
    target_encoding = None
    tracking_active = False
    current_vx, current_vy = 0.0, 0.0

    while True:
        frame = vs.read()
        if frame is None:
            continue
            
        if tracking_active_flag and target_person is not None:
            if target_encoding is None:
                system_status = f"Loading profile for {target_person}..."
                try:
                    with open(f"faces/{target_person}.pkl", "rb") as f:
                        target_encoding = pickle.load(f)
                    ptz, ptz_request = setup_onvif_ptz()
                    tracker = create_smart_tracker()
                    FRAME_HEIGHT, FRAME_WIDTH = frame.shape[:2]
                    CENTER_X, CENTER_Y = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
                    DEADZONE_X, DEADZONE_Y = 200, 200
                except FileNotFoundError:
                    system_status = f"Error: Profile {target_person} not found."
                    tracking_active_flag = False
                    continue

            if not tracking_active:
                system_status = f"Searching for {target_person}..."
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
                        break
            else:
                system_status = f"Tracking {target_person}"
                success, bbox = tracker.update(frame)

                if success:
                    x, y, w, h = [int(v) for v in bbox]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, "Tracking", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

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
        else:
            if system_status != "Idle" and "Error" not in system_status:
                system_status = "Idle"
            if tracking_active:
                tracking_active = False
                target_encoding = None
                if current_vx != 0.0 or current_vy != 0.0:
                    send_ptz_command_async(ptz, ptz_request, 0.0, 0.0)
                    current_vx, current_vy = 0.0, 0.0

        with frame_lock:
            latest_frame = frame.copy()

threading.Thread(target=core_loop, daemon=True).start()

def generate_mjpeg():
    while True:
        with frame_lock:
            if latest_frame is None:
                continue
            frame_to_encode = latest_frame.copy()
            
        ret, buffer = cv2.imencode('.jpg', frame_to_encode)
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/state")
def get_state():
    return {"status": system_status}

@app.post("/register/{name}")
def register_person(name: str):
    with frame_lock:
        if latest_frame is None:
            return {"status": "error", "message": "Camera stream not ready."}
        frame_copy = latest_frame.copy()
        
    rgb_frame = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
    faces = face_recognition.face_locations(rgb_frame)
    
    if len(faces) == 1:
        encoding = face_recognition.face_encodings(rgb_frame, faces)[0]
        os.makedirs("faces", exist_ok=True)
        with open(f"faces/{name}.pkl", "wb") as f:
            pickle.dump(encoding, f)
        return {"status": "success", "message": f"{name} registered successfully!"}
    elif len(faces) == 0:
        return {"status": "error", "message": "No face detected. Look directly at the camera."}
    else:
        return {"status": "error", "message": "Multiple faces detected. Ensure only one person is in frame."}

@app.get("/start_tracking/{name}")
def start_tracking(name: str):
    global tracking_active_flag, target_person
    target_person = name
    tracking_active_flag = True
    return {"message": f"Started tracking {name}"}

@app.get("/stop_tracking")
def stop_tracking():
    global tracking_active_flag, target_person, system_status
    tracking_active_flag = False
    target_person = None
    system_status = "Idle"
    return {"message": "Tracking stopped"}

@app.get("/")
def index():
    html_content = """
    <html>
        <head>
            <title>Tapo Tracking & Registration</title>
            <style>
                body { font-family: Arial; background: #121212; color: white; text-align: center; }
                img { max-width: 80%; border: 3px solid #333; border-radius: 10px; margin-top: 20px;}
                .status { font-size: 24px; color: #00ff00; margin-top: 20px; font-weight: bold;}
                input, button { padding: 10px; margin: 10px; font-size: 16px; border-radius: 5px; }
                .panel { background: #1e1e1e; padding: 20px; border-radius: 10px; display: inline-block; margin: 10px; vertical-align: top;}
            </style>
            <script>
                setInterval(() => {
                    fetch('/state').then(response => response.json()).then(data => {
                        document.getElementById('status').innerText = "Status: " + data.status;
                    });
                }, 500);
                
                function startTracking() {
                    let name = document.getElementById('trackName').value;
                    if(name) fetch('/start_tracking/' + name);
                }
                function stopTracking() {
                    fetch('/stop_tracking');
                }
                function registerPerson() {
                    let name = document.getElementById('regName').value;
                    if(!name) return alert("Please enter a name first.");
                    
                    fetch('/register/' + name, {method: 'POST'})
                    .then(response => response.json())
                    .then(data => {
                        alert(data.message);
                    });
                }
            </script>
        </head>
        <body>
            <h1>Tapo PTZ Tracker</h1>
            
            <div class="panel">
                <h3>Track Person</h3>
                <input type="text" id="trackName" placeholder="Enter name to track">
                <br>
                <button onclick="startTracking()">Start Tracking</button>
                <button onclick="stopTracking()">Stop Tracking</button>
            </div>

            <div class="panel">
                <h3>Register Face</h3>
                <input type="text" id="regName" placeholder="Enter new name">
                <br>
                <button onclick="registerPerson()">Capture & Register</button>
            </div>

            <div id="status" class="status">Status: Idle</div>
            <img src="/video_feed" />
        </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)