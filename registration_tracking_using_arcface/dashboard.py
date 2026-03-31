import cv2
import pickle
import threading
import time
import os
import uvicorn
import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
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

app = FastAPI()

# --- Global States & Locks ---
display_frame = None
display_lock = threading.Lock()
ai_lock = threading.Lock() 

tracking_active_flag = False
target_person = None
system_status = "Idle"
flip_video = False

global_ptz = None
global_ptz_req = None

current_state = "Initializing AI..."
analysis_data = None
analysis_lock = threading.Lock()
sweep_cancel = threading.Event()

# --- SWEEP CONFIGURATION (Claude's Logic Maintained) ---
SWEEP_SPEED        = 0.6   
SWEEP_LEG_DURATION = 8.0   

# --- Initialize Global Face Model ---
print("Loading ArcFace Model...")
face_app = FaceAnalysis(
    name='buffalo_l', 
    allowed_modules=['detection', 'recognition'], 
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app.prepare(ctx_id=0, det_size=(640, 640))
print("ArcFace Loaded successfully!")

# --- Core Camera & Tracking Classes ---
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
    try:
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
    except Exception as e:
        print(f"ONVIF Error: {e}")
        return None, None

def create_smart_tracker():
    try:
        return cv2.TrackerKCF_create()
    except AttributeError:
        return cv2.legacy.TrackerKCF_create()

def send_ptz_command_async(ptz, request, vx, vy):
    if not ptz or not request: return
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

        # --- THE YOLO PERFORMANCE FIX ---
        # Reverted back to the original massive padding so YOLO can see laptops/hands again
        pad_x, pad_y_up, pad_y_down = 150, 100, 400
        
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
                emotion_map = {'happy': 'Happy', 'sad': 'Sad', 'angry': 'Angry', 'surprise': 'Surprised', 'fear': 'Suspicious'}
                if emotion == 'neutral':
                    new_state = "Tired / Idle" if movement < 5 else "Focused / Working"
                else:
                    new_state = emotion_map.get(emotion, "Idle")
                current_state = new_state
                continue
            except:
                pass

        current_state = "Idle"

def do_sweep(ptz, ptz_request):
    """Claude's 3-leg hardware sweep."""
    sweep_cancel.clear()
    legs = [
        ( SWEEP_SPEED, SWEEP_LEG_DURATION),       
        (-SWEEP_SPEED, SWEEP_LEG_DURATION * 2),   
        ( SWEEP_SPEED, SWEEP_LEG_DURATION),        
    ]

    for i, (speed, duration) in enumerate(legs):
        if sweep_cancel.is_set(): return
        try:
            ptz_request.Velocity.PanTilt.x = speed
            ptz_request.Velocity.PanTilt.y = 0.0
            ptz.ContinuousMove(ptz_request)
        except Exception:
            pass

        for _ in range(int(duration * 10)):
            if sweep_cancel.is_set(): return
            time.sleep(0.1)

    try:
        ptz.Stop({'ProfileToken': ptz_request.ProfileToken, 'PanTilt': True, 'Zoom': False})
    except Exception:
        pass

# --- Thread 1: The Core Tracking & Streaming Loop ---
def core_loop():
    global display_frame, tracking_active_flag, target_person, system_status, flip_video
    global global_ptz, global_ptz_req, current_state, analysis_data
    
    vs = VideoStream(RTSP_URL)
    time.sleep(1.0)
    
    global_ptz, global_ptz_req = setup_onvif_ptz()
    threading.Thread(target=analyzer_worker, daemon=True).start()
    
    tracker = create_smart_tracker()
    current_vx, current_vy = 0.0, 0.0
    history = deque(maxlen=30)
    frame_count = 0
    
    tracking_state = 0 # 0=Standby, 1=Tracking, 2=Sweeping
    sweep_thread = None
    target_encoding = None
    loaded_person = None

    def start_sweep():
        nonlocal sweep_thread
        sweep_cancel.clear()
        t = threading.Thread(target=do_sweep, args=(global_ptz, global_ptz_req), daemon=True)
        t.start()
        sweep_thread = t

    while True:
        raw_frame = vs.read()
        if raw_frame is None:
            time.sleep(0.01)
            continue
            
        frame = cv2.resize(raw_frame, (960, 540))
        frame_count += 1
        
        if flip_video:
            frame = cv2.flip(frame, -1)

        # ==========================================
        # ACTIVE AI MODE
        # ==========================================
        if tracking_active_flag and target_person is not None:
            # Load Profile if needed
            if loaded_person != target_person:
                try:
                    with open(f"faces/{target_person}.pkl", "rb") as f:
                        target_encoding = pickle.load(f)
                    loaded_person = target_person
                    tracking_state = 2
                    start_sweep()
                except FileNotFoundError:
                    system_status = f"Error: Profile {target_person} not found."
                    tracking_active_flag = False
                    continue

            FRAME_HEIGHT, FRAME_WIDTH = frame.shape[:2]
            CENTER_X, CENTER_Y = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
            DEADZONE_X = int(FRAME_WIDTH * 0.15)
            DEADZONE_Y = int(FRAME_HEIGHT * 0.15)

            # --- Standby or Sweeping ---
            if tracking_state != 1:
                if tracking_state == 2 and sweep_thread is not None and not sweep_thread.is_alive():
                    tracking_state = 0
                    sweep_thread = None
                    system_status = f"Standby: {target_person} not found."
                elif tracking_state == 2:
                    system_status = f"Sweeping for {target_person}..."
                else:
                    system_status = f"Standby: Waiting for {target_person}..."

                with ai_lock:
                    faces = face_app.get(frame)
                    
                for face in faces:
                    sim = np.dot(target_encoding, face.embedding) / (norm(target_encoding) * norm(face.embedding))
                    if sim > 0.45:
                        sweep_cancel.set()
                        try:
                            global_ptz.Stop({'ProfileToken': global_ptz_req.ProfileToken, 'PanTilt': True, 'Zoom': False})
                        except: pass

                        left, top, right, bottom = [int(c) for c in face.bbox]
                        pad = 30
                        bbox = (max(0, left - pad), max(0, top - pad), (right - left) + pad * 2, (bottom - top) + pad * 2)
                        tracker = create_smart_tracker()
                        tracker.init(frame, bbox)
                        tracking_state = 1
                        history.clear()
                        current_vx, current_vy = 0.0, 0.0
                        break

            # --- Locked Tracking ---
            else:
                system_status = f"Tracking: {current_state}"
                success, bbox = tracker.update(frame)

                if success:
                    x, y, w, h = [int(v) for v in bbox]

                    if frame_count % 10 == 0:
                        with analysis_lock:
                            analysis_data = (frame.copy(), (x, y, w, h), list(history))

                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, current_state, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    offset_x = (x + w // 2) - CENTER_X
                    offset_y = (y + h // 2) - CENTER_Y

                    vx, vy = 0.0, 0.0
                    if abs(offset_x) > DEADZONE_X:
                        vx = (0.8 if abs(offset_x) > DEADZONE_X * 2 else 0.2) * (1 if offset_x > 0 else -1)
                    if abs(offset_y) > DEADZONE_Y:
                        vy = (0.8 if abs(offset_y) > DEADZONE_Y * 2 else 0.2) * (-1 if offset_y > 0 else 1)

                    if vx != current_vx or vy != current_vy:
                        send_ptz_command_async(global_ptz, global_ptz_req, vx, vy)
                        current_vx, current_vy = vx, vy
                else:
                    tracking_state = 2
                    send_ptz_command_async(global_ptz, global_ptz_req, 0.0, 0.0)
                    current_vx, current_vy = 0.0, 0.0
                    time.sleep(0.4) 
                    start_sweep()

            labels = {0: "STANDBY", 1: "TRACKING", 2: "SWEEPING"}
            colors = {0: (128, 128, 128), 1: (0, 255, 0), 2: (0, 165, 255)}
            cv2.putText(frame, f"Mode: {labels.get(tracking_state, '')}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors.get(tracking_state, (255, 255, 255)), 2)

        # ==========================================
        # MANUAL / IDLE MODE
        # ==========================================
        else:
            if system_status != "Idle" and "Error" not in system_status:
                system_status = "Idle"
            if tracking_state != 0:
                sweep_cancel.set()
                tracking_state = 0
                loaded_person = None
                send_ptz_command_async(global_ptz, global_ptz_req, 0.0, 0.0)
                current_vx, current_vy = 0.0, 0.0

        with display_lock:
            display_frame = frame.copy()

threading.Thread(target=core_loop, daemon=True).start()

# --- Thread 2: FastAPI Video Streamer ---
def generate_mjpeg():
    while True:
        with display_lock:
            if display_frame is None:
                continue
            frame_to_encode = display_frame.copy()
            
        ret, buffer = cv2.imencode('.jpg', frame_to_encode)
        if not ret: continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

# --- API ENDPOINTS ---

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/state")
def get_state():
    return {"status": system_status}

@app.get("/get_faces")
def get_faces():
    os.makedirs("faces", exist_ok=True)
    files = [f.replace(".pkl", "") for f in os.listdir("faces") if f.endswith(".pkl")]
    return {"faces": files}

@app.get("/toggle_flip")
def api_toggle_flip():
    global flip_video
    flip_video = not flip_video
    return {"flip_video": flip_video}

@app.get("/ptz/{direction}")
def manual_ptz(direction: str):
    global global_ptz, global_ptz_req, tracking_active_flag
    
    # Interrupt tracking sweeps if the user grabs manual control
    if tracking_active_flag:
        tracking_active_flag = False
        sweep_cancel.set()

    vx, vy = 0.0, 0.0
    speed = 0.5
    if direction == "up": vy = speed
    elif direction == "down": vy = -speed
    elif direction == "left": vx = -speed
    elif direction == "right": vx = speed
    
    send_ptz_command_async(global_ptz, global_ptz_req, vx, vy)
    return {"status": f"moving {direction}"}

@app.post("/register/{name}")
def register_person(name: str):
    # Replaces old dlib with ArcFace for instant UI registration
    with display_lock:
        if display_frame is None:
            return {"status": "error", "message": "Camera stream not ready."}
        frame_copy = display_frame.copy()
        
    with ai_lock:
        faces = face_app.get(frame_copy)
    
    if len(faces) == 1:
        encoding = faces[0].embedding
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

# --- FRONTEND (Unchanged from your preferred code) ---
@app.get("/")
def index():
    html_content = """
    <html>
        <head>
            <title>Tapo Advanced Dashboard</title>
            <style>
                body { font-family: Arial; background: #121212; color: white; text-align: center; }
                .video-container { position: relative; display: inline-block; margin-top: 20px;}
                img.stream { max-width: 100%; border: 3px solid #333; border-radius: 10px; }
                .status { font-size: 24px; color: #00ff00; margin-top: 10px; font-weight: bold;}
                input, button, select { padding: 10px; margin: 5px; font-size: 16px; border-radius: 5px; }
                .panel { background: #1e1e1e; padding: 20px; border-radius: 10px; display: inline-block; margin: 10px; vertical-align: top;}
                
                .dpad { display: grid; grid-template-columns: 50px 50px 50px; gap: 5px; justify-content: center; margin-top: 15px;}
                .dpad button { margin: 0; padding: 15px; font-weight: bold; background: #333; color: white; border: none; cursor: pointer;}
                .dpad button:active, .dpad button.active { background: #007bff; }
                .dpad .up { grid-column: 2; grid-row: 1; }
                .dpad .left { grid-column: 1; grid-row: 2; }
                .dpad .stop { grid-column: 2; grid-row: 2; background: #a00; }
                .dpad .right { grid-column: 3; grid-row: 2; }
                .dpad .down { grid-column: 2; grid-row: 3; }
            </style>
            <script>
                window.onload = function() { fetchFaces(); };

                function fetchFaces() {
                    fetch('/get_faces').then(r => r.json()).then(data => {
                        let select = document.getElementById('trackSelect');
                        select.innerHTML = '';
                        data.faces.forEach(face => {
                            let opt = document.createElement('option');
                            opt.value = face;
                            opt.innerHTML = face;
                            select.appendChild(opt);
                        });
                    });
                }

                setInterval(() => {
                    fetch('/state').then(response => response.json()).then(data => {
                        document.getElementById('status').innerText = "Status: " + data.status;
                        
                        // Change color to yellow if searching/scanning/sweeping
                        if(data.status.includes("Sweeping") || data.status.includes("Standby")) {
                            document.getElementById('status').style.color = "yellow";
                        } else {
                            document.getElementById('status').style.color = "#00ff00";
                        }
                    });
                }, 500);
                
                function startTracking() {
                    let name = document.getElementById('trackSelect').value;
                    if(name) fetch('/start_tracking/' + name);
                }
                function stopTracking() { fetch('/stop_tracking'); }
                
                function registerPerson() {
                    let name = document.getElementById('regName').value;
                    if(!name) return alert("Please enter a name first.");
                    fetch('/register/' + name, {method: 'POST'})
                    .then(response => response.json())
                    .then(data => {
                        alert(data.message);
                        fetchFaces(); 
                    });
                }
                
                function toggleFlip() { fetch('/toggle_flip'); }
                function moveCam(dir) { fetch('/ptz/' + dir); }

                let currentKey = null;

                document.addEventListener('keydown', function(event) {
                    if(document.activeElement.tagName === "INPUT") return;
                    const key = event.key.toLowerCase();
                    if (currentKey === key) return;

                    if (['w', 'arrowup'].includes(key)) { currentKey = key; moveCam('up'); document.getElementById('btn-up').classList.add('active'); }
                    else if (['s', 'arrowdown'].includes(key)) { currentKey = key; moveCam('down'); document.getElementById('btn-down').classList.add('active');}
                    else if (['a', 'arrowleft'].includes(key)) { currentKey = key; moveCam('left'); document.getElementById('btn-left').classList.add('active');}
                    else if (['d', 'arrowright'].includes(key)) { currentKey = key; moveCam('right'); document.getElementById('btn-right').classList.add('active');}
                });

                document.addEventListener('keyup', function(event) {
                    if(document.activeElement.tagName === "INPUT") return;
                    const key = event.key.toLowerCase();
                    if (['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(key)) {
                        moveCam('stop');
                        currentKey = null;
                        document.getElementById('btn-up').classList.remove('active');
                        document.getElementById('btn-down').classList.remove('active');
                        document.getElementById('btn-left').classList.remove('active');
                        document.getElementById('btn-right').classList.remove('active');
                    }
                });
            </script>
        </head>
        <body>
            <h1>Tapo PTZ Control Center</h1>
            
            <div class="panel">
                <h3>Track Person</h3>
                <select id="trackSelect" style="width: 200px;"></select>
                <br>
                <button onclick="startTracking()">Start Tracking</button>
                <button onclick="stopTracking()">Stop</button>
            </div>

            <div class="panel">
                <h3>Register Face</h3>
                <input type="text" id="regName" placeholder="Enter new name">
                <br>
                <button onclick="registerPerson()">Capture & Register</button>
            </div>

            <div class="panel">
                <h3>Camera Controls</h3>
                <p style="margin: 0px; font-size: 12px; color: #888;">(Click or use W,A,S,D keys)</p>
                <label style="display: block; margin-top: 10px;">
                    <input type="checkbox" onclick="toggleFlip()"> Invert Video (Upside Down)
                </label>
                <div class="dpad">
                    <button id="btn-up" class="up" onmousedown="moveCam('up')" onmouseup="moveCam('stop')">W</button>
                    <button id="btn-left" class="left" onmousedown="moveCam('left')" onmouseup="moveCam('stop')">A</button>
                    <button class="stop" onclick="moveCam('stop')">🛑</button>
                    <button id="btn-right" class="right" onmousedown="moveCam('right')" onmouseup="moveCam('stop')">D</button>
                    <button id="btn-down" class="down" onmousedown="moveCam('down')" onmouseup="moveCam('stop')">S</button>
                </div>
            </div>

            <div id="status" class="status">Status: Idle</div>
            
            <div class="video-container">
                <img class="stream" src="/video_feed" />
            </div>
        </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)