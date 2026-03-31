import cv2
import pickle
import os
import threading
import time
import warnings
from insightface.app import FaceAnalysis

warnings.filterwarnings("ignore")

# --- LATENCY FIX: FFMPEG NO-BUFFER FLAGS ---
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay"

class VideoStream:
    """Ultra-Low Latency Video capture that skips the internal software queue."""
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        threading.Thread(target=self.update, args=(), daemon=True).start()

    def update(self):
        while not self.stopped:
            # Grab frames directly off the network card instantly
            self.stream.grab()
            self.ret, self.frame = self.stream.retrieve()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

# --- MEMORY FIX: Load only necessary modules ---
app = FaceAnalysis(
    name='buffalo_l', 
    allowed_modules=['detection', 'recognition'], 
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
app.prepare(ctx_id=0, det_size=(640, 640))

RTSP = "rtsp://tapoc230:tapoc230@192.168.138.233:554/stream1"

def register_person(name):
    print(f"\nBooting up ultra-low latency camera for {name}...")
    vs = VideoStream(RTSP)
    time.sleep(1.0) # Warm up the network stream

    print("Look at the camera... Press 's' to save face or 'q' to quit.")

    while True:
        raw_frame = vs.read()
        if raw_frame is None: continue

        # Shrink the frame slightly for faster real-time display
        frame = cv2.resize(raw_frame, (960, 540))

        # Get faces from the frame
        faces = app.get(frame)

        # Draw bounding boxes
        for face in faces:
            bbox = face.bbox.astype(int)
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

        cv2.imshow("Zero-Latency ArcFace Registration", frame)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            if len(faces) == 1:
                # Extract the 512-D ArcFace embedding
                encoding = faces[0].embedding
                
                os.makedirs("faces", exist_ok=True)
                with open(f"faces/{name}.pkl", "wb") as f:
                    pickle.dump(encoding, f)
                    
                print(f"\nSUCCESS: {name} registered successfully!")
                break
            else:
                print(f"Error: Found {len(faces)} faces. Ensure exactly ONE face is visible.")
        
        elif key == ord('q'):
            break

    vs.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    register_person(input("Enter name to register: "))

