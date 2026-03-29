import cv2
import face_recognition
import pickle
import os
import threading
import time

RTSP = "rtsp://tapoc230:tapoc230@192.168.138.233:554/stream1"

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

def register_person(name):
    cap = VideoStream(RTSP)
    time.sleep(1.0)

    print("Look at the camera... Press 's' to save face or 'q' to quit.")

    while True:
        frame = cap.read()
        if frame is None:
            continue

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
       
        faces = face_recognition.face_locations(rgb_small)

        for (top, right, bottom, left) in faces:
            top, right, bottom, left = top * 4, right * 4, bottom * 4, left * 4
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        display_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        cv2.imshow("Register Face", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            if len(faces) == 1:
                rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                full_faces = face_recognition.face_locations(rgb_full)
               
                if len(full_faces) == 1:
                    encoding = face_recognition.face_encodings(rgb_full, full_faces)[0]
                    os.makedirs("faces", exist_ok=True)
                    with open(f"faces/{name}.pkl", "wb") as f:
                        pickle.dump(encoding, f)
                    print(f"{name} registered successfully!")
                    break
            else:
                print("Ensure exactly one face is visible.")
        elif key == ord('q'):
            break

    cap.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    person_name = input("Enter name to register: ")
    register_person(person_name)
