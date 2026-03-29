import cv2
import threading
import time
from ultralytics import YOLO

RTSP_URL = "rtsp://tapoc230:tapoc230@192.168.138.233:554/stream1"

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

def main():
    model = YOLO("../yolov8n.pt")
    cap = VideoStream(RTSP_URL)
    time.sleep(1.0)

    while True:
        frame = cap.read()
        if frame is None:
            continue

        results = model(frame, conf=0.5, verbose=False)

        person_count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == 0:
                    person_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    y_text = max(y1 - 10, 20)
                    cv2.putText(frame, f"Person {person_count}", (x1, y_text),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        text = f"Total Persons: {person_count}"
        (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 3)
        x = frame.shape[1] - text_width - 20
        y = 40
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        display_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        cv2.imshow("Person Detection", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
