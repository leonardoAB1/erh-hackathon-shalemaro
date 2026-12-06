# .venv/bin/python test_yolo.py weights/inspection.pt 0
# .venv/bin/python test_yolo.py weights/wrist.pt 1
# .venv/bin/python test_yolo.py weights/top.pt 2

import sys

from ultralytics import YOLO
import cv2

model = YOLO(sys.argv[1])    # load once
cap = cv2.VideoCapture(int(sys.argv[2]))                # inspection camera

# model = YOLO("weights/inspection.pt")    # load once
# cap = cv2.VideoCapture(0)                # inspection camera

while True:
    ok, frame = cap.read()
    if not ok: break
    r = model(frame, conf=0.25, max_det=1, verbose=False)[0]
    if len(r.boxes):
        x1, y1, x2, y2 = map(int, r.boxes.xyxy[0])
        crop = frame[y1:y2, x1:x2]       # this goes to the anomaly model
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imshow("inspection", frame)
    if cv2.waitKey(1) == ord("q"): break