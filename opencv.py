from ultralytics import YOLO
import cv2

model = YOLO(r"") #best.pt 경로

cap = cv2.VideoCapture(r"") #영상 경로

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, show=True, conf=0.5)

    # Q 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()