from ultralytics import YOLO
import cv2
import requests
import time
import threading
import csv
from datetime import datetime
from collections import deque
import os
import json

# Flask 서버 주소
PI_FLASK_URL = ""

# YOLO 모델 로드 best.pt
model = YOLO(r"")

# 웹캠 열기
cap = cv2.VideoCapture(0)
fps = 30
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 로그 파일 준비
log_file = open("smoking_log.csv", mode='w', newline='')
log_writer = csv.writer(log_file)
log_writer.writerow(["Time", "Frame", "Person_Conf", "Cigarette_Conf", "Smoke_Conf", "Result"])

# 타임라인 기록용
timeline_data = []

# 감지 상태 변수
smoking_detected = False
last_detect_time = 0
DETECTION_TIMEOUT = 1
frame_id = 0

# 저장 관련
frame_buffer = deque(maxlen=150)  # 5초 = 150프레임
is_saving = False
save_start_time = None
video_writer = None

# 저장 폴더 만들기
os.makedirs("clips", exist_ok=True)

def send_alert_to_pi():
    try:
        requests.post(PI_FLASK_URL)
        print("[POST 전송] Raspberry Pi로 경고 요청 완료")
    except Exception as e:
        print("POST 전송 실패:", e)

def trigger_alert():
    global smoking_detected, last_detect_time
    if not smoking_detected:
        print("흡연자 최초 - 경고 전송")
        smoking_detected = True
        threading.Thread(target=send_alert_to_pi, daemon=True).start()
    last_detect_time = time.time()

def led_blink_control():
    while True:
        if smoking_detected:
            try:
                requests.post(PI_FLASK_URL)
            except:
                pass
        time.sleep(1)

# LED 제어 쓰레드 실행
threading.Thread(target=led_blink_control, daemon=True).start()
print("YOLOv8 감지 시작")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # 프레임 버퍼에 저장
    frame_buffer.append(frame.copy())

    results = model.predict(frame, imgsz=640, conf=0.4)[0]
    boxes = results.boxes
    class_names = results.names

    person_conf = 0.0
    cigarette_conf = 0.0
    smoke_conf = 0.0
    detected_classes = []

    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = box.conf[0].item()
        label = class_names[cls_id]
        detected_classes.append(label)

        if label == "person":
            person_conf = max(person_conf, conf)
        elif label == "cigarette":
            cigarette_conf = max(cigarette_conf, conf)
        elif label == "smoke":
            smoke_conf = max(smoke_conf, conf)

    # 흡연 여부 판단
    if (
        ("cigarette" in detected_classes and "person" in detected_classes) or
        ("smoke" in detected_classes and "person" in detected_classes)
    ):
        result = "Smoking Detected"
        trigger_alert()
    else:
        result = "No Smoking"

    # 로그 저장
    log_writer.writerow([
        timestamp, frame_id,
        round(person_conf, 3),
        round(cigarette_conf, 3),
        round(smoke_conf, 3),
        result
    ])

    # 흡연 감지 시작 → 영상 저장 시작
    if result == "Smoking Detected" and not is_saving:
        is_saving = True
        save_start_time = time.time()
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"clips/smoking_{now_str}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))

        print(f"[영상 저장 시작] {filename}")

        # 타임라인 기록
        timeline_data.append({
            "time": now_str.replace("_", " "),
            "frame": frame_id,
            "clip": filename
        })

        # 버퍼 프레임 먼저 저장
        for buffered_frame in frame_buffer:
            video_writer.write(buffered_frame)

    # 저장 중이면 프레임 계속 저장
    if is_saving:
        video_writer.write(frame)

        if time.time() - save_start_time > 5:
            is_saving = False
            video_writer.release()
            print(f"[영상 저장 종료] {filename}")

    # 감지 종료
    if smoking_detected and time.time() - last_detect_time > DETECTION_TIMEOUT:
        print("흡연자 감지 종료 - LED 중단")
        smoking_detected = False

    # 오버레이 텍스트
    annotated = results.plot()
    color = (0, 0, 255) if result == "Smoking Detected" else (0, 255, 0)
    cv2.putText(annotated, result, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("YOLOv8-Smoking Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if video_writer:
    video_writer.release()
log_file.close()

# 타임라인 로그 저장
with open("timeline_log.json", "w") as f:
    json.dump(timeline_data, f, indent=4)

cv2.destroyAllWindows()
