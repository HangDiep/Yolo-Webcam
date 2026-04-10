import cv2
import time
import os
import numpy as np
from ultralytics import YOLO

# ====== CẤU HÌNH ======
MODEL_PATH = r"D:\python\yolo\best.pt"   # đường dẫn model YOLO face
SAVE_DIR = r"D:\python\yolo\image"
CONF_THRES = 0.4
SAVE_INTERVAL = 1.5      # giây giữa các lần lưu ảnh

os.makedirs(SAVE_DIR, exist_ok=True)

# ====== LOAD MODEL ======
model = YOLO(MODEL_PATH)


# ====== MỞ WEBCAM ======
cap = cv2.VideoCapture(0)       
last_save_time = 0

print("Nhấn Q để thoát")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONF_THRES, verbose=False)
    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:
        frame_processed = frame.copy()

        # ---- XOÁ (CHE) VÙNG MẶT ----
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Blur mặt
            face_region = frame_processed[y1:y2, x1:x2]
            if face_region.size > 0:
                face_region = cv2.GaussianBlur(face_region, (51, 51), 0)
                frame_processed[y1:y2, x1:x2] = face_region

            # Vẽ khung (tuỳ chọn)
            cv2.rectangle(frame_processed, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # ---- LƯU ẢNH ----
        current_time = time.time()
        if current_time - last_save_time > SAVE_INTERVAL:
            filename = f"{SAVE_DIR}/img_{int(current_time)}.jpg"
            cv2.imwrite(filename, frame_processed)
            print("Đã lưu:", filename)
            last_save_time = current_time

        cv2.imshow("Face Removed - Saved", frame_processed)

    else:
        cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()