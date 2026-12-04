import cv2
import os
import time
from datetime import datetime
from ultralytics import YOLO

# --- Configuration ---
MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "models/fire_n.pt")
EVENT_STORAGE_DIR = os.getenv("EVENT_STORAGE_DIR", "results")
SMOKE_HIGH_RISK_THRESHOLD = 0.45
CONF_THRESHOLD = 0.15
COOLDOWN_SECONDS = 2.0

os.makedirs(EVENT_STORAGE_DIR, exist_ok=True)

# --- Load Model ---
model = YOLO(MODEL_PATH)
model_names = model.names
ID_FIRE = next((k for k, v in model_names.items() if "fire" in v.lower()), 0)
ID_SMOKE = next((k for k, v in model_names.items() if "smoke" in v.lower()), 1)
print(f"Model loaded ({os.path.basename(MODEL_PATH)}) -> Fire ID: {ID_FIRE}, Smoke ID: {ID_SMOKE}")

# --- Initialize Camera ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    raise RuntimeError("Failed to open camera device 0.")

frame_count = 0
start_time = time.time()
last_save_time = 0.0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        frame_count += 1
        results = model.predict(frame, verbose=False, conf=CONF_THRESHOLD, device=0)

        has_fire = False
        smoke_confidences = []

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == ID_FIRE:
                has_fire = True
            elif cls_id == ID_SMOKE:
                smoke_confidences.append(conf)

        # Hazard classification priority
        current_status = "NO_HAZARD"
        if has_fire:
            current_status = "FIRE_AND_SMOKE" if smoke_confidences else "FIRE_ONLY"
        elif smoke_confidences:
            current_status = "HIGH_RISK_SMOKE" if max(smoke_confidences) > SMOKE_HIGH_RISK_THRESHOLD else "LOW_RISK_SMOKE"

        # Save annotated frame on hazard detection with cooldown
        if current_status != "NO_HAZARD" and (time.time() - last_save_time > COOLDOWN_SECONDS):
            annotated_frame = results[0].plot()
            cv2.putText(annotated_frame, f"ALERT: {current_status}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{current_status}_{timestamp}.jpg"
            cv2.imwrite(os.path.join(EVENT_STORAGE_DIR, filename), annotated_frame)
            print(f"[EVENT] Saved {filename}")
            last_save_time = time.time()

        if frame_count % 30 == 0:
            fps = frame_count / (time.time() - start_time)
            smoke_info = f"(Max Smoke: {max(smoke_confidences):.2f})" if smoke_confidences else ""
            print(f"[Running] Status: {current_status} {smoke_info} | FPS: {fps:.1f}")

except KeyboardInterrupt:
    print("Stopping inference loop...")
finally:
    cap.release()
