from ultralytics import YOLO
import cv2

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# COCO class IDs:
# 0 = person
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck --> vehicles
# 15 = cat, 16 = dog, 17 = horse, 18 = sheep, 19 = cow,
# 20 = elephant, 21 = bear, 22 = zebra, 23 = giraffe --> animals
TARGET_CLASSES = [0, 2, 3, 5, 7, 15, 16, 17, 18, 19, 20, 21, 22, 23]

# Which detected labels should trigger a red alert
DANGEROUS_ANIMALS = {"elephant", "bear"}

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # SINGLE call: detection + tracking combined
    results = model.track(frame, classes=TARGET_CLASSES, persist=True,
                           tracker="bytetrack.yaml", verbose=False)

    # draws boxes + labels + tracking IDs automatically
    annotated = results[0].plot()

    # ---- check for dangerous animals among tracked detections ----
    alert_triggered = False
    alert_objects = []

    if results[0].boxes is not None and results[0].boxes.id is not None:
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for cls_id, track_id in zip(class_ids, track_ids):
            label = model.names[cls_id]
            if label in DANGEROUS_ANIMALS:
                alert_triggered = True
                alert_objects.append(f"{label} #{track_id}")

    # ---- draw alert banner only if dangerous animal detected ----
    if alert_triggered:
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 50), (0, 0, 255), -1)
        cv2.putText(annotated, f"ALERT: {', '.join(alert_objects)} DETECTED",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        print(f"[ALERT] Dangerous animal tracked: {', '.join(alert_objects)}")

    cv2.imshow("Border Surveillance - Detection + Tracking + Alert", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()