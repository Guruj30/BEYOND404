from ultralytics import YOLO
import cv2

# Load pretrained YOLOv8 model (already cached from earlier — no big download needed)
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
        break

    results = model(frame, classes=TARGET_CLASSES, verbose=False)
    annotated = results[0].plot()

    alert_triggered = False
    if results[0].boxes is not None:
        for cls_id in results[0].boxes.cls.cpu().numpy().astype(int):
            label = model.names[cls_id]
            if label in DANGEROUS_ANIMALS:
                alert_triggered = True
                print(f"[ALERT] Dangerous animal detected: {label}")

    if alert_triggered:
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 50), (0, 0, 255), -1)
        cv2.putText(annotated, "ALERT: DANGEROUS ANIMAL DETECTED",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Wildlife Detection - Border Surveillance", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()