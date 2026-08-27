from ultralytics import YOLO
import cv2

# Load pretrained YOLOv8 model (auto-downloads first time, ~6MB)
model = YOLO("yolov8n.pt")

# COCO class IDs we care about:
# 0 = person
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck  --> vehicles
# 15 = cat, 16 = dog, 17 = horse, 18 = sheep, 19 = cow  --> animals (add more if needed)
TARGET_CLASSES = [0, 2, 3, 5, 7, 15, 16, 17, 18, 19]

cap = cv2.VideoCapture(0)  # 0 = default webcam

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # run detection, filtered to only our target classes
    results = model(frame, classes=TARGET_CLASSES, verbose=False)

    # results[0].plot() draws boxes + labels automatically
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Detection - Person / Vehicle / Animal", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()