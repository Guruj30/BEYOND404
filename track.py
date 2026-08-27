from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
TARGET_CLASSES = [0, 2, 3, 5, 7, 15, 16, 17, 18, 19, 20, 21, 22, 23]
#TARGET_CLASSES = [0, 2, 3, 5, 7, 15, 16, 17, 18, 19]

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # persist=True tells ByteTrack to remember IDs across frames
    results = model.track(frame, classes=TARGET_CLASSES, persist=True,
                           tracker="bytetrack.yaml", verbose=False)

    annotated_frame = results[0].plot()  # now boxes include tracking IDs

    cv2.imshow("YOLO + ByteTrack - Person / Vehicle / Animal", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()