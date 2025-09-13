import cv2
from ultralytics import YOLO

model = YOLO("helmet.pt")

img = cv2.imread("img_2.png")

# Run detection
results = model(img)

count = 0

for r in results:
    for box in r.boxes:   # iterate over detected boxes
        cls = int(box.cls[0])         # class id
        label = model.names[cls]      # class name
        conf = float(box.conf[0])     # confidence
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # bounding box coords

        if conf > 0.5:
            count += 1
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Put label and confidence
            cv2.putText(img, f"{label}{count}: {conf:.2f}",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

print(f"Total objects detected above 0.5 confidence: {count}")

# Show result
cv2.imshow("Detections", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
