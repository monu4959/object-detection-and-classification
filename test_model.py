from ultralytics import YOLO
from PIL import Image
import os

MODEL_PATH = r'C:\Projects\DL\best_yolo_39obj.pt'  # Update this path
TEST_IMAGE = r'C:\Projects\DL\image2.jpg'  # Your test image
OUTPUT_DIR = r'C:\Projects\DL\detection_results'

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("YOLOv8 Object Detection - 39 Classes")
print("=" * 70)

print(f"\nLoading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

print(f"\nModel info:")
print(f"  Classes: {len(model.names)}")
print(f"  Class names: {list(model.names.values())[:5]}... (showing first 5)")

print(f"\nDetecting objects in: {TEST_IMAGE}")

results = model.predict(
    source=TEST_IMAGE,
    save=True,
    conf=0.1,      # Confidence threshold (25%)
    iou=0.45,       # IoU threshold for NMS
    save_dir=OUTPUT_DIR,
    save_txt=True,  # Save label files
    save_conf=True  # Save confidence in labels
)
print("\n" + "=" * 70)
print("Detection Results:")
print("=" * 70)

for result in results:
    boxes = result.boxes
    
    if len(boxes) == 0:
        print("\n⚠️  No objects detected!")
        print("Try lowering confidence threshold (conf=0.1)")
    else:
        print(f"\n✅ Found {len(boxes)} objects:")
        print("-" * 70)
        
        for idx, box in enumerate(boxes):
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            
            print(f"\nObject {idx + 1}:")
            print(f"  Class:      {class_name} (ID: {class_id})")
            print(f"  Confidence: {confidence:.2%}")
            print(f"  Location:   x={bbox[0]:.0f}, y={bbox[1]:.0f}, w={bbox[2]-bbox[0]:.0f}, h={bbox[3]-bbox[1]:.0f}")

print("\n" + "=" * 70)
print(f"✅ Results saved to: {OUTPUT_DIR}")
print(f"   - Annotated image with bounding boxes")
print(f"   - Label files (.txt)")
print("=" * 70)

# Show where annotated image is saved
annotated_path = os.path.join(OUTPUT_DIR, os.path.basename(TEST_IMAGE))
print(f"\nOpen this file to see detections: {annotated_path}")