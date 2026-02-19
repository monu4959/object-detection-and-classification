from ultralytics import YOLO

print("=" * 60)
print("YOLOv8 Training - 39 Object Classes")
print("=" * 60)

# Load pretrained model
print("\nLoading YOLOv8m model...")
model = YOLO('yolov8m.pt')  # Medium model for 39 classes

# Train
print("\nStarting training...")
results = model.train(
    data=r'C:\Projects\DL\yolo_dataset_39classes\data.yaml',
    epochs=150,
    imgsz=640,
    batch=16,
    name='39_object_detection',
    patience=30,
    save=True,
    plots=True,
    device=0,  # Use GPU (use 'cpu' if no GPU)
    workers=8,
    optimizer='AdamW',
    verbose=True
)

print("\n" + "=" * 60)
print("✅ Training complete!")
print("=" * 60)
print(f"\nModel saved to: runs/detect/39_object_detection/weights/best.pt")
print("\nNext: Run the test script to detect objects in images")
print("=" * 60)

# Validate
print("\nRunning validation...")
metrics = model.val()

print(f"\nmAP50: {metrics.box.map50:.3f}")
print(f"mAP50-95: {metrics.box.map:.3f}")