from ultralytics import YOLO

model = YOLO("yolov8n-cls.pt")

model.train(
    data="small_fire_dataset",
    epochs=20,
    imgsz=224
)
