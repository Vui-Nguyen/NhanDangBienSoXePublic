from ultralytics import YOLO

if __name__ == '__main__':
    # Tạo model YOLOv8 nhỏ
    model = YOLO("yolov8n.pt")

    # Train
    model.train(
        data="D:/BienSo/dataset/dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        name="plate_detector",
        device=0
    )