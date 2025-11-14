from ultralytics import YOLO


def main():
    model = YOLO("yolov8m.pt")
    model.train(
        data="D:/BienSo/dataset_new/data.yaml",

        # Số lượng epoch: Với nhiệm vụ phát hiện biển số, 50 là đủ để model học rất tốt
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        name="plate_detector",
        exist_ok=True,
        patience=10,
        verbose=True
    )
if __name__ == '__main__':
    # Bắt buộc phải có dòng này để chạy đa tiến trình trên Windows
    main()