from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8m.pt")

    # 2. Bắt đầu Train
    model.train(
        data="D:/BienSo/dataset_chars/data.yaml",

        epochs=100,  # Chạy 50 epoch (Nếu có thời gian hãy để 100)
        imgsz=640,
        batch=8,
        device=0,  # Chạy bằng GPU
        name="char_detector",
        exist_ok=True,
        patience=15,  # Dừng sớm nếu 15 epoch không tiến bộ
        verbose=True
    )
