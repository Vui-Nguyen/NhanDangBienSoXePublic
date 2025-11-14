from ultralytics import YOLO

if __name__ == '__main__':
    chkpt_path = "runs/detect/char_detector/weights/last.pt"

    # 1. Load lại model từ checkpoint
    model = YOLO(chkpt_path)

    print(f"--- ĐANG KHÔI PHỤC QUÁ TRÌNH TRAIN TỪ: {chkpt_path} ---")

    # 2. Lệnh chạy tiếp (Quan trọng nhất là tham số resume=True)
    model.train(resume=True)