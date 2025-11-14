import cv2
import numpy as np
from ultralytics import YOLO

# --- CẤU HÌNH ---
MODEL_PATH = "runs/detect/plate_detector/weights/best.pt"
IMG_SIZE = 640
CONF_THRESHOLD = 0.25

try:
    model = YOLO(MODEL_PATH)
    print(f"✅ Detect Model Loaded: {MODEL_PATH}")
except Exception as e:
    print(f"❌ Lỗi tải YOLO Detect: {e}")
    model = None


def detect_plate(image_path_or_np):
    if model is None: return None, None

    if isinstance(image_path_or_np, str):
        img = cv2.imread(image_path_or_np)
    elif isinstance(image_path_or_np, np.ndarray):
        img = image_path_or_np
    else:
        return None, None

    if img is None: return None, None
    img_h, img_w = img.shape[:2]

    results = model(img, imgsz=IMG_SIZE, conf=CONF_THRESHOLD, verbose=False, agnostic_nms=True)

    best_score = 0
    best_crop = None
    best_box = None

    for r in results:
        boxes = r.boxes.data.cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2, conf, cls = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w = x2 - x1
            h = y2 - y1
            if w < 20 or h < 10: continue

            aspect_ratio = w / h

            # --- LOGIC 3 TRƯỜNG HỢP (THÔNG MINH) ---

            # CASE 1: BIỂN VUÔNG CHUẨN (Đã bắt trọn vẹn)
            if aspect_ratio < 2.5:
                padding_x = 0.08
                padding_y = 0.10
                pad_top_bias = 1.0  # Cân bằng

            # CASE 2: BIỂN VUÔNG BỊ MẤT DÒNG TRÊN (Ratio lỡ cỡ 2.5 - 4.0)
            # Đây là trường hợp xe bán tải: Khung bao quanh '501.38'
            elif aspect_ratio < 4.0:
                # SIẾT CHẶT CHIỀU NGANG: Để loại bỏ viền đen bên trái (nguyên nhân ra số 1 ảo)
                padding_x = 0.04

                # MỞ RỘNG CHIỀU DỌC MẠNH: Để với lên lấy dòng '29H'
                padding_y = 0.60
                pad_top_bias = 2.0

                # CASE 3: BIỂN DÀI THẬT (Ratio >= 4.0)
            else:
                # Mở rộng ngang để không mất số đầu/cuối
                padding_x = 0.12
                # Mở rộng dọc vừa phải
                padding_y = 0.20
                pad_top_bias = 1.0

            # Tính toán tọa độ
            pad_w = int(w * padding_x)
            pad_h = int(h * padding_y)

            nx1 = max(0, x1 - pad_w)
            nx2 = min(img_w, x2 + pad_w)
            ny1 = max(0, y1 - int(pad_h * pad_top_bias))
            ny2 = min(img_h, y2 + pad_h)

            area = (nx2 - nx1) * (ny2 - ny1)
            score = area * conf

            if score > best_score:
                best_score = score
                best_crop = img[ny1:ny2, nx1:nx2]
                best_box = (nx1, ny1, nx2, ny2)

    if best_crop is not None and best_crop.size > 0:
        return best_crop, best_box
    return None, None