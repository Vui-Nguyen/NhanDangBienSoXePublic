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

    # Detect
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

            # Bỏ qua box quá nhỏ (nhiễu)
            if w < 20 or h < 10: continue

            # --- SỬA ĐỔI QUAN TRỌNG: LOGIC PADDING ĐƠN GIẢN HÓA ---
            # Thay vì mở rộng quá lớn, ta chỉ mở rộng rất nhẹ (khoảng 5-10%)
            # để đảm bảo không cắt mất viền chữ, nhưng không lấy dư logo xe.

            padding_x = 0.05  # Mở rộng ngang 5%
            padding_y = 0.05  # Mở rộng dọc 5% (Code cũ là 60% -> QUÁ LỚN)

            # Tính toán tọa độ mới
            pad_w = int(w * padding_x)
            pad_h = int(h * padding_y)

            # Mở rộng đều các phía (Bỏ bias lệch trên)
            nx1 = max(0, x1 - pad_w)
            nx2 = min(img_w, x2 + pad_w)
            ny1 = max(0, y1 - pad_h)  # Lấy lên trên một chút xíu thôi
            ny2 = min(img_h, y2 + pad_h)  # Lấy xuống dưới một chút xíu

            area = (nx2 - nx1) * (ny2 - ny1)
            score = area * conf  # Ưu tiên box to và độ tin cậy cao

            if score > best_score:
                best_score = score
                # Cắt ảnh (Crop)
                best_crop = img[ny1:ny2, nx1:nx2]
                best_box = (nx1, ny1, nx2, ny2)

    if best_crop is not None and best_crop.size > 0:
        return best_crop, best_box
    return None, None