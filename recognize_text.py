import cv2
import numpy as np
from ultralytics import YOLO
import re

# --- CẤU HÌNH ---
CHAR_MODEL_PATH = "runs/detect/char_detector/weights/best.pt"

MAP_CHAR_TO_NUM = {
    'O': '0', 'D': '0', 'Q': '0', 'U': '0',
    'I': '1', 'L': '1', 'J': '1', 'T': '1', 'Y': '1',
    'Z': '2',
    'A': '4', 'N': '4',
    'S': '5', 'F': '5',
    'G': '6', 'C': '6',
    'B': '8', 'H': '8', 'K': '8',
    'q': '9'
}

MAP_NUM_TO_CHAR = {
    '0': 'D', '1': 'L', '2': 'Z', '4': 'A',
    '5': 'S', '6': 'G', '7': 'T', '8': 'B'
}

try:
    model = YOLO(CHAR_MODEL_PATH)
    print("✅ Recognize Model Loaded.")
except:
    model = None


def preprocess_image(img):
    try:
        img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    except:
        return img


def clean_overlapping_boxes(boxes, iou_threshold=0.45):
    """
    Lọc trùng mạnh hơn (iou 0.80) vì ta gộp 2 lần detect
    """

    # Sắp xếp theo conf giảm dần
    boxes.sort(key=lambda x: x[4], reverse=True)

    keep = []
    while boxes:
        current = boxes.pop(0)
        keep.append(current)
        rest = []
        cx1, cy1, cx2, cy2 = current[:4]
        area_c = (cx2 - cx1) * (cy2 - cy1)

        for box in boxes:
            bx1, by1, bx2, by2 = box[:4]
            area_b = (bx2 - bx1) * (by2 - by1)

            xx1, yy1 = max(cx1, bx1), max(cy1, by1)
            xx2, yy2 = min(cx2, bx2), min(cy2, by2)
            w, h = max(0, xx2 - xx1), max(0, yy2 - yy1)
            inter = w * h

            # Nếu trùng > 80% -> coi là 1 ký tự (do quét 2 lần nên sẽ có nhiều box trùng)
            if inter > 0 and (inter / min(area_c, area_b) > iou_threshold):
                continue
            rest.append(box)
        boxes = rest
    return keep


def sort_chars_robust(boxes, img_w, img_h):
    if not boxes: return []
    for b in boxes:
        b.append((b[0] + b[2]) / 2)
        b.append((b[1] + b[3]) / 2)

    plate_ratio = img_w / img_h
    if plate_ratio < 2.8:
        heights = [b[3] - b[1] for b in boxes]
        avg_h = sum(heights) / len(heights)
        boxes.sort(key=lambda x: x[7])
        max_gap = 0
        split_idx = 0
        for i in range(1, len(boxes)):
            gap = boxes[i][7] - boxes[i - 1][7]
            if gap > avg_h * 0.45:
                if gap > max_gap:
                    max_gap = gap
                    split_idx = i
        if split_idx > 0:
            line1 = boxes[:split_idx]
            line2 = boxes[split_idx:]
            line1.sort(key=lambda x: x[6])
            line2.sort(key=lambda x: x[6])
            return line1 + line2
        return sorted(boxes, key=lambda x: x[6])
    return sorted(boxes, key=lambda x: x[6])


# --- HÀM SỬA LỖI RÁC (CẬP NHẬT MỚI) ---
def fix_ghost_characters(text):
    """
    Hàm chuyên trị lỗi thừa ký tự.
    Chỉ sửa chuỗi kết quả cuối cùng, không can thiệp vào Model hay Logic cắt.
    """
    original = text

    # 1. TRỊ LỖI THỪA SỐ 1 (Lỗi 51C102... -> 51C02...)
    # Tìm: [Chữ cái A-K] + [Số 1] + [Số bất kỳ]
    # Thay bằng: [Chữ cái] + [Số bất kỳ] (Vứt số 1 ở giữa đi)
    text = re.sub(r'([A-K])1([0-9])', r'\1\2', text)

    # 2. TRỊ LỖI RÁC Ở ĐẦU (Lỗi A51..., U60...)
    # Nếu chuỗi dài > 8 ký tự (biển chuẩn chỉ 8-9)
    # VÀ Ký tự đầu KHÔNG PHẢI SỐ (là rác A, U, R...)
    # VÀ Ký tự thứ 2 LÀ SỐ (đây mới là bắt đầu mã tỉnh)
    if len(text) > 8 and not text[0].isdigit() and text[1].isdigit():
        text = text[1:]  # Cắt bỏ ký tự đầu

    # 3. TRỊ LỖI RÁC Ở ĐUỐI (Lỗi ...99G, ...81I)
    # Nếu chuỗi vẫn dài > 9 ký tự (quá dài so với quy định)
    # VÀ Ký tự cuối cùng KHÔNG PHẢI SỐ
    if len(text) > 9 and not text[-1].isdigit():
        text = text[:-1]  # Cắt bỏ ký tự cuối

    # In ra để bạn thấy nó đã sửa cái gì
    if text != original:
        print(f"✨ Đã Fix rác: {original} -> {text}")

    return text


def apply_heuristics(text):
    if len(text) > 8:
        if text[0] in ['D', '0', '.', '-', 'G']:
            if len(text) > 1 and text[1].isdigit(): text = text[1:]

    chars = list(text)
    new_chars = []
    for i, c in enumerate(chars):
        if i < 2:
            val = MAP_CHAR_TO_NUM.get(c, c)
            if c in ['C', 'G']: val = '6'
            if c in ['S', 'F']: val = '5'
            new_chars.append(val)
        elif i == 2:
            if c == '6':
                new_chars.append('G')
            elif c == '5':
                new_chars.append('S')
            elif c == '4':
                new_chars.append('A')
            elif c.isdigit():
                new_chars.append(MAP_NUM_TO_CHAR.get(c, c))
            else:
                new_chars.append(c)
        elif i > 2:
            val = MAP_CHAR_TO_NUM.get(c, c)
            if c in ['C', 'G']: val = '6'
            if c in ['S', 'F']: val = '5'
            if c == 'Q': val = '9'
            new_chars.append(val)
    return "".join(new_chars)


def format_plate(text):
    clean = re.sub(r'[^A-Z0-9]', '', text.upper())
    l = len(clean)
    if l == 8: return f"{clean[:3]}-{clean[3:]}"
    if l == 9: return f"{clean[:3]}-{clean[3:6]}.{clean[6:]}"
    return clean


def recognize_plate_text(image_np):
    if image_np is None: return "ERROR"

    # 1. Upscale ảnh lên chuẩn 128px
    h, w = image_np.shape[:2]
    scale = 128 / h
    image_np = cv2.resize(image_np, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # --- CHIẾN THUẬT: QUÉT 2 LẦN (GỐC + ĐEN TRẮNG ĐẢO NGƯỢC) ---

    # Lần 1: Quét ảnh gốc (Dành cho biển trắng/vàng)
    results1 = model(image_np, conf=0.15, iou=0.5, verbose=False, augment=True)
    boxes1 = results1[0].boxes.data.cpu().numpy().tolist()

    # Lần 2: Quét ảnh Xám Đảo Ngược (Dành riêng cho biển Đỏ/Xanh/Quân sự)
    # Bước này biến biển Đỏ thành "Nền xám nhạt - Chữ đen" -> Model cực dễ đọc
    img_gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    img_inv = cv2.bitwise_not(img_gray)  # Đảo trắng thành đen, đen thành trắng
    img_inv_3c = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)  # Giả lập lại 3 kênh màu cho YOLO

    results2 = model(img_inv_3c, conf=0.1, iou=0.5, verbose=False, augment=True)
    boxes2 = results2[0].boxes.data.cpu().numpy().tolist()

    # 3. Gộp kết quả 2 lần quét
    all_boxes = boxes1 + boxes2

    if not all_boxes: return "UNKNOWN"

    # 4. Lọc trùng và Sắp xếp
    boxes = clean_overlapping_boxes(all_boxes)
    sorted_boxes = sort_chars_robust(boxes, w, h)

    raw_text = ""
    for box in sorted_boxes:
        cls_id = int(box[5])
        char = model.names[cls_id]
        if char not in ['-', '.']:
            raw_text += char

    print(f"👉 Raw Detect (Gray-Invert): {raw_text}")
    fixed_text = apply_heuristics(raw_text)
    return format_plate(fixed_text)