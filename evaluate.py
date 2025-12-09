import os
import cv2
import re
import glob
import time
from detect_plate import detect_plate
# SỬA: Import class TextRecognizer từ file mới
from recognize_text import TextRecognizer

# --- CẤU HÌNH ---
# Hãy đảm bảo đường dẫn này đúng trên máy bạn
TEST_FOLDER = "D:/NhanDangBienSoXe/test_images"


def normalize_text(text):
    """Loại bỏ hết dấu chấm, gạch, khoảng trắng để so sánh công bằng"""
    if text is None: return ""
    # Chỉ giữ lại chữ cái và số, viết hoa hết
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def evaluate_accuracy(folder_path):
    # 1. Kiểm tra thư mục
    if not os.path.exists(folder_path):
        print(f"❌ Thư mục '{folder_path}' không tồn tại!")
        return

    # Lấy danh sách ảnh
    image_files = glob.glob(os.path.join(folder_path, "*.*"))
    image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not image_files:
        print("⚠️ Không tìm thấy ảnh nào trong thư mục test!")
        return

    print(f"🔄 ĐANG KHỞI TẠO MODEL EASYOCR...")
    # --- KHỞI TẠO MODEL 1 LẦN DUY NHẤT ---
    try:
        recognizer = TextRecognizer()
    except Exception as e:
        print(f"❌ Lỗi khởi tạo model: {e}")
        return

    print(f"\n🚀 BẮT ĐẦU KIỂM THỬ TRÊN {len(image_files)} ẢNH...")
    print("=" * 75)
    print(f"{'TÊN FILE (ĐÁP ÁN)':<20} | {'AI ĐỌC ĐƯỢC':<20} | {'KẾT QUẢ'}")
    print("-" * 75)

    total_images = 0
    correct_detect = 0  # Tìm thấy biển
    correct_ocr = 0  # Đọc đúng nội dung

    for img_path in image_files:
        total_images += 1

        # 1. Lấy đáp án thật từ tên file
        file_name = os.path.basename(img_path)
        true_label = os.path.splitext(file_name)[0]  # Bỏ đuôi file
        true_clean = normalize_text(true_label)

        pred_clean = "---"
        status = "MISSING"

        try:
            # Đọc ảnh
            img = cv2.imread(img_path)
            if img is None: continue

            # --- BƯỚC 1: DETECT ---
            plate_crop, _ = detect_plate(img)

            if plate_crop is not None:
                correct_detect += 1

                # --- BƯỚC 2: RECOGNIZE (Dùng hàm mới có retry) ---
                # Hàm trả về (text, conf), ta chỉ cần text
                raw_text, conf = recognizer.recognize_with_retry(plate_crop)

                # Chuẩn hóa để so sánh
                pred_clean = normalize_text(raw_text)

                if pred_clean == true_clean:
                    status = "✅ ĐÚNG"
                    correct_ocr += 1
                else:
                    status = f"❌ SAI ({pred_clean})"
            else:
                status = "⚠️ KHÔNG TÌM THẤY BIỂN"

            print(f"{true_clean:<20} | {pred_clean:<20} | {status}")

        except Exception as e:
            print(f"{true_clean:<20} | ERROR                | Lỗi code: {e}")

    # --- TỔNG KẾT ---
    if total_images > 0:
        detect_acc = (correct_detect / total_images) * 100
        ocr_acc = (correct_ocr / total_images) * 100

        print("\n" + "=" * 40)
        print(" 📊 BÁO CÁO KẾT QUẢ")
        print("=" * 40)
        print(f"Tổng số ảnh test:    {total_images}")
        print(f"1. Tỷ lệ Detect:     {correct_detect}/{total_images} ({detect_acc:.2f}%)")
        print(f"2. Tỷ lệ Đọc đúng:   {correct_ocr}/{total_images} ({ocr_acc:.2f}%)")
        print("=" * 40)


if __name__ == "__main__":
    evaluate_accuracy(TEST_FOLDER)