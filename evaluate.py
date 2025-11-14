import os
import cv2
import re
import glob
from detect_plate import detect_plate
from recognize_text import recognize_plate_text

# --- CẤU HÌNH ---
TEST_FOLDER = "D:/BienSo/test_images"  # <--- Sửa lại đường dẫn đến thư mục ảnh test của bạn


def normalize_text(text):
    """Loại bỏ hết dấu chấm, gạch, khoảng trắng để so sánh công bằng"""
    if text is None: return ""
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def evaluate_accuracy(folder_path):
    # Lấy danh sách tất cả file ảnh
    image_files = glob.glob(os.path.join(folder_path, "*.*"))
    image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(" Không tìm thấy ảnh nào trong thư mục test!")
        return

    print(f" BẮT ĐẦU KIỂM THỬ TRÊN {len(image_files)} ẢNH...\n")

    total_images = 0
    correct_detect = 0  # Đếm số lần tìm thấy biển
    correct_ocr = 0  # Đếm số lần đọc đúng từng ký tự

    print(f"{'TÊN FILE (GỐC)':<20} | {'AI ĐỌC ĐƯỢC':<20} | {'KẾT QUẢ'}")
    print("-" * 60)

    for img_path in image_files:
        total_images += 1

        # 1. Lấy đáp án thật từ tên file (Ground Truth)
        file_name = os.path.basename(img_path)
        true_label = os.path.splitext(file_name)[0]  # Bỏ đuôi .jpg
        true_clean = normalize_text(true_label)  # 51G-123.45 -> 51G12345

        # 2. Chạy AI
        try:
            # Đọc ảnh
            img = cv2.imread(img_path)
            if img is None: continue

            # Detect
            plate_crop, _ = detect_plate(img)

            detected_clean = ""
            status = " MISSING"  # Không tìm thấy biển

            if plate_crop is not None:
                correct_detect += 1

                # Recognize
                pred_text = recognize_plate_text(plate_crop)
                pred_clean = normalize_text(pred_text)  # 51G-123.45 -> 51G12345

                if pred_clean == true_clean:
                    status = " ĐÚNG"
                    correct_ocr += 1
                else:
                    # Nếu sai, in ra để biết sai ở đâu
                    status = f" SAI ({pred_clean})"

            print(f"{true_clean:<20} | {pred_clean if plate_crop is not None else '---':<20} | {status}")

        except Exception as e:
            print(f"{true_clean:<20} | ERROR | Lỗi code: {e}")

    # --- TỔNG KẾT ---
    if total_images > 0:
        detect_acc = (correct_detect / total_images) * 100
        ocr_acc = (correct_ocr / total_images) * 100

        print("\n" + "=" * 40)
        print(" BÁO CÁO KẾT QUẢ KIỂM THỬ")
        print("=" * 40)
        print(f"Tổng số ảnh test:    {total_images}")
        print(f"1. Khả năng tìm biển: {correct_detect}/{total_images} ({detect_acc:.2f}%)")
        print(f"2. Khả năng đọc đúng: {correct_ocr}/{total_images} ({ocr_acc:.2f}%)")
        print("=" * 40)

if __name__ == "__main__":
    TEST_FOLDER = "D:/BienSo/test_images"
    evaluate_accuracy(TEST_FOLDER)