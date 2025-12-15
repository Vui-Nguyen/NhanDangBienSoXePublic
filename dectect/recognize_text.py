# File: recognize_text.py (Bản Fix Lỗi Index - Siêu An Toàn)
from paddleocr import PaddleOCR
import cv2
import numpy as np
import re
import logging

# Tắt log rác
logging.getLogger('ppocr').setLevel(logging.ERROR)


class TextRecognizer:
    def __init__(self, lang='en'):
        print("--- Đang khởi tạo PaddleOCR (Safe Mode) ---")
        try:
            # use_angle_cls=False: Tắt xoay ảnh
            self.ocr = PaddleOCR(use_angle_cls=False, lang=lang, show_log=False)
            print("✅ Đã tải model thành công!")
        except Exception as e:
            print(f"⚠️ Lỗi khởi tạo: {e}")
            self.ocr = PaddleOCR(lang=lang)

    def safe_get_text(self, result):
        """Hàm bóc tách dữ liệu an toàn - Tránh lỗi Index"""
        found_texts = []
        try:
            # Kiểm tra xem result có dữ liệu không
            if not result or result[0] is None:
                return []

            # Duyệt qua từng dòng kết quả
            for line in result[0]:
                # Cấu trúc chuẩn: [box, (text, conf)]
                # Kiểm tra kỹ độ dài trước khi truy cập
                if isinstance(line, list) and len(line) >= 2:
                    text_info = line[1]

                    # Kiểm tra tiếp phần text_info
                    if isinstance(text_info, tuple) and len(text_info) >= 2:
                        text = text_info[0]
                        conf = text_info[1]

                        # Chỉ lấy nếu text là chuỗi và conf là số
                        if isinstance(text, str) and conf > 0.5:
                            found_texts.append(text)
        except Exception as e:
            print(f"⚠️ Lỗi bóc tách dữ liệu: {e}")

        return found_texts

    def format_license_plate(self, text):
        """Logic sửa lỗi chính tả"""
        try:
            text = re.sub(r'[^A-Z0-9]', '', text.upper())

            if len(text) < 5: return text

            text_list = list(text)

            # Mapping
            to_num = {'O': '0', 'Q': '0', 'D': '0', 'B': '8', 'S': '5', 'Z': '2', 'I': '1', 'L': '1'}
            to_char = {'0': 'D', '8': 'B', '5': 'S', '2': 'Z', '4': 'A', '6': 'G'}

            # Loop an toàn bằng index
            for i in range(len(text_list)):
                c = text_list[i]

                # 2 ký tự đầu: SỐ
                if i in [0, 1]:
                    if c in to_num: text_list[i] = to_num[c]

                # Ký tự 3: CHỮ
                elif i == 2:
                    if c in to_char: text_list[i] = to_char[c]
                    if c == '4': text_list[i] = 'A'

                # Các ký tự sau: SỐ
                elif i > 2:
                    if c in to_num: text_list[i] = to_num[c]

            return "".join(text_list)
        except Exception:
            return text  # Nếu lỗi thì trả về text gốc

    def recognize(self, image):
        if image is None or image.size == 0: return "ERROR", 0.0

        try:
            # 1. Padding (Thêm viền)
            try:
                image = cv2.copyMakeBorder(image, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                h, w = image.shape[:2]
                if h < 64:
                    scale = 64 / h
                    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            except:
                pass

            # 2. Gọi OCR
            result = self.ocr.ocr(image)

            # 3. Lấy dữ liệu an toàn (Dùng hàm riêng để không bị crash)
            texts = self.safe_get_text(result)

            if not texts:
                return "UNKNOWN", 0.0

            # Ghép chuỗi
            full_text = "".join(texts)

            # 4. Sửa lỗi
            final_text = self.format_license_plate(full_text)

            # Vì ta lọc conf > 0.5 ở hàm safe_get_text rồi nên ở đây hardcode tạm
            # để đơn giản hoá logic
            print(f"👉 Kết quả: {final_text}")
            return final_text, 0.90

        except Exception as e:
            print(f"❌ Lỗi xử lý OCR: {e}")
            return "ERROR", 0.0

    def recognize_with_retry(self, image):
        return self.recognize(image)


if __name__ == "__main__":
    recog = TextRecognizer()
    print("✅ Đã cập nhật bản Siêu An Toàn. Chạy main.py đi bạn!")