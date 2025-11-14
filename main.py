import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import os
import cv2
import numpy as np

# --- IMPORT MODULE ---
# Đảm bảo bạn đã có 2 file này trong cùng thư mục
from detect_plate import detect_plate
from recognize_text import recognize_plate_text

# (Lưu ý: File code nhận diện ký tự lúc nãy bạn hãy lưu tên là recognize_text.py nhé)

# Cấu hình hiển thị
DISPLAY_WIDTH = 450
DISPLAY_HEIGHT = 350


class LPR_App:
    def __init__(self, master):
        self.master = master
        master.title("HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE - YOLOV8")
        master.geometry("950x650")

        # Biến lưu trữ
        self.image_path = None
        self.photo_ref_main = None
        self.photo_ref_crop = None
        self.original_cv2_image = None

        # --- GIAO DIỆN ---
        # 1. Header
        header_frame = ttk.Frame(master, padding="10")
        header_frame.pack(fill=tk.X)
        ttk.Label(header_frame, text="PHẦN MỀM ĐỌC BIỂN SỐ TỰ ĐỘNG", font=('Arial', 16, 'bold')).pack()

        # 2. Khu vực ảnh (Chia đôi màn hình)
        img_container = ttk.Frame(master)
        img_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Khung Trái: Ảnh gốc
        frame_left = ttk.LabelFrame(img_container, text="Ảnh Đầu Vào", padding=5)
        frame_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.lbl_img_main = tk.Label(frame_left, bg="#333", text="[Chưa chọn ảnh]", fg="white")
        self.lbl_img_main.pack(fill=tk.BOTH, expand=True)

        # Khung Phải: Biển số cắt & Kết quả
        frame_right = ttk.Frame(img_container)
        frame_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        # 2.1 Ảnh cắt (Crop)
        crop_frame = ttk.LabelFrame(frame_right, text="Vùng Biển Số", padding=5)
        crop_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.lbl_img_crop = tk.Label(crop_frame, bg="#333", text="[Biển số]", fg="white")
        self.lbl_img_crop.pack(fill=tk.BOTH, expand=True)

        # 2.2 Kết quả Text
        res_frame = ttk.LabelFrame(frame_right, text="KẾT QUẢ NHẬN DẠNG", padding=10)
        res_frame.pack(fill=tk.X)
        self.lbl_result = tk.Label(res_frame, text="---", font=('Helvetica', 28, 'bold'), fg="blue")
        self.lbl_result.pack(fill=tk.X, pady=10)

        # 3. Khu vực nút bấm (Dưới cùng)
        ctrl_frame = ttk.Frame(master, padding="10")
        ctrl_frame.pack(fill=tk.X, side=tk.BOTTOM)

        ttk.Button(ctrl_frame, text="📂 1. Chọn Ảnh", command=self.select_image).pack(side=tk.LEFT, padx=10, ipadx=10,
                                                                                     ipady=5)
        self.btn_run = ttk.Button(ctrl_frame, text="🚀 2. Nhận dạng ngay", command=self.process_lpr, state=tk.DISABLED)
        self.btn_run.pack(side=tk.LEFT, padx=10, ipadx=10, ipady=5)

        ttk.Button(ctrl_frame, text="Thoát", command=master.quit).pack(side=tk.RIGHT, padx=10)

    def select_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg *.bmp")])
        if path:
            self.image_path = path
            # Đọc ảnh = OpenCV để xử lý
            self.original_cv2_image = cv2.imread(path)

            if self.original_cv2_image is None:
                messagebox.showerror("Lỗi", "Không thể đọc file ảnh này!")
                return

            # Hiển thị lên giao diện
            self.display_image(self.original_cv2_image, self.lbl_img_main)

            # Reset giao diện
            self.btn_run.config(state=tk.NORMAL)
            self.lbl_result.config(text="---", fg="blue")
            self.lbl_img_crop.config(image='', text="[Biển số]", bg="#333")

    def process_lpr(self):
        if self.original_cv2_image is None: return

        self.lbl_result.config(text="Đang xử lý...", fg="orange")
        self.master.update()

        try:
            # --- BƯỚC 1: PHÁT HIỆN BIỂN SỐ (DETECT) ---
            plate_crop, box = detect_plate(self.original_cv2_image)

            # === [SỬA ĐỔI QUAN TRỌNG TẠI ĐÂY] ===
            # Cơ chế Fallback: Nếu không tìm thấy khung biển số (do chụp quá gần)
            # Thì coi toàn bộ bức ảnh chính là cái biển số luôn.
            if plate_crop is None:
                print("⚠️ Không detect được khung. Thử đọc trực tiếp toàn bộ ảnh...")
                plate_crop = self.original_cv2_image

                # Tạo box giả (lấy toàn bộ kích thước ảnh) để vẽ khung
                h, w = self.original_cv2_image.shape[:2]
                box = (0, 0, w, h)
            # ====================================

            # --- BƯỚC 2: VẼ KHUNG ---
            img_draw = self.original_cv2_image.copy()
            x1, y1, x2, y2 = box
            # Chỉ vẽ khung nếu không phải là trường hợp lấy toàn bộ ảnh (để đỡ rối)
            if not (x1 == 0 and y1 == 0 and x2 == img_draw.shape[1] and y2 == img_draw.shape[0]):
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 4)

            self.display_image(img_draw, self.lbl_img_main)

            # --- BƯỚC 3: HIỂN THỊ ẢNH CROP ---
            self.display_image(plate_crop, self.lbl_img_crop)

            # --- BƯỚC 4: ĐỌC CHỮ (RECOGNIZE) ---
            final_text = recognize_plate_text(plate_crop)

            # --- BƯỚC 5: HIỂN THỊ KẾT QUẢ ---
            if "ERROR" in final_text or "UNKNOWN" in final_text or len(final_text) < 3:
                self.lbl_result.config(text="KHÔNG ĐỌC ĐƯỢC", fg="red")
            else:
                self.lbl_result.config(text=final_text, fg="#008000")

        except Exception as e:
            print(f"Lỗi hệ thống: {e}")
            self.lbl_result.config(text="LỖI HỆ THỐNG", fg="red")
            messagebox.showerror("Error", str(e))

    def display_image(self, cv_img, label_widget):
        """Hàm hiển thị ảnh OpenCV lên Label Tkinter"""
        if cv_img is None: return

        # Chuyển BGR -> RGB
        color_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(color_img)

        # Resize giữ tỷ lệ khung hình (Aspect Ratio)
        w_img, h_img = pil_img.size

        # Lấy kích thước khung chứa (nếu có) hoặc dùng mặc định
        target_w = DISPLAY_WIDTH
        target_h = DISPLAY_HEIGHT

        # Tính tỷ lệ
        ratio = min(target_w / w_img, target_h / h_img)
        new_w = int(w_img * ratio)
        new_h = int(h_img * ratio)

        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_img)

        # Gán ảnh
        if label_widget == self.lbl_img_main:
            self.photo_ref_main = photo
        else:
            self.photo_ref_crop = photo

        label_widget.config(image=photo, text="")


if __name__ == '__main__':
    root = tk.Tk()
    app = LPR_App(root)
    root.mainloop()