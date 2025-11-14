# 🚗 NhanDangBienSoXe (Biển Số Xe Version 1)

Dự án này tập trung vào việc nhận dạng và trích xuất thông tin từ biển số xe sử dụng các mô hình học sâu (Deep Learning) như YOLO và các kỹ thuật xử lý ảnh.

---

## 🛠️ Hướng Dẫn Thiết Lập Môi Trường

Để chạy dự án này, bạn cần thực hiện theo các bước sau.

### 1. Tải Mã Nguồn (Code)

Sử dụng lệnh `git clone` để tải toàn bộ mã nguồn về máy tính của bạn:

```bash
git clone [https://github.com/Vui-Nguyen/NhanDangBienSoXe.git](https://github.com/Vui-Nguyen/NhanDangBienSoXe.git)
cd NhanDangBienSoXe
```

2. Tải Tập Dữ Liệu (Datasets) - Bắt buộc
   Do dung lượng lớn, các tập dữ liệu huấn luyện và kiểm tra đã được lưu trữ ngoài.

Tải về: Vui lòng tải toàn bộ file Dataset qua đường link sau:

https://drive.google.com/drive/folders/1qgTbeclo_olu8scc8ihITiLWUf9Sl3PU?usp=drive_link

Thiết lập: Sau khi tải về, hãy đảm bảo bạn đã đặt 3 thư mục sau đây vào thư mục gốc của dự án (NhanDangBienSoXe/):

dataset/

dataset_chars/

dataset_new/

3. Cài đặt Thư viện và Phụ thuộc
   Dự án yêu cầu các thư viện Python được liệt kê trong requirements.txt.

#Tao va kich hoat moi truong ao

python -m venv .venv
.venv\Scripts\activate # Dành cho Windows

#Cai dat tat ca thu vien neu can thiet

pip install -r requirements.txt

4. Cách Chạy Chương Trình

Cau truc file
Tuyệt vời! Dựa trên các file và thư mục mà bạn đã đẩy lên (hoặc đã bỏ qua thành công), tôi sẽ tổng hợp và tạo ra một cấu trúc file chuẩn cho dự án Nhận dạng Biển Số Xe của bạn.

Đây là cấu trúc dự kiến của thư mục BienSo (Repository) của bạn, kèm theo giải thích chức năng của từng file/thư mục:

📁 Cấu Trúc Thư Mục Dự Án BienSo
BienSo/
├── dataset/  
│  
├── dataset_chars/  
├── dataset_new/  
├── runs/  
├── .venv/  
|
├── .gitattributes  
├── .gitignore  
├── README.md  
├── requirements.txt  
|
├── test_images/  
├── main.py  
├── detect_plate.py  
├── recognize_text.py  
├── evaluate.py  
├── resume_train.py  
├── train_plate.py  
├── train_chars.py  
├── yolov8_train.py  
|
├── yolov8n.pt  
└── ... (Các file code và mô hình khác)
