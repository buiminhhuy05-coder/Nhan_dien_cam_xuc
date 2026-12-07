# Ứng Dụng Web Nhận Diện Cảm Xúc Khuôn Mặt (Nhóm 10)

Ứng dụng web nhận diện cảm xúc khuôn mặt chạy song song **2 mô hình độc lập** trên **2 bộ dữ liệu** để so sánh trực tiếp độ chính xác và tốc độ xử lý:
- **Mô hình 1:** Custom CNN (PyTorch) huấn luyện trên bộ dữ liệu **FER-2013** (7 cảm xúc, ảnh xám 48×48).
- **Mô hình 2:** YOLOv11 Classification (Ultralytics) huấn luyện trên bộ dữ liệu **AffectNet** (8 cảm xúc, ảnh màu 128×128).

## Thành viên Nhóm 10
- Bùi Minh Huy - 2474801030022
- Nguyễn Gia Khang - 2474801030028

## Chức năng chính (3 Cấp độ)
1. **Cấp độ 1 — Tập Test chưa học:** Lấy ngẫu nhiên 1 ảnh từ tập `FER-2013 PrivateTest` (3.589 ảnh) hoặc `AffectNet Val` (949 ảnh), chạy 2 mô hình và đối chiếu Đúng/Sai với nhãn thật.
2. **Cấp độ 2 — Upload Ảnh:** Tải lên ảnh tùy chọn từ máy tính, phát hiện khuôn mặt bằng OpenCV YuNet và so sánh kết quả 2 mô hình.
3. **Cấp độ 3 — Webcam Live & Auto-Log:** Mở webcam trình duyệt (`getUserMedia`), vẽ khung khuôn mặt realtime trên Canvas, tự động lưu lịch sử vào MongoDB (database `camera`) và trực quan hóa bằng 2 biểu đồ Chart.js.

## Cấu trúc thư mục
```text
webcam/
├── app.py                  # Máy chủ Flask, nạp 2 mô hình & API (Cấp 1, 2, 3, MongoDB)
├── test_ai.py              # Script kiểm thử nhanh 2 mô hình offline
├── requirements.txt        # Danh sách thư viện Python cần cài
├── models/
│   ├── fer2013_model.pth           # Trọng số Custom CNN (FER-2013)
│   ├── yolo11_best.pt              # Trọng số YOLOv11 (AffectNet)
│   └── face_detection_yunet.onnx   # Mô hình phát hiện khuôn mặt YuNet
├── static/samples/         # Một số ảnh mẫu minh họa
└── templates/
    └── camera.html         # Giao diện Web (HTML/CSS/JS + Chart.js)
```

## Cách chạy dự án
1. Tạo môi trường ảo và cài đầy đủ thư viện cần thiết:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   Hoặc cài nhanh bằng 1 lệnh:
   ```bash
   pip install flask torch torchvision ultralytics opencv-python numpy pillow pymongo
   ```
2. (Tùy chọn) Bật MongoDB tại `mongodb://localhost:50000/` (database: `camera`, tự động dự phòng cổng `27017` hoặc lưu RAM nếu chưa bật).
3. Chạy máy chủ Flask:
   ```bash
   python app.py
   ```
4. Mở trình duyệt tại: `http://127.0.0.1:5000`
