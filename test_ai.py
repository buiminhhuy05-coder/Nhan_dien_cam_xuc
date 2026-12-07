# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn

# Tự động hỗ trợ in tiếng Việt trên console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8") # type: ignore

# ==========================================
# 1. KHUNG XƯƠNG CỦA MÔ HÌNH CNN (EmotionCNN)
# ==========================================
# Mô hình nhận ảnh xám 1 kênh 48x48, qua 3 khối trích xuất đặc trưng và đưa ra 7 cảm xúc
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        # Trích xuất đặc trưng hình ảnh qua 3 khối Convolutional
        self.features = nn.Sequential(
            # Khối 1: 48x48 -> 24x24
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Khối 2: 24x24 -> 12x12
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Khối 3: 12x12 -> 6x6
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        # Phân loại cảm xúc qua các lớp Fully Connected (Linear)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Duỗi mảng 3D thành 1D (vector 4608 số)
        return self.classifier(x)


# 7 nhãn cảm xúc chuẩn của tập FER2013
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Tự động tìm đường dẫn tuyệt đối thư mục models
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fer2013_model.pth"
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet.onnx"


# ==========================================
# 2. HÀM TẢI MÔ HÌNH (Load Weights từ thư mục models)
# ==========================================
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file mô hình tại: {MODEL_PATH}")

    model = EmotionCNN(num_classes=7)
    # Nạp hàng triệu trọng số đã học từ file .pth vào khung xương
    checkpoint = torch.load(str(MODEL_PATH), map_location="cpu")
    model.load_state_dict(checkpoint)
    model.eval()  # Chuyển sang chế độ chạy thực tế (Inference mode)
    return model


# ==========================================
# 3. HÀM DỰ ĐOÁN CẢM XÚC TỪ 1 BỨC ẢNH
# ==========================================
def predict_image(image_path, model):
    img_path = Path(image_path)
    if not img_path.is_absolute():
        img_path = BASE_DIR / img_path

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[LỖI] Không tìm thấy ảnh tại: {img_path}")
        return

    h_img, w_img = img.shape[:2]

    # Dùng bộ phát hiện khuôn mặt YuNet (Deep Learning tích hợp sẵn trong OpenCV 5.0)
    detector = cv2.FaceDetectorYN.create(
        model=str(YUNET_PATH),
        config="",
        input_size=(w_img, h_img),
        score_threshold=0.5,
        nms_threshold=0.3,
        top_k=5000,
    )
    _, faces = detector.detect(img)

    if faces is None or len(faces) == 0:
        print("[THÔNG BÁO] Không phát hiện khuôn mặt nào trong ảnh!")
        return

    print(f"-> Phát hiện thành công {len(faces)} khuôn mặt!")

    # Chuyển ảnh màu sang ảnh xám (vì mô hình FER2013 học trên ảnh xám)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    for i, face in enumerate(faces):
        # YuNet trả về: x, y, width, height ở 4 phần tử đầu
        x, y, w, h = face[:4].astype(int)

        # Giới hạn tọa độ trong kích thước ảnh để tránh lỗi biên
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)

        # Bước A: Cắt riêng vùng khuôn mặt ra
        face_crop = gray[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        # Bước B: Resize về đúng kích thước 48x48 mà mô hình yêu cầu
        face_resized = cv2.resize(face_crop, (48, 48), interpolation=cv2.INTER_AREA)

        # Bước C: Chuẩn hóa giá trị điểm ảnh về khoảng [-1, 1]
        face_normalized = (face_resized.astype(np.float32) / 255.0 - 0.5) / 0.5

        # Đổi mảng numpy thành Tensor của PyTorch: kích thước (1, 1, 48, 48)
        tensor = torch.tensor(face_normalized).unsqueeze(0).unsqueeze(0)

        # Bước D: Đưa vào mô hình AI để suy luận
        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.softmax(output, dim=1)[0].numpy()

        # Tìm cảm xúc có điểm số cao nhất
        top_index = int(np.argmax(probabilities))
        top_emotion = EMOTIONS[top_index]
        top_score = probabilities[top_index] * 100

        print(f"\n[Khuôn mặt #{i + 1}]")
        print(f"  Vị trí trên ảnh: x={x1}, y={y1}, rộng={w}, cao={h}")
        print(f"  Cảm xúc dự đoán: {top_emotion} (Độ tin cậy: {top_score:.1f}%)")
        print("  Bảng phân tích xác suất 7 cảm xúc:")
        for emo, prob in zip(EMOTIONS, probabilities):
            bar = "█" * int(prob * 20)
            print(f"    - {emo:10s}: {prob * 100:5.1f}%  {bar}")


# ==========================================
# 4. CHẠY THỬ NGHIỆM
# ==========================================
if __name__ == "__main__":
    print("=" * 55)
    print("KIỂM THỬ NHẬN DIỆN CẢM XÚC OFFLINE (BƯỚC 2)")
    print("=" * 55)
    print("Đang nạp mô hình từ thư mục models...")
    ai_model = load_model()
    print("[OK] Nạp mô hình thành công!\n")

    # Thử nghiệm với ảnh test.jpg
    test_file = "test.jpg"
    print(f"Đang đọc và phân tích ảnh: {test_file}")
    predict_image(test_file, ai_model)
