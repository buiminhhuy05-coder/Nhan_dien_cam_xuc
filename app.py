# -*- coding: utf-8 -*-
import base64
import csv
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from pymongo import MongoClient
from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
CNN_PATH = BASE_DIR / "models" / "fer2013_model.pth"
YOLO_PATH = BASE_DIR / "models" / "yolo11_best.pt"
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet.onnx"
FER_CSV_PATH = BASE_DIR / "datasets" / "fer2013" / "fer2013.csv"
AFFECTNET_VAL_DIR = BASE_DIR / "datasets" / "affectnet_yolo" / "val"
FER_EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


# ==========================================
# 1. NẠP 2 MÔ HÌNH SONG SONG (CNN & YOLOv11)
# ==========================================
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


print("[1/3] Đang nạp Custom CNN (FER2013)...")
cnn_model = EmotionCNN(num_classes=7)
cnn_model.load_state_dict(torch.load(str(CNN_PATH), map_location="cpu"))
cnn_model.eval()

print("[2/3] Đang nạp YOLOv11 (AffectNet)...")
yolo_model = YOLO(str(YOLO_PATH))

print("[3/3] Đang nạp bộ phát hiện khuôn mặt YuNet (OpenCV)...")
face_detector = cv2.FaceDetectorYN.create(
    model=str(YUNET_PATH),
    config="",
    input_size=(640, 480),
    score_threshold=0.5,
    nms_threshold=0.3,
    top_k=5000,
)


# ==========================================
# 2. KẾT NỐI MONGODB (localhost:50000, DB: camera)
# ==========================================
memory_logs = []
mongo_collection = None
MONGO_DB_NAME = "camera"

for uri in (
    "mongodb://localhost:50000/",
    "mongodb://localhost:27017/",
    "mongodb://admin:password123@localhost:27017/?authSource=admin",
):
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=1000)
        client.admin.command("ping")
        mongo_collection = client[MONGO_DB_NAME]["prediction_logs"]
        print(f"[OK] Đã kết nối MongoDB ({uri}) - Database: {MONGO_DB_NAME}")
        break
    except Exception:
        continue

if mongo_collection is None:
    print("[INFO] MongoDB chưa bật -> Tạm lưu lịch sử trên RAM ứng dụng.")


# ==========================================
# 2b. TẬP ẢNH TEST CHƯA HỌC (PHỤC VỤ CẤP ĐỘ 1)
# ==========================================
_fer_test_rows = None
_affectnet_val_items = None


def load_fer_test_rows():
    global _fer_test_rows
    if _fer_test_rows is not None:
        return _fer_test_rows
    rows = []
    if FER_CSV_PATH.exists():
        with open(FER_CSV_PATH, mode="r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Usage") == "PrivateTest":
                    rows.append((int(row["emotion"]), row["pixels"]))
    _fer_test_rows = rows
    return rows


def load_affectnet_val_items():
    global _affectnet_val_items
    if _affectnet_val_items is not None:
        return _affectnet_val_items
    items = []
    if AFFECTNET_VAL_DIR.exists():
        for cls_dir in sorted(AFFECTNET_VAL_DIR.iterdir()):
            if cls_dir.is_dir():
                for img_path in sorted(cls_dir.glob("*.jpg")):
                    items.append((cls_dir.name, img_path))
    _affectnet_val_items = items
    return items


def cv2_to_base64(img_bgr):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ==========================================
# 3. HÀM XỬ LÝ ẢNH & CHẠY SONG SONG 2 MÔ HÌNH
# ==========================================
def base64_to_cv2(b64_string):
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)


def predict_with_cnn(gray_face):
    resized = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA)
    norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = torch.tensor(norm).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(cnn_model(tensor), dim=1)[0].numpy()
    idx = int(np.argmax(probs))
    return FER_EMOTIONS[idx], round(float(probs[idx]) * 100, 1)


def predict_with_yolo(bgr_face):
    res = yolo_model(bgr_face, verbose=False)[0]
    idx = int(res.probs.top1)
    conf = float(res.probs.top1conf) * 100
    return yolo_model.names[idx], round(conf, 1)


# ==========================================
# 4. ROUTES GIAO DIỆN & API
# ==========================================
@app.route("/")
def home():
    return render_template("camera.html")


@app.route("/api/test-sample", methods=["POST"])
def test_sample():
    """Cấp độ 1: Lấy ngẫu nhiên 1 ảnh trong tập Test chưa học và đối chiếu nhãn thật."""
    data = request.get_json(silent=True) or {}
    dataset = data.get("dataset", "fer2013")

    if dataset == "affectnet":
        items = load_affectnet_val_items()
        if not items:
            return jsonify({"error": "Không tìm thấy tập AffectNet Val!"}), 404
        idx = random.randrange(len(items))
        ground_truth, img_path = items[idx]
        face_bgr = cv2.imread(str(img_path))
        face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        sample_id = f"AffectNet Val #{idx + 1} ({img_path.name})"
        pool_size = len(items)
    else:
        rows = load_fer_test_rows()
        if not rows:
            return jsonify({"error": "Không tìm thấy tập FER-2013 PrivateTest!"}), 404
        idx = random.randrange(len(rows))
        label_idx, pixels_str = rows[idx]
        ground_truth = FER_EMOTIONS[label_idx]
        face_gray = np.fromstring(pixels_str, sep=" ", dtype=np.uint8).reshape((48, 48))
        face_bgr = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)
        sample_id = f"FER-2013 PrivateTest #{idx + 1}"
        pool_size = len(rows)

    t_start = time.perf_counter()

    t1 = time.perf_counter()
    cnn_emo, cnn_conf = predict_with_cnn(face_gray)
    cnn_ms = round((time.perf_counter() - t1) * 1000, 1)

    t2 = time.perf_counter()
    yolo_emo, yolo_conf = predict_with_yolo(face_bgr)
    yolo_ms = round((time.perf_counter() - t2) * 1000, 1)

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    preview_bgr = cv2.resize(face_bgr, (320, 320), interpolation=cv2.INTER_CUBIC)

    return jsonify({
        "sample_id": sample_id,
        "pool_size": pool_size,
        "dataset": dataset,
        "ground_truth": ground_truth,
        "image": cv2_to_base64(preview_bgr),
        "cnn": {
            "emotion": cnn_emo,
            "confidence": cnn_conf,
            "correct": cnn_emo.lower() == ground_truth.lower(),
        },
        "yolo": {
            "emotion": yolo_emo,
            "confidence": yolo_conf,
            "correct": yolo_emo.lower() == ground_truth.lower(),
        },
        "cnn_ms": cnn_ms,
        "yolo_ms": yolo_ms,
        "total_ms": total_ms,
        "db_mode": f"MongoDB ({MONGO_DB_NAME})" if mongo_collection is not None else "RAM",
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "Thiếu dữ liệu ảnh!"}), 400

    frame = base64_to_cv2(data["image"])
    if frame is None:
        return jsonify({"error": "Không giải mã được ảnh!"}), 400

    t_start = time.perf_counter()
    h_img, w_img = frame.shape[:2]
    face_detector.setInputSize((w_img, h_img))
    _, faces = face_detector.detect(frame)

    results = []
    cnn_ms = 0.0
    yolo_ms = 0.0

    if faces is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for face in faces:
            x, y, w, h = [int(v) for v in face[:4]]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w_img, x + w), min(h_img, y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            # Chạy Model 1: Custom CNN
            t1 = time.perf_counter()
            cnn_emo, cnn_conf = predict_with_cnn(gray[y1:y2, x1:x2])
            cnn_ms += (time.perf_counter() - t1) * 1000

            # Chạy Model 2: YOLOv11
            t2 = time.perf_counter()
            yolo_emo, yolo_conf = predict_with_yolo(frame[y1:y2, x1:x2])
            yolo_ms += (time.perf_counter() - t2) * 1000

            results.append({
                "box": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
                "cnn": {"emotion": cnn_emo, "confidence": cnn_conf},
                "yolo": {"emotion": yolo_emo, "confidence": yolo_conf},
            })

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    return jsonify({
        "results": results,
        "cnn_ms": round(cnn_ms, 1),
        "yolo_ms": round(yolo_ms, 1),
        "total_ms": total_ms,
        "db_mode": f"MongoDB ({MONGO_DB_NAME})" if mongo_collection is not None else "RAM",
    })


@app.route("/api/logs", methods=["POST"])
def save_log():
    data = request.get_json(silent=True) or {}
    record = {
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        "cnn_emotion": data.get("cnn_emotion", "Neutral"),
        "cnn_conf": float(data.get("cnn_conf", 0)),
        "yolo_emotion": data.get("yolo_emotion", "Neutral"),
        "yolo_conf": float(data.get("yolo_conf", 0)),
        "source": data.get("source", "webcam"),
    }
    if mongo_collection is not None:
        mongo_collection.insert_one(dict(record))
    else:
        memory_logs.append(record)
    return jsonify({"status": "ok", "record": record})


@app.route("/api/analytics", methods=["GET"])
def get_analytics():
    if mongo_collection is not None:
        docs = list(mongo_collection.find({}, {"_id": 0}).sort("_id", -1).limit(50))
        docs.reverse()
    else:
        docs = memory_logs[-50:]

    cnn_counts = {}
    yolo_counts = {}
    for d in docs:
        ce = d.get("cnn_emotion")
        ye = d.get("yolo_emotion")
        if ce:
            cnn_counts[ce] = cnn_counts.get(ce, 0) + 1
        if ye:
            yolo_counts[ye] = yolo_counts.get(ye, 0) + 1

    return jsonify({
        "total": len(docs),
        "cnn_counts": cnn_counts,
        "yolo_counts": yolo_counts,
        "timeline": docs,
        "db_mode": f"MongoDB ({MONGO_DB_NAME})" if mongo_collection is not None else "RAM",
    })


@app.route("/api/logs", methods=["DELETE"])
def clear_logs():
    if mongo_collection is not None:
        mongo_collection.delete_many({})
    memory_logs.clear()
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
