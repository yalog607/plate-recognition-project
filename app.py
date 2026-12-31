"""Local web demo for the team's license plate recognition pipeline."""

import argparse
import base64
import io
import os
import re
import time
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("EASYOCR_MODULE_PATH", str(ROOT / ".weights"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".weights" / "ultralytics"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
inference_lock = Lock()
VN_PLATE = re.compile(r"(\d{2}[A-Z][A-Z0-9]??)(\d{4,5})")


def image_url(image, extension=".png"):
    ok, data = cv2.imencode(extension, image)
    if not ok:
        raise ValueError("Không thể mã hóa ảnh kết quả.")
    mime = "png" if extension == ".png" else "jpeg"
    return f"data:image/{mime};base64,{base64.b64encode(data).decode('ascii')}"


def stage(name, image, extension=".png"):
    return {"name": name, "image": image_url(image, extension)}


def load_image(data):
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > 30_000_000:
            raise ValueError("Kích thước ảnh vượt quá 30 megapixel.")
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def format_plate(text):
    match = VN_PLATE.fullmatch(text)
    if not match:
        return text
    prefix, digits = match.groups()
    return f"{prefix}-{digits[:3]}.{digits[3:]}" if len(digits) == 5 else f"{prefix}-{digits}"


def recognize(frame, threshold):
    import torch
    from src.char_recognizer import recognize_char, recognize_chars, recognize_plate
    from src.char_segmenter import segment_characters
    from src.plate_detector import detect_and_warp
    from src.preprocessor import preprocess_plate

    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    started = time.perf_counter()
    detections = detect_and_warp(frame, model_path=ROOT / "models" / "best.pt", return_debug=True)
    original = stage("Ảnh gốc", frame, ".jpg")
    annotated = frame.copy()
    plates = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (168, 250, 197), 2)
        if detection["corners"] is not None:
            cv2.polylines(annotated, [detection["corners"].astype(np.int32)], True, (170, 205, 54), 2)
        warped = detection["warped"]
        binary, pre = preprocess_plate(warped, thresh_method=threshold, return_debug=True)
        plate_type = detection["plate_type"]
        chars, boxes, segmentation = segment_characters(binary, plate_type=plate_type, return_debug=True)
        fallback = False
        if threshold == "otsu" and plate_type == "2_line" and len(set(segmentation["row_indices"])) < 2:
            adaptive = preprocess_plate(warped, thresh_method="adaptive")
            retry = segment_characters(adaptive, plate_type=plate_type, return_debug=True)
            if len(set(retry[2]["row_indices"])) == 2:
                chars, boxes, segmentation = retry
                fallback = True

        readings = recognize_chars(chars, return_conf=True)
        # Recheck uncertain glyphs before thresholding and morphology changed their strokes.
        for index, (char, score) in enumerate(readings):
            if score >= 0.8:
                continue
            x, y, width, height = boxes[index]
            gray = pre["gray"][y:y + height, x:x + width]
            candidate, gray_score = recognize_char(gray, return_conf=True)
            if candidate and gray_score >= 0.8:
                readings[index] = (candidate, gray_score)
                chars[index] = gray
        segmented = "".join(char for char, _ in readings)
        if VN_PLATE.fullmatch(segmented) and all(char for char, _ in readings):
            text = segmented
            confidence = sum(score for _, score in readings) / len(readings)
            ocr_method = "EasyOCR từng ký tự"
        else:
            text, confidence = recognize_plate(warped, return_conf=True)
            ocr_method = "EasyOCR toàn biển"
            if not VN_PLATE.fullmatch(text):
                text, confidence = "", 0.0
        if not text and plates:
            continue
        if text and any(p["text"] == format_plate(text) and
                        min(x2, p["bbox"][2]) > max(x1, p["bbox"][0]) and
                        min(y2, p["bbox"][3]) > max(y1, p["bbox"][1]) for p in plates):
            continue
        plates.append({
            "text": format_plate(text),
            "ocr_confidence": confidence,
            "detector_confidence": float(detection["conf"]),
            "type": "1 dòng" if detection["plate_type"] == "1_line" else "2 dòng",
            "warp_method": detection["warp_method"],
            "ocr_method": ocr_method,
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "steps": [
                stage("Crop biển số", detection["crop"]),
                stage("Biên Canny", detection["debug"]["edges"]),
                stage("Nắn phối cảnh", warped),
                stage("Ảnh xám", pre["gray"]),
                stage("Lọc Bilateral", pre["denoised"]),
                stage("Tăng tương phản CLAHE", pre["enhanced"]),
                stage("Nhị phân " + ("Otsu" if threshold == "otsu" else "thích ứng"), pre["binary"]),
                *([stage("Tách lại bằng ngưỡng thích ứng", adaptive)] if fallback else []),
                stage("Phép mở", segmentation["opened"]),
                stage("Phép đóng", segmentation["cleaned"]),
                stage("Tách ký tự", segmentation["contours_vis"]),
            ],
            "characters": [
                {"image": image_url(char), "text": reading[0]}
                for char, reading in zip(chars, readings)
            ],
        })
    height, width = frame.shape[:2]
    return {
        "original": original,
        "detected": stage("Phát hiện YOLO", annotated, ".jpg"),
        "width": width,
        "height": height,
        "plates": plates,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
    }


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/sample.jpg")
def sample():
    return send_from_directory(ROOT / "assets", "garage.jpg")


@app.post("/api/recognize")
def recognize_request():
    threshold = request.form.get("threshold", "adaptive")
    if threshold not in ("adaptive", "otsu"):
        return jsonify(error="Phương pháp phân ngưỡng không hợp lệ."), 400
    file = request.files.get("image")
    if file is None:
        return jsonify(error="Bạn chưa chọn ảnh hoặc khung hình."), 400
    try:
        frame = load_image(file.read())
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return jsonify(error="Không đọc được ảnh. Hãy thử ảnh JPG, PNG hoặc WebP dưới 30 megapixel."), 400
    try:
        with inference_lock:
            return jsonify(recognize(frame, threshold))
    except (ImportError, FileNotFoundError):
        app.logger.exception("Missing recognition dependency")
        return jsonify(error="Thiếu thư viện hoặc tệp mô hình. Hãy kiểm tra hướng dẫn cài đặt."), 503
    except Exception:
        app.logger.exception("Recognition failed")
        return jsonify(error="Xử lý ảnh thất bại. Hãy xem thông báo trong cửa sổ chạy server."), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Ảnh vượt giới hạn 15 MB."), 413


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    app.run(host="127.0.0.1", port=args.port)
