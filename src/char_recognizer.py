"""Mục 1.3 (Phần B): Nhận dạng ký tự biển số xe Việt Nam bằng EasyOCR.

Đầu ra bàn giao cho pipeline (Mục 1.4, 1.5, 2.2, 2.3, 2.4):
    recognize_char(char_img, return_conf=False, ...)
    recognize_chars(char_imgs, return_conf=False, ...)
    recognize_plate(plate_img, return_conf=False, ...)

Quy ước ảnh ký tự (đã thống nhất với Mục 1.4): chữ đen nền trắng (black_on_white).
"""

from __future__ import annotations

import cv2
import easyocr
import numpy as np
import torch

# 31 ký tự hợp lệ trên biển số Việt Nam (loại bỏ I, O, Q, W)
VN_PLATE_ALLOWLIST: str = "0123456789ABCDEFGHKLMNPRSTUVXYZ"

_READER_CACHE: dict[bool, easyocr.Reader] = {}


def _get_reader(gpu: bool | None = None) -> easyocr.Reader:
    """Khởi tạo và cache EasyOCR Reader một lần duy nhất để đảm bảo tốc độ FPS."""
    use_gpu = torch.cuda.is_available() if gpu is None else bool(gpu)
    if use_gpu not in _READER_CACHE:
        _READER_CACHE[use_gpu] = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
    return _READER_CACHE[use_gpu]


def preprocess_char_for_ocr(
    char_img: np.ndarray,
    min_height: int = 64,
    pad_ratio: float = 0.20,
    auto_invert: bool = True,
) -> np.ndarray:
    """Chuẩn hóa ảnh ký tự đơn lẻ trước khi đưa vào EasyOCR (CRNN).

    Các bước:
        1. Chuyển sang ảnh xám uint8.
        2. Đảm bảo cực tính chữ đen nền trắng (tự đảo màu nếu nền viền đang tối).
        3. Thêm viền trắng ~20% xung quanh để EasyOCR không bị cắt mất nét biên.
        4. Phóng lên chiều cao tối thiểu `min_height` nếu ảnh quá nhỏ.
    """
    if char_img is None or not isinstance(char_img, np.ndarray) or char_img.size == 0:
        raise ValueError("Ảnh ký tự đầu vào không hợp lệ (None hoặc rỗng).")

    if char_img.ndim == 3:
        if char_img.shape[2] == 4:
            gray = cv2.cvtColor(char_img, cv2.COLOR_BGRA2GRAY)
        elif char_img.shape[2] == 3:
            gray = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = char_img[:, :, 0]
    else:
        gray = char_img.copy()

    if gray.dtype != np.uint8:
        if gray.max() <= 1.0:
            gray = (gray * 255.0).clip(0, 255).astype(np.uint8)
        else:
            gray = gray.clip(0, 255).astype(np.uint8)

    if auto_invert and gray.shape[0] >= 2 and gray.shape[1] >= 2:
        border_pixels = np.concatenate(
            [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
        )
        if float(border_pixels.mean()) < 127.0:
            gray = 255 - gray

    h, w = gray.shape[:2]
    pad_y = max(4, int(round(h * pad_ratio)))
    pad_x = max(4, int(round(max(h, w) * pad_ratio)))
    padded = cv2.copyMakeBorder(
        gray,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        borderType=cv2.BORDER_CONSTANT,
        value=255,
    )

    ph, pw = padded.shape[:2]
    if ph < min_height:
        scale = min_height / float(ph)
        padded = cv2.resize(
            padded,
            (max(1, int(round(pw * scale))), min_height),
            interpolation=cv2.INTER_CUBIC,
        )

    return padded


def _clean_text(text: str, allowlist: str) -> str:
    allowed = set(allowlist.upper())
    return "".join(ch for ch in text.upper() if ch in allowed)


def recognize_char(
    char_img: np.ndarray,
    return_conf: bool = False,
    allowlist: str = VN_PLATE_ALLOWLIST,
    auto_invert: bool = True,
    gpu: bool | None = None,
) -> str | tuple[str, float]:
    """Nhận dạng 1 ảnh ký tự rời (bỏ qua bước text-detection, chạy thẳng CRNN).

    Args:
        char_img: Ảnh ký tự (BGR, Grayscale hoặc nhị phân; quy ước chữ đen nền trắng).
        return_conf: Nếu True, trả về `(ký_tự, độ_tin_cậy)`.
        allowlist: Tập ký tự hợp lệ được phép trả về (mặc định 31 ký tự biển số VN).
        auto_invert: Tự động đảo màu nếu ảnh đầu vào có nền đen.
        gpu: Ép dùng GPU (`True`/`False`), hoặc `None` để tự phát hiện CUDA.

    Returns:
        Ký tự dự đoán (hoặc `""` nếu không đọc được), kèm `conf` khi `return_conf=True`.
    """
    prepared = preprocess_char_for_ocr(char_img, auto_invert=auto_invert)
    reader = _get_reader(gpu=gpu)

    results = reader.recognize(prepared, allowlist=allowlist, detail=1)
    if not results:
        return ("", 0.0) if return_conf else ""

    # Lấy kết quả có độ tin cậy cao nhất
    _, raw_text, conf = max(results, key=lambda r: float(r[2]))
    cleaned = _clean_text(str(raw_text), allowlist)
    char = cleaned[0] if cleaned else ""
    score = float(conf) if char else 0.0

    return (char, score) if return_conf else char


def recognize_chars(
    char_imgs: list[np.ndarray],
    return_conf: bool = False,
    allowlist: str = VN_PLATE_ALLOWLIST,
    auto_invert: bool = True,
    gpu: bool | None = None,
) -> list[str] | list[tuple[str, float]]:
    """Nhận dạng danh sách ảnh ký tự rời của 1 biển số (dùng chung Reader đã cache)."""
    if not char_imgs:
        return []
    return [
        recognize_char(
            img,
            return_conf=return_conf,
            allowlist=allowlist,
            auto_invert=auto_invert,
            gpu=gpu,
        )
        for img in char_imgs
    ]


def recognize_plate(
    plate_img: np.ndarray,
    return_conf: bool = False,
    allowlist: str = VN_PLATE_ALLOWLIST,
    gpu: bool | None = None,
) -> str | tuple[str, float]:
    """(Hàm bổ trợ) Đọc trực tiếp nguyên ảnh biển số đã nắn phẳng bằng EasyOCR.

    Tự động sắp xếp thứ tự đọc: dòng trên trước -> dòng dưới sau, trái -> phải
    cho cả biển 1 dòng và biển 2 dòng.
    """
    if plate_img is None or not isinstance(plate_img, np.ndarray) or plate_img.size == 0:
        raise ValueError("Ảnh biển số đầu vào không hợp lệ (None hoặc rỗng).")

    reader = _get_reader(gpu=gpu)
    detections = reader.readtext(plate_img, allowlist=allowlist, detail=1)
    if not detections:
        return ("", 0.0) if return_conf else ""

    # Tính tâm (cx, cy) và chiều cao từng hộp chữ để gom dòng (hỗ trợ biển 2 dòng)
    items: list[tuple[float, float, float, str, float]] = []
    for bbox, text, conf in detections:
        cleaned = _clean_text(str(text), allowlist)
        if not cleaned:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        h = max(1.0, max(ys) - min(ys))
        items.append((cx, cy, h, cleaned, float(conf)))

    if not items:
        return ("", 0.0) if return_conf else ""

    # Sắp xếp sơ bộ theo cy, gom các hộp cùng dòng nếu chênh lệch cy < 0.5 * chiều cao trung vị
    median_h = float(np.median([it[2] for it in items]))
    items.sort(key=lambda it: it[1])

    rows: list[list[tuple[float, float, float, str, float]]] = []
    for it in items:
        if not rows or abs(it[1] - rows[-1][0][1]) > 0.5 * median_h:
            rows.append([it])
        else:
            rows[-1].append(it)

    parts: list[str] = []
    confs: list[float] = []
    for row in rows:
        row.sort(key=lambda it: it[0])  # Trái sang phải trong cùng một dòng
        for it in row:
            parts.append(it[3])
            confs.append(it[4])

    plate_text = "".join(parts)
    avg_conf = float(np.mean(confs)) if confs else 0.0
    return (plate_text, avg_conf) if return_conf else plate_text
