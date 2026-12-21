"""Package lõi Mục 1.3 (Nguyễn Thiện Nhân) — Phát hiện, nắn góc biển số và nhận dạng ký tự."""

from .char_recognizer import (
    VN_PLATE_ALLOWLIST,
    preprocess_char_for_ocr,
    recognize_char,
    recognize_chars,
    recognize_plate,
)
from .plate_detector import CLASS_TO_PLATE_TYPE, WARP_SIZES, detect_and_warp

__all__ = [
    "CLASS_TO_PLATE_TYPE",
    "VN_PLATE_ALLOWLIST",
    "WARP_SIZES",
    "detect_and_warp",
    "preprocess_char_for_ocr",
    "recognize_char",
    "recognize_chars",
    "recognize_plate",
]
