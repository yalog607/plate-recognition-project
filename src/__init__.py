"""Package lõi Pipeline Nhận dạng Biển số xe (Đề tài 25 - Xử lý ảnh số HCMUTE).

- Mục 1.2 (`preprocessor`): Tiền xử lý & tăng cường ảnh biển số (`preprocess_plate`).
- Mục 1.3 (`plate_detector`, `char_recognizer`): Phát hiện YOLOv8, nắn góc & EasyOCR.
- Mục 1.4 (`char_segmenter`): Khử đinh ốc bằng hình thái học & tách/sắp xếp ký tự 1-2 dòng.
"""

from .char_segmenter import (
    apply_morphology_cleanup,
    remove_border_noise,
    segment_characters,
    sort_char_boxes,
)
from .preprocessor import (
    apply_bottom_hat,
    apply_clahe,
    apply_contrast_stretching,
    apply_gamma_correction,
    isodata_threshold,
    preprocess_plate,
)

try:
    from .plate_detector import CLASS_TO_PLATE_TYPE, WARP_SIZES, detect_and_warp
except ImportError:  # pragma: no cover - ultralytics chưa cài
    CLASS_TO_PLATE_TYPE = {0: "1_line", 1: "2_line"}
    WARP_SIZES = {"1_line": (470, 110), "2_line": (280, 200)}
    detect_and_warp = None  # type: ignore[assignment]

try:
    from .char_recognizer import (
        VN_PLATE_ALLOWLIST,
        preprocess_char_for_ocr,
        recognize_char,
        recognize_chars,
        recognize_plate,
    )
except ImportError:  # pragma: no cover - easyocr/torch chưa cài
    VN_PLATE_ALLOWLIST = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
    preprocess_char_for_ocr = None  # type: ignore[assignment]
    recognize_char = None  # type: ignore[assignment]
    recognize_chars = None  # type: ignore[assignment]
    recognize_plate = None  # type: ignore[assignment]

__all__ = [
    "CLASS_TO_PLATE_TYPE",
    "VN_PLATE_ALLOWLIST",
    "WARP_SIZES",
    "apply_bottom_hat",
    "apply_clahe",
    "apply_contrast_stretching",
    "apply_gamma_correction",
    "apply_morphology_cleanup",
    "detect_and_warp",
    "isodata_threshold",
    "preprocess_char_for_ocr",
    "preprocess_plate",
    "recognize_char",
    "recognize_chars",
    "recognize_plate",
    "remove_border_noise",
    "segment_characters",
    "sort_char_boxes",
]
