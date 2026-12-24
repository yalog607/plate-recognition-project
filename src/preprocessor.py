"""Mục 1.2: Tiền xử lý & tăng cường ảnh biển số xe (Pre-processing & Enhancement).

Áp dụng trực tiếp các thuật toán trong slide môn Xử lý ảnh số (HCMUTE - MSc. Phù Khắc Anh):
    - gioi_thieu_opencv.pdf: Chuyển ảnh xám (cv2.cvtColor), lọc làm mờ (blur/Gaussian/Median),
      phân ngưỡng nhị phân (cv2.threshold).
    - lecture03_spatial.pdf (Section 3.2 & 3.3):
        * Biến đổi âm bản (Image Negatives: s = 255 - r, cv2.subtract)
        * Biến đổi lũy thừa Gamma (Power-law: s = c * r^gamma qua cv2.LUT)
        * Kéo giãn tương phản tuyến tính từng đoạn (Contrast Stretching qua cv2.LUT)
        * Cân bằng Histogram toàn cục (cv2.equalizeHist) & cục bộ CLAHE (cv2.createCLAHE)
    - hinhthai_tuan05.pdf (Slide 71, 75):
        * Biến đổi Bottom-Hat / Black-Hat: B_hat(f) = (f • s) - f để làm nổi chữ tối trên nền
          sáng không đồng đều, kết hợp phân ngưỡng Otsu.
    - xu-ly-anh_phanvung_anh.pdf (Chương 10 - Phân vùng ảnh):
        * Phân ngưỡng toàn cục tối ưu Otsu (Slide 18-21, 31, 34): cv2.THRESH_OTSU
        * Thuật toán Đẳng liệu IsoData / Ridler-Calvard (Slide 22-26, 31, 34): tự cài đặt
        * Thuật toán Tam giác Triangle (Slide 14, 28): cv2.THRESH_TRIANGLE
        * Phân ngưỡng cục bộ / biến thiên Adaptive Thresholding (Slide 56): cv2.adaptiveThreshold

Đầu ra bàn giao cho Mục 1.4, 1.5, 2.4, 2.5, 3.3:
    preprocess_plate(plate_bgr, ..., return_debug=False) -> binary | (binary, debug_dict)

Quy ước ảnh nhị phân đầu ra của Mục 1.2:
    - Chữ trắng (255) trên nền đen (0) để sẵn sàng cho phép toán hình thái học (Opening/Closing)
      và tìm thành phần liên thông / đường bao ở Mục 1.4.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR/BGRA sang ảnh mức xám 8-bit (gioi_thieu_opencv.pdf, Slide 12)."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ (None hoặc rỗng).")

    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = image[:, :, 0].copy()

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def apply_gamma_correction(gray: np.ndarray, gamma: float) -> np.ndarray:
    """Biến đổi lũy thừa (Power-law / Gamma): s = 255 * (r / 255)^gamma dùng cv2.LUT.

    Slide Lecture 3 (Section 3.2, Slide 25-29 & 69):
        - gamma < 1.0: mở rộng dải mức xám vùng tối (cứu ảnh chụp thiếu sáng/ban đêm).
        - gamma > 1.0: nén vùng sáng (cứu ảnh bị chói/lóa đèn).
    """
    if gamma <= 0:
        raise ValueError(f"Tham số gamma phải > 0, nhận được: {gamma}")
    if abs(gamma - 1.0) < 1e-3:
        return gray.copy()

    table = np.array(
        [np.clip(round(((i / 255.0) ** gamma) * 255.0), 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(gray, table)


def estimate_auto_gamma(gray: np.ndarray) -> float:
    """Tự động ước lượng gamma dựa trên độ sáng trung bình (Slide 27, Lecture 3)."""
    mean_val = float(gray.mean())
    if mean_val < 85.0:
        # Ảnh tối: mở rộng vùng tối (gamma trong khoảng 0.45 - 0.80)
        return float(np.clip(0.45 + (mean_val / 85.0) * 0.35, 0.45, 0.80))
    if mean_val > 195.0:
        # Ảnh quá sáng / lóa: giảm độ chói (gamma trong khoảng 1.20 - 1.80)
        return float(np.clip(1.20 + ((mean_val - 195.0) / 60.0) * 0.60, 1.20, 1.80))
    return 1.0


def apply_contrast_stretching(
    gray: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """Kéo giãn độ tương phản tuyến tính từng đoạn qua cv2.LUT (Lecture 3, Slide 31-32, 74)."""
    r1 = float(np.percentile(gray, low_percentile))
    r2 = float(np.percentile(gray, high_percentile))
    if r2 - r1 < 1.0:
        return gray.copy()

    r = np.arange(256, dtype=np.float32)
    lut = np.clip((r - r1) * 255.0 / (r2 - r1), 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(gray, lut)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Cân bằng Histogram thích ứng cục bộ CLAHE (Lecture 3, Slide 70 & 75)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_bottom_hat(
    gray: np.ndarray,
    kernel_size: tuple[int, int] = (15, 15),
) -> np.ndarray:
    """Biến đổi hình thái Bottom-Hat: B_hat(f) = (f • s) - f (Tuần 5, Slide 71 & 75).

    Giữ lại các chi tiết tối (chữ đen) trên nền sáng có ánh sáng không đồng đều / bóng đổ.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)


def isodata_threshold(
    gray: np.ndarray,
    delta_t: float = 0.5,
    max_iter: int = 100,
) -> tuple[float, np.ndarray]:
    """Thuật toán phân ngưỡng Đẳng liệu IsoData / Ridler-Calvard (phanvung_anh.pdf, Slide 22-26, 31, 34).

    Các bước theo đúng slide:
        1. Khởi tạo ngưỡng t_0 = mức xám trung bình toàn ảnh.
        2. Chia ảnh thành 2 nhóm: G1 = {pixel <= t_k} và G2 = {pixel > t_k}.
        3. Tính mức xám trung bình mu_1(t_k) của G1 và mu_2(t_k) của G2.
        4. Cập nhật t_{k+1} = (mu_1 + mu_2) / 2.
        5. Lặp đến khi |t_{k+1} - t_k| < delta_t (hội tụ).

    Returns:
        (t_opt, binary_inv) với `binary_inv` có chữ trắng (255), nền đen (0).
    """
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = float(hist.sum())
    if total <= 0:
        return 127.0, np.zeros_like(gray, dtype=np.uint8)

    p = hist / total
    levels = np.arange(256, dtype=np.float64)
    t_curr = float((levels * p).sum())

    for _ in range(max_iter):
        k = int(np.clip(np.floor(t_curr), 0, 254))
        w1 = float(p[: k + 1].sum())
        w2 = float(p[k + 1 :].sum())
        if w1 <= 1e-12 or w2 <= 1e-12:
            break

        mu1 = float((levels[: k + 1] * p[: k + 1]).sum() / w1)
        mu2 = float((levels[k + 1 :] * p[k + 1 :]).sum() / w2)
        t_next = 0.5 * (mu1 + mu2)

        if abs(t_next - t_curr) < delta_t:
            t_curr = t_next
            break
        t_curr = t_next

    t_int = int(round(t_curr))
    _, binary = cv2.threshold(gray, t_int, 255, cv2.THRESH_BINARY_INV)
    return float(t_curr), binary


def _ensure_odd(val: int, minimum: int = 3) -> int:
    v = max(minimum, int(val))
    return v if v % 2 == 1 else v + 1


def preprocess_plate(
    plate_bgr: np.ndarray,
    *,
    blur_method: str = "bilateral",
    enhance_method: str = "clahe",
    thresh_method: str = "adaptive",
    auto_gamma: bool = False,
    gamma: float | None = None,
    bilateral_d: int = 9,
    bilateral_sigma_color: float = 75.0,
    bilateral_sigma_space: float = 75.0,
    clahe_clip: float = 2.5,
    clahe_grid: tuple[int, int] = (8, 8),
    adaptive_block_size: int = 21,
    adaptive_c: int = 10,
    return_debug: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Tiền xử lý và tăng cường ảnh biển số đã nắn phẳng (Mục 1.2).

    Pipeline mặc định (khớp Lộ trình Mục 1.2 & Slide Lecture 3):
        Grayscale -> [Gamma (tùy chọn)] -> Bilateral Filter -> CLAHE -> Adaptive Thresholding

    Hỗ trợ đổi thuật toán linh hoạt cho Mục 2.4 (So sánh Baseline) & Mục 2.5 (Ablation Study):
        - blur_method: "bilateral" (mặc định) | "gaussian" | "median" | "average" | "none"
        - enhance_method: "clahe" (mặc định) | "hist_eq" | "contrast_stretch" | "blackhat" | "none"
        - thresh_method: "adaptive" (mặc định) | "otsu" | "isodata" | "triangle" | "fixed"

    Args:
        plate_bgr: Ảnh biển số đầu vào (BGR hoặc Grayscale, thường lấy từ `plate["warped"]`).
        blur_method: Bộ lọc làm mịn miền không gian.
        enhance_method: Kỹ thuật tăng cường độ tương phản / xử lý histogram.
        thresh_method: Phương pháp phân ngưỡng nhị phân.
        auto_gamma: Tự động chỉnh Gamma khi ảnh quá tối hoặc bị lóa.
        gamma: Chỉ định hệ số gamma cố định (ưu tiên hơn `auto_gamma` nếu khác None).
        bilateral_d, bilateral_sigma_color, bilateral_sigma_space: Tham số Bilateral Filter.
        clahe_clip, clahe_grid: Tham số CLAHE (`clipLimit`, `tileGridSize`).
        adaptive_block_size, adaptive_c: Tham số Adaptive Thresholding.
        return_debug: Nếu True, trả về `(binary, debug_images)` phục vụ App (1.5) & Báo cáo (3.3).

    Returns:
        `binary` (ảnh nhị phân uint8, chữ trắng 255 nền đen 0) nếu `return_debug=False`;
        ngược lại trả về `(binary, debug)` với các khóa `gray`, `gamma`, `denoised`, `enhanced`, `binary`.
    """
    # Bước 1: Chuyển ảnh xám (gioi_thieu_opencv.pdf, Slide 12)
    gray = to_grayscale(plate_bgr)

    # Bước 1b (tùy chọn): Hiệu chỉnh Gamma cho ảnh tối / lóa (Lecture 3, Slide 25-29)
    if gamma is not None:
        gamma_img = apply_gamma_correction(gray, gamma)
    elif auto_gamma:
        gamma_img = apply_gamma_correction(gray, estimate_auto_gamma(gray))
    else:
        gamma_img = gray

    # Bước 2: Lọc nhiễu miền không gian (gioi_thieu_opencv.pdf Slide 16-17 & Lộ trình 1.2)
    blur_key = blur_method.lower()
    if blur_key == "bilateral":
        denoised = cv2.bilateralFilter(
            gamma_img,
            d=bilateral_d,
            sigmaColor=bilateral_sigma_color,
            sigmaSpace=bilateral_sigma_space,
        )
    elif blur_key == "gaussian":
        denoised = cv2.GaussianBlur(gamma_img, (5, 5), 0)
    elif blur_key == "median":
        denoised = cv2.medianBlur(gamma_img, 5)
    elif blur_key == "average":
        denoised = cv2.blur(gamma_img, (5, 5))
    elif blur_key == "none":
        denoised = gamma_img.copy()
    else:
        raise ValueError(f"blur_method không hỗ trợ: {blur_method!r}")

    # Bước 3: Tăng cường tương phản / xử lý Histogram (Lecture 3 Slide 31-75 & Tuần 5 Slide 75)
    enh_key = enhance_method.lower()
    if enh_key == "clahe":
        enhanced = apply_clahe(denoised, clip_limit=clahe_clip, tile_grid_size=clahe_grid)
    elif enh_key == "hist_eq":
        enhanced = cv2.equalizeHist(denoised)
    elif enh_key == "contrast_stretch":
        enhanced = apply_contrast_stretching(denoised)
    elif enh_key == "blackhat":
        # Bottom-Hat cho ra chữ SÁNG trên nền TỐI; đảo âm bản (Slide 14, Lecture 3) để đồng nhất
        # đầu vào (chữ tối nền sáng) cho bước phân ngưỡng THRESH_BINARY_INV bên dưới.
        bhat = apply_bottom_hat(denoised)
        enhanced = cv2.subtract(255, bhat)
    elif enh_key == "none":
        enhanced = denoised.copy()
    else:
        raise ValueError(f"enhance_method không hỗ trợ: {enhance_method!r}")

    # Bước 4: Nhị phân hóa — chữ trắng (255), nền đen (0)
    thr_key = thresh_method.lower()
    if thr_key == "adaptive":
        block = _ensure_odd(adaptive_block_size, minimum=3)
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            adaptive_c,
        )
    elif thr_key == "otsu":
        _, binary = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    elif thr_key == "isodata":
        _, binary = isodata_threshold(enhanced)
    elif thr_key == "triangle":
        _, binary = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_TRIANGLE
        )
    elif thr_key == "fixed":
        _, binary = cv2.threshold(enhanced, 127, 255, cv2.THRESH_BINARY_INV)
    else:
        raise ValueError(f"thresh_method không hỗ trợ: {thresh_method!r}")

    if return_debug:
        debug = {
            "gray": gray,
            "gamma": gamma_img,
            "denoised": denoised,
            "enhanced": enhanced,
            "binary": binary,
        }
        return binary, debug

    return binary
