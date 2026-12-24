"""Mục 1.4: Cải tiến — Xử lý hình thái học khử đinh ốc & tách/sắp xếp ký tự biển số 1 dòng / 2 dòng.

Áp dụng trực tiếp các thuật toán trong slide môn Xử lý ảnh số (HCMUTE - MSc. Phù Khắc Anh):
    - hinhthai_tuan05.pdf:
        * Phần tử cấu trúc (Structuring Element): cv2.getStructuringElement (Slide 19-21, 78)
        * Phép Mở ảnh (Opening: f ○ s = (f ⊖ s) ⊕ s): khử nhiễu trắng nhỏ, cắt dải eo hẹp
          nối giữa đinh ốc / khung viền với ký tự (Slide 37-45, 77, 80)
        * Phép Đóng ảnh (Closing: f • s = (f ⊕ s) ⊖ s): sửa nét ký tự bị đứt, lấp lỗ trống nhỏ
          (Slide 47-57, 77-78, 81)
        * Phép Co ảnh (Erosion: f ⊖ s): hỗ trợ tách các ký tự bị dính nhau (Slide 34, 80-81)
        * Thành phần liên thông 8-connected & Đường bao (Contours): cv2.connectedComponentsWithStats,
          cv2.findContours (Slide 11-16, 78, 80-81)
        * Phép toán Logic NOT / Âm bản (Slide 10 Tuần 5 & Slide 14 Lecture 3): cv2.subtract(255, crop)
          để xuất ảnh ký tự theo đúng quy ước `black_on_white` của Mục 1.3 (char_recognizer.py).

Đầu ra bàn giao cho Mục 1.3 (OCR), 1.5 (Web App), 2.2-2.5 (Thực nghiệm) & 3.3 (Báo cáo):
    segment_characters(binary, plate_type="2_line", ...) -> list[np.ndarray] | tuple
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def remove_border_noise(
    binary: np.ndarray,
    margin_ratio: float = 0.025,
) -> np.ndarray:
    """Xóa dải viền ngoài cùng (khung kim loại biển số) để tránh dính vào đinh ốc hoặc ký tự."""
    cleaned = binary.copy()
    h, w = cleaned.shape[:2]
    my = max(1, int(round(h * margin_ratio)))
    mx = max(1, int(round(w * margin_ratio)))
    cleaned[:my, :] = 0
    cleaned[h - my :, :] = 0
    cleaned[:, :mx] = 0
    cleaned[:, w - mx :] = 0
    return cleaned


def apply_morphology_cleanup(
    binary: np.ndarray,
    open_ksize: tuple[int, int] = (3, 3),
    close_ksize: tuple[int, int] = (3, 3),
    clear_border: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Làm sạch ảnh nhị phân bằng Opening (khử nhiễu/cắt cầu đinh ốc) và Closing (nối nét đứt).

    Slide hinhthai_tuan05.pdf:
        - Opening (Slide 37-44, 77): f ○ s = (f ⊖ s) ⊕ s — cắt eo hẹp, khử nhiễu trắng nhỏ.
        - Closing (Slide 47-57, 77, 81): f • s = (f ⊕ s) ⊖ s — hàn gắn nét chữ bị đứt.

    Returns:
        (opened, cleaned)
    """
    img = (binary > 127).astype(np.uint8) * 255
    if clear_border:
        img = remove_border_noise(img)

    # Opening với phần tử cấu trúc hình elip (tròn) giúp cắt eo nối và loại nhiễu đốm hiệu quả
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, open_ksize)
    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, k_open, iterations=1)

    # Closing nhẹ để khôi phục các nét đứt trong ký tự (Bài 3, Slide 81)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, close_ksize)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close, iterations=1)
    return opened, cleaned


def _split_touching_box(
    binary: np.ndarray,
    box: tuple[int, int, int, int],
    max_aspect: float,
) -> list[tuple[int, int, int, int]]:
    """Tách 2 ký tự bị dính nhau bằng phép chiếu dọc (Vertical Projection) kết hợp Erosion."""
    x, y, w, h = box
    if h <= 0 or (w / float(h)) <= max_aspect:
        return [box]

    roi = binary[y : y + h, x : x + w]
    # Co ảnh nhẹ theo phương ngang (Slide 34 & 81) để làm rõ khe hở giữa 2 ký tự dính nhau
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    eroded = cv2.erode(roi, k_v, iterations=1)

    # Tính tổng pixel trắng theo từng cột trong vùng giữa [30%, 70%] bề rộng
    col_sums = (eroded > 0).sum(axis=0)
    left = max(1, int(w * 0.30))
    right = min(w - 1, int(w * 0.70))
    if right <= left:
        return [box]

    split_offset = left + int(np.argmin(col_sums[left:right]))
    if split_offset <= 2 or (w - split_offset) <= 2:
        return [box]

    left_box = (x, y, split_offset, h)
    right_box = (x + split_offset, y, w - split_offset, h)
    return [left_box, right_box]


def _remove_nested_boxes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Loại bỏ các box nằm lọt bên trong box khác (tránh lấy nhầm lỗ trong chữ 0, 8, A, B, D, P)."""
    kept: list[tuple[int, int, int, int]] = []
    for i, (x1, y1, w1, h1) in enumerate(boxes):
        is_inside = False
        for j, (x2, y2, w2, h2) in enumerate(boxes):
            if i == j:
                continue
            if x1 >= x2 - 2 and y1 >= y2 - 2 and (x1 + w1) <= (x2 + w2 + 2) and (y1 + h1) <= (y2 + h2 + 2):
                if (w2 * h2) > (w1 * h1):
                    is_inside = True
                    break
        if not is_inside:
            kept.append((x1, y1, w1, h1))
    return kept


def _is_bolt_or_artifact(
    box: tuple[int, int, int, int],
    area: int,
    plate_h: int,
    plate_w: int,
    h_median: float,
) -> bool:
    """Nhận diện đinh ốc (rivet/bolt), dấu gạch ngang, dấu chấm hoặc mảnh viền còn sót."""
    x, y, w, h = box
    aspect = w / max(1.0, float(h))
    fill_ratio = area / max(1.0, float(w * h))

    # 1. Quá thấp so với chiều cao trung vị ký tự -> đinh ốc, dấu chấm '.', dấu gạch '-'
    if h < 0.62 * h_median:
        return True

    # 2. Đinh ốc tròn đặc thường nằm gần mép trên/dưới hoặc góc, hình gần vuông & đặc (fill cao)
    near_top_or_bottom = (y < 0.12 * plate_h) or ((y + h) > 0.88 * plate_h)
    if near_top_or_bottom and h < 0.80 * h_median and 0.65 <= aspect <= 1.45 and fill_ratio > 0.72:
        return True

    # 3. Dải viền mảnh sát mép trái/phải (khung kim loại bị cắt dở sau clear_border)
    near_side_edge = (x <= 8) or ((x + w) >= plate_w - 8)
    if near_side_edge and aspect < 0.24 and w < 0.065 * plate_w:
        return True

    return False


def sort_char_boxes(
    boxes: list[tuple[int, int, int, int]],
    plate_type: str,
    plate_h: int,
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Sắp xếp danh sách bounding box ký tự theo đúng thứ tự đọc (trái->phải, trên->dưới).

    Returns:
        (sorted_boxes, row_indices) trong đó `row_indices` là 0 (dòng trên / 1 dòng) hoặc 1 (dòng dưới).
    """
    if not boxes:
        return [], []

    if plate_type == "1_line":
        ordered = sorted(boxes, key=lambda b: b[0])
        return ordered, [0] * len(ordered)

    # Biển 2 dòng: chia 2 hàng dựa vào tâm dọc cy = y + h / 2
    centers_y = [b[1] + b[3] / 2.0 for b in boxes]
    cy_min, cy_max = min(centers_y), max(centers_y)

    # Nếu khoảng cách giữa hàng cao nhất và thấp nhất đủ lớn (> 22% chiều cao biển)
    # dùng trung điểm (cy_min + cy_max) / 2 để chống lệch dọc; ngược lại dùng giữa ảnh.
    if (cy_max - cy_min) > 0.22 * plate_h:
        y_split = (cy_min + cy_max) / 2.0
    else:
        y_split = plate_h / 2.0

    top_row = sorted([b for b in boxes if (b[1] + b[3] / 2.0) < y_split], key=lambda b: b[0])
    bottom_row = sorted([b for b in boxes if (b[1] + b[3] / 2.0) >= y_split], key=lambda b: b[0])

    sorted_boxes = top_row + bottom_row
    row_indices = [0] * len(top_row) + [1] * len(bottom_row)
    return sorted_boxes, row_indices


def segment_characters(
    binary: np.ndarray,
    plate_type: str = "2_line",
    *,
    use_morphology: bool = True,
    open_ksize: tuple[int, int] = (3, 3),
    close_ksize: tuple[int, int] = (3, 3),
    clear_border: bool = True,
    split_touching: bool = True,
    char_pad: int = 2,
    return_bboxes: bool = False,
    return_debug: bool = False,
) -> list[np.ndarray] | tuple[Any, ...]:
    """Khử đinh ốc bằng hình thái học, tách và sắp xếp từng ký tự rời từ ảnh nhị phân biển số.

    Args:
        binary: Ảnh nhị phân từ Mục 1.2 (`preprocess_plate`), quy ước chữ trắng (255) nền đen (0).
        plate_type: Loại biển số từ Mục 1.3 (`"1_line"` hoặc `"2_line"`).
        use_morphology: Bật/tắt Opening + Closing (hữu ích khi chạy Ablation Study Mục 2.5).
        open_ksize: Kích thước phần tử cấu trúc cho phép Mở (Opening).
        close_ksize: Kích thước phần tử cấu trúc cho phép Đóng (Closing).
        clear_border: Xóa dải viền khung ngoài cùng trước khi tìm thành phần liên thông.
        split_touching: Tự động tách đôi khi 2 ký tự dính nhau.
        char_pad: Viền đệm (pixel) khi cắt từng ảnh ký tự.
        return_bboxes: Nếu True (và `return_debug=False`), trả về `(char_imgs, bboxes)`.
        return_debug: Nếu True, trả về `(char_imgs, bboxes, debug_dict)` cho App (1.5) & Báo cáo (3.3).

    Returns:
        - `char_imgs`: Danh sách ảnh ký tự rời định dạng **chữ đen nền trắng (`black_on_white`)**
          khớp trực tiếp với `recognize_chars()` ở Mục 1.3.
        - `bboxes` (nếu yêu cầu): Danh sách `(x, y, w, h)` theo đúng thứ tự đọc.
        - `debug_dict` (nếu yêu cầu): `opened`, `cleaned`, `contours_vis`, `removed_boxes`, `row_indices`.
    """
    if binary is None or not isinstance(binary, np.ndarray) or binary.size == 0:
        raise ValueError("Ảnh nhị phân đầu vào không hợp lệ (None hoặc rỗng).")

    if binary.ndim == 3:
        binary = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)

    plate_h, plate_w = binary.shape[:2]
    plate_area = float(plate_h * plate_w)

    # Bước 1: Hình thái học làm sạch nhiễu & cắt eo nối đinh ốc (hinhthai_tuan05.pdf)
    if use_morphology:
        opened, cleaned = apply_morphology_cleanup(
            binary,
            open_ksize=open_ksize,
            close_ksize=close_ksize,
            clear_border=clear_border,
        )
    else:
        img_bin = (binary > 127).astype(np.uint8) * 255
        opened = remove_border_noise(img_bin) if clear_border else img_bin
        cleaned = opened.copy()

    # Ngưỡng hình học thô theo loại biển số chuẩn VN (470x110 cho 1_line, 280x200 cho 2_line)
    if plate_type == "1_line":
        min_h_ratio, max_h_ratio = 0.35, 0.92
        max_single_aspect = 0.92
    else:
        min_h_ratio, max_h_ratio = 0.20, 0.56
        max_single_aspect = 0.88

    min_h = max(10, int(round(plate_h * min_h_ratio)))
    max_h = int(round(plate_h * max_h_ratio))
    min_w = max(3, int(round(plate_w * 0.015)))
    max_w = int(round(plate_w * 0.35))
    min_area = max(25, int(round(plate_area * 0.002)))

    # Bước 2: Tìm thành phần liên thông 8-connected (Slide 13-14, hinhthai_tuan05.pdf)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

    raw_candidates: list[tuple[tuple[int, int, int, int], int]] = []
    removed_boxes: list[tuple[int, int, int, int]] = []

    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        box = (x, y, w, h)

        aspect = w / max(1.0, float(h))
        fill_ratio = area / max(1.0, float(w * h))

        # Lọc sơ bộ: loại nhiễu quá nhỏ, khung viền quá lớn, nét quá mảnh/đặc bất thường
        if (
            h < min_h
            or h > max_h
            or w < min_w
            or w > max_w
            or area < min_area
            or aspect < 0.10
            or aspect > 1.85
            or fill_ratio < 0.12
            or fill_ratio > 0.95
        ):
            if area >= 15:
                removed_boxes.append(box)
            continue

        if split_touching and aspect > max_single_aspect:
            sub_boxes = _split_touching_box(cleaned, box, max_aspect=max_single_aspect)
            for sb in sub_boxes:
                sx, sy, sw, sh = sb
                sub_area = int((cleaned[sy : sy + sh, sx : sx + sw] > 0).sum())
                raw_candidates.append((sb, sub_area))
        else:
            raw_candidates.append((box, area))

    # Bước 3: Lọc đinh ốc / dấu chấm / dấu gạch dựa trên chiều cao trung vị các ký tự chính
    final_boxes: list[tuple[int, int, int, int]] = []
    if raw_candidates:
        heights = sorted([b[3] for b, _ in raw_candidates], reverse=True)
        # Dùng top 70% box cao nhất để ước lượng chiều cao ký tự chuẩn (tránh bị đinh ốc kéo tụt)
        top_k = max(1, int(round(len(heights) * 0.70)))
        h_median = float(np.median(heights[:top_k]))

        for box, area in raw_candidates:
            if _is_bolt_or_artifact(box, area, plate_h, plate_w, h_median):
                removed_boxes.append(box)
            else:
                final_boxes.append(box)

        final_boxes = _remove_nested_boxes(final_boxes)

    # Bước 4: Sắp xếp thứ tự ký tự (1 dòng: trái->phải; 2 dòng: dòng trên -> dòng dưới)
    sorted_boxes, row_indices = sort_char_boxes(final_boxes, plate_type, plate_h)

    # Bước 5: Cắt ảnh từng ký tự và đảo âm bản (Slide 10 Tuần 5 & Slide 14 Lecture 3)
    # sang quy ước chữ đen nền trắng (black_on_white) để đưa thẳng vào recognize_chars()
    char_imgs: list[np.ndarray] = []
    for x, y, w, h in sorted_boxes:
        x1 = max(0, x - char_pad)
        y1 = max(0, y - char_pad)
        x2 = min(plate_w, x + w + char_pad)
        y2 = min(plate_h, y + h + char_pad)
        crop_white_on_black = cleaned[y1:y2, x1:x2]
        crop_black_on_white = cv2.subtract(255, crop_white_on_black)
        char_imgs.append(crop_black_on_white)

    if return_debug:
        vis = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
        # Vẽ khung đỏ nét mảnh cho đinh ốc / nhiễu bị loại
        for rx, ry, rw, rh in removed_boxes:
            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 0, 220), 1)
        # Vẽ khung xanh lá (dòng 1) / vàng cam (dòng 2) kèm số thứ tự đọc
        for idx, ((x, y, w, h), row_id) in enumerate(zip(sorted_boxes, row_indices), start=1):
            color = (0, 255, 0) if row_id == 0 else (0, 200, 255)
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                vis,
                str(idx),
                (x, max(12, y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        debug = {
            "opened": opened,
            "cleaned": cleaned,
            "contours_vis": vis,
            "removed_boxes": removed_boxes,
            "row_indices": row_indices,
        }
        return char_imgs, sorted_boxes, debug

    if return_bboxes:
        return char_imgs, sorted_boxes

    return char_imgs
