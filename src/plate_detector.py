"""Mục 1.3 (Phần A): Phát hiện biển số bằng YOLOv8 và nắn góc Perspective Transform.

Đầu ra bàn giao cho pipeline (Mục 1.2, 1.4, 1.5, 2.2):
    detect_and_warp(image, model_path="models/best.pt", ...) -> list[dict]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

# Nghĩa lớp đã chốt từ tập huấn luyện best.pt
CLASS_TO_PLATE_TYPE: dict[int, str] = {
    0: "1_line",  # Biển số 1 dòng (ô tô biển dài)
    1: "2_line",  # Biển số 2 dòng (xe máy / ô tô biển vuông)
}

# Kích thước ảnh đầu ra chuẩn theo tỷ lệ biển số Việt Nam
WARP_SIZES: dict[str, tuple[int, int]] = {
    "1_line": (470, 110),  # Tỷ lệ ~4.27:1
    "2_line": (280, 200),  # Tỷ lệ ~1.40:1
}

_MODEL_CACHE: dict[str, YOLO] = {}


def _get_yolo_model(model_path: str | Path) -> YOLO:
    """Load và cache mô hình YOLOv8 để không phải nạp lại trên mỗi lần gọi."""
    resolved = str(Path(model_path).resolve())
    if resolved not in _MODEL_CACHE:
        if not Path(resolved).is_file():
            raise FileNotFoundError(f"Không tìm thấy file trọng số YOLO: {resolved}")
        _MODEL_CACHE[resolved] = YOLO(resolved)
    return _MODEL_CACHE[resolved]


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm bất kỳ theo thứ tự chuẩn: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # Top-Left: x + y nhỏ nhất
    ordered[2] = pts[np.argmax(s)]  # Bottom-Right: x + y lớn nhất

    d = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(d)]  # Top-Right: y - x nhỏ nhất
    ordered[3] = pts[np.argmax(d)]  # Bottom-Left: y - x lớn nhất

    return ordered


def _extract_contours(gray: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Tạo bản đồ cạnh và trích xuất contour biên biển số trong ROI."""
    blur = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Cách 1: Canny + Morphological Close để nối viền bị đứt
    edges = cv2.Canny(blur, 50, 150)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        return list(contours), closed

    # Cách 2 (dự phòng khi ảnh thiếu tương phản): Adaptive Threshold + Close
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    closed_alt = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours_alt, _ = cv2.findContours(
        closed_alt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return list(contours_alt), closed_alt


def find_plate_corners(
    roi_bgr: np.ndarray,
    min_area_ratio: float = 0.20,
    return_debug: bool = False,
) -> tuple[np.ndarray | None, str, dict[str, np.ndarray]]:
    """Tìm 4 góc biển số bên trong vùng ROI với 3 cấp độ dự phòng an toàn.

    Returns:
        (corners_roi, warp_method, debug_images)
        - corners_roi: mảng (4, 2) float32 theo thứ tự [TL, TR, BR, BL] trong hệ tọa độ ROI, hoặc None.
        - warp_method: "quad" | "min_area_rect" | "fallback_crop"
        - debug_images: dict ảnh trung gian (rỗng nếu return_debug=False).
    """
    h, w = roi_bgr.shape[:2]
    roi_area = float(h * w)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    contours, edge_map = _extract_contours(gray)

    # Lọc các contour đủ lớn và sắp xếp giảm dần theo diện tích
    valid_contours = [
        cnt for cnt in contours if cv2.contourArea(cnt) >= min_area_ratio * roi_area
    ]
    valid_contours.sort(key=cv2.contourArea, reverse=True)

    corners: np.ndarray | None = None
    warp_method = "fallback_crop"
    best_contour: np.ndarray | None = valid_contours[0] if valid_contours else None

    # Cấp 1: Tìm đa giác lồi 4 đỉnh bằng approxPolyDP
    for cnt in valid_contours[:5]:
        peri = cv2.arcLength(cnt, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                if cv2.contourArea(approx) >= min_area_ratio * roi_area:
                    corners = order_corners(approx)
                    warp_method = "quad"
                    best_contour = cnt
                    break
        if corners is not None:
            break

    # Cấp 2: Nếu không tìm được tứ giác sạch, dùng hình chữ nhật xoay nhỏ nhất (minAreaRect)
    if corners is None and best_contour is not None:
        rect = cv2.minAreaRect(best_contour)
        box = cv2.boxPoints(rect)
        corners = order_corners(box)
        warp_method = "min_area_rect"

    debug: dict[str, np.ndarray] = {}
    if return_debug:
        contour_vis = roi_bgr.copy()
        if best_contour is not None:
            cv2.drawContours(contour_vis, [best_contour], -1, (0, 255, 0), 2)

        corners_vis = roi_bgr.copy()
        if corners is not None:
            pts_int = corners.astype(np.int32)
            cv2.polylines(corners_vis, [pts_int], True, (0, 255, 255), 2)
            labels = ("TL", "TR", "BR", "BL")
            for idx, (x, y) in enumerate(pts_int):
                cv2.circle(corners_vis, (int(x), int(y)), 4, (0, 0, 255), -1)
                cv2.putText(
                    corners_vis,
                    labels[idx],
                    (int(x) + 3, int(y) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

        debug = {
            "edges": edge_map,
            "contour_overlay": contour_vis,
            "corners_overlay": corners_vis,
        }

    return corners, warp_method, debug


def warp_plate(
    roi_bgr: np.ndarray,
    corners: np.ndarray | None,
    plate_type: str,
) -> np.ndarray:
    """Thực hiện biến đổi phối cảnh (Perspective Transform) về kích thước biển chuẩn."""
    dst_w, dst_h = WARP_SIZES.get(plate_type, WARP_SIZES["2_line"])

    if corners is None:
        return cv2.resize(roi_bgr, (dst_w, dst_h), interpolation=cv2.INTER_CUBIC)

    dst_pts = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_pts)
    warped = cv2.warpPerspective(
        roi_bgr,
        matrix,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def detect_and_warp(
    image: np.ndarray,
    model_path: str | Path = "models/best.pt",
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    pad_ratio: float = 0.05,
    return_debug: bool = False,
) -> list[dict[str, Any]]:
    """Phát hiện toàn bộ biển số trong ảnh và nắn phẳng bằng Perspective Transform.

    Args:
        image: Ảnh đầu vào định dạng BGR (OpenCV).
        model_path: Đường dẫn tới file trọng số YOLOv8 (`models/best.pt`).
        conf_thres: Ngưỡng confidence tối thiểu.
        iou_thres: Ngưỡng IoU cho NMS.
        pad_ratio: Tỷ lệ mở rộng bbox để không bị cắt góc biển số khi nghiêng.
        return_debug: Nếu True, trả thêm ảnh trung gian phục vụ Demo (1.5) & Báo cáo (3.3).

    Returns:
        Danh sách dict (sắp xếp theo conf giảm dần), mỗi phần tử gồm:
            warped, crop, bbox, corners, warp_method, cls_id, plate_type, conf [, debug].
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ (None hoặc rỗng).")

    img_h, img_w = image.shape[:2]
    model = _get_yolo_model(model_path)
    result = model.predict(
        source=image, conf=conf_thres, iou=iou_thres, verbose=False
    )[0]

    if result.boxes is None or len(result.boxes) == 0:
        return []

    xyxy_list = result.boxes.xyxy.cpu().numpy()
    conf_list = result.boxes.conf.cpu().numpy()
    cls_list = result.boxes.cls.cpu().numpy().astype(int)

    # Sắp xếp giảm dần theo độ tin cậy
    order = np.argsort(-conf_list)
    outputs: list[dict[str, Any]] = []

    for idx in order:
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy_list[idx]]
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        cls_id = int(cls_list[idx])
        conf = float(conf_list[idx])
        plate_type = CLASS_TO_PLATE_TYPE.get(
            cls_id, "1_line" if (x2 - x1) / max(1, (y2 - y1)) > 2.2 else "2_line"
        )

        # Ảnh crop thô từ bbox YOLO (dùng cho so sánh baseline ở Mục 2.4 / 2.5)
        raw_crop = image[y1:y2, x1:x2].copy()

        # Mở rộng nhẹ ROI để giữ trọn 4 góc khi biển nghiêng
        pad_x = int(round((x2 - x1) * pad_ratio))
        pad_y = int(round((y2 - y1) * pad_ratio))
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(img_w, x2 + pad_x)
        py2 = min(img_h, y2 + pad_y)
        padded_roi = image[py1:py2, px1:px2]

        corners_roi, warp_method, debug = find_plate_corners(
            padded_roi, return_debug=return_debug
        )
        warped = warp_plate(padded_roi, corners_roi, plate_type)

        # Quy đổi 4 góc về tọa độ trên ảnh gốc để dễ vẽ overlay ở Web App
        corners_img = (
            corners_roi + np.array([px1, py1], dtype=np.float32)
            if corners_roi is not None
            else None
        )

        item: dict[str, Any] = {
            "warped": warped,
            "crop": raw_crop,
            "bbox": (x1, y1, x2, y2),
            "corners": corners_img,
            "warp_method": warp_method,
            "cls_id": cls_id,
            "plate_type": plate_type,
            "conf": conf,
        }
        if return_debug:
            item["debug"] = debug

        outputs.append(item)

    return outputs
