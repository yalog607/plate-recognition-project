"""Script kiểm thử toàn bộ pipeline Mục 1.3 -> 1.2 -> 1.4 -> 1.3 (OCR).

Chạy thử trên tập ảnh test để:
  1. Kiểm tra trực quan từng bước: Warped -> Gray -> Bilateral -> CLAHE -> Binary -> Morphology
     khử đinh ốc & BBox ký tự đánh số thứ tự -> Kết quả OCR.
  2. So sánh nhanh giữa nhánh tách ký tự (`recognize_chars`) và đọc nguyên biển (`recognize_plate`).
  3. Hỗ trợ đổi phương pháp tiền xử lý (`--thresh adaptive|otsu`, `--enhance clahe|hist_eq|blackhat`)
     để kiểm tra luôn cho Mục 2.4 & 2.5.

Cách chạy:
    python scripts/test_muc_1_2_1_4.py --num_samples 12
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.char_segmenter import segment_characters  # noqa: E402
from src.preprocessor import preprocess_plate  # noqa: E402


def _load_gt_plates(img: np.ndarray, label_path: Path) -> list[dict]:
    """Đọc nhãn ground-truth YOLO (hỗ trợ cả bbox 5 số và polygon >= 9 số) từ test/labels/*.txt."""
    if not label_path.is_file():
        return []
    img_h, img_w = img.shape[:2]
    plates: list[dict] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]

        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1 = max(0, int(round((cx - bw / 2.0) * img_w)))
            y1 = max(0, int(round((cy - bh / 2.0) * img_h)))
            x2 = min(img_w, int(round((cx + bw / 2.0) * img_w)))
            y2 = min(img_h, int(round((cy + bh / 2.0) * img_h)))
            corners = None
        else:
            # Định dạng polygon (x1 y1 x2 y2 ... xn yn) chuẩn hóa [0, 1]
            xs = [vals[i] * img_w for i in range(0, len(vals) - 1, 2)]
            ys = [vals[i + 1] * img_h for i in range(0, len(vals) - 1, 2)]
            x1 = max(0, int(round(min(xs))))
            y1 = max(0, int(round(min(ys))))
            x2 = min(img_w, int(round(max(xs))))
            y2 = min(img_h, int(round(max(ys))))
            corners = np.column_stack([xs, ys]).astype(np.float32) if len(xs) == 4 else None

        if x2 <= x1 or y2 <= y1:
            continue
        plate_type = "1_line" if cls_id == 0 else "2_line"
        dst_w, dst_h = (470, 110) if plate_type == "1_line" else (280, 200)
        crop = img[y1:y2, x1:x2].copy()

        if corners is not None:
            s = corners.sum(axis=1)
            d = np.diff(corners, axis=1).ravel()
            ordered = np.array(
                [corners[np.argmin(s)], corners[np.argmin(d)], corners[np.argmax(s)], corners[np.argmax(d)]],
                dtype=np.float32,
            )
            dst_pts = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
            mat = cv2.getPerspectiveTransform(ordered, dst_pts)
            warped = cv2.warpPerspective(img, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
        else:
            warped = cv2.resize(crop, (dst_w, dst_h), interpolation=cv2.INTER_CUBIC)

        plates.append(
            {
                "warped": warped,
                "crop": crop,
                "bbox": (x1, y1, x2, y2),
                "plate_type": plate_type,
                "cls_id": cls_id,
                "conf": 1.0,
            }
        )
    return plates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm thử Mục 1.2 (preprocess_plate) & Mục 1.4 (segment_characters)"
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        default=PROJECT_ROOT.parent / "test" / "images",
        help="Thư mục ảnh test đầu vào",
    )
    parser.add_argument(
        "--yolo_model",
        type=Path,
        default=PROJECT_ROOT / "models" / "best.pt",
        help="Đường dẫn file best.pt",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "test_muc_1_2_1_4",
        help="Thư mục lưu ảnh minh họa từng bước",
    )
    parser.add_argument("--num_samples", type=int, default=12, help="Số ảnh test chạy thử")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng confidence YOLO")
    parser.add_argument(
        "--blur",
        type=str,
        default="bilateral",
        choices=["bilateral", "gaussian", "median", "average", "none"],
    )
    parser.add_argument(
        "--enhance",
        type=str,
        default="clahe",
        choices=["clahe", "hist_eq", "contrast_stretch", "blackhat", "none"],
    )
    parser.add_argument(
        "--thresh",
        type=str,
        default="adaptive",
        choices=["adaptive", "otsu", "isodata", "triangle", "fixed"],
    )
    parser.add_argument(
        "--auto_gamma",
        action="store_true",
        help="Bật tự động chỉnh Gamma cho ảnh tối / lóa",
    )
    parser.add_argument(
        "--skip_ocr",
        action="store_true",
        help="Chỉ kiểm thử 1.2 + 1.4 (bỏ qua EasyOCR để chạy nhanh)",
    )
    parser.add_argument(
        "--use_gt_labels",
        action="store_true",
        help="Dùng nhãn ground-truth test/labels/*.txt thay cho YOLO (khi chưa cài ultralytics)",
    )
    return parser.parse_args()


def save_step_visualization(
    plate: dict,
    pre_debug: dict[str, np.ndarray],
    seg_debug: dict,
    char_imgs: list[np.ndarray],
    ocr_chars_text: str,
    ocr_plate_text: str,
    out_path: Path,
) -> None:
    """Xuất ảnh 2 hàng: hàng 1 hiển thị 6 bước 1.2 & 1.4, hàng 2 hiển thị các ký tự đã tách."""
    fig = plt.figure(figsize=(18, 6.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.35, 1.0])

    panels = [
        (cv2.cvtColor(plate["warped"], cv2.COLOR_BGR2RGB), f"1. Warped ({plate['plate_type']})", None),
        (pre_debug["gray"], "2. Grayscale", "gray"),
        (pre_debug["denoised"], "3. Bilateral Filter", "gray"),
        (pre_debug["enhanced"], "4. CLAHE / Enhance", "gray"),
        (pre_debug["binary"], "5. Binary (1.2)", "gray"),
        (
            cv2.cvtColor(seg_debug["contours_vis"], cv2.COLOR_BGR2RGB),
            f"6. Morph + Seg ({len(char_imgs)} chars)",
            None,
        ),
    ]

    for col, (img, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # Hàng 2: ghép các ảnh ký tự rời (chữ đen nền trắng) theo đúng thứ tự đọc
    ax_chars = fig.add_subplot(gs[1, :])
    if char_imgs:
        target_h = 64
        resized_chars = []
        for ch in char_imgs:
            h, w = ch.shape[:2]
            scale = target_h / max(1.0, float(h))
            new_w = max(8, int(round(w * scale)))
            ch_r = cv2.resize(ch, (new_w, target_h), interpolation=cv2.INTER_CUBIC)
            # Thêm viền xám nhẹ ngăn cách giữa các ký tự
            ch_b = cv2.copyMakeBorder(ch_r, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=220)
            resized_chars.append(ch_b)
        strip = np.hstack(resized_chars)
        ax_chars.imshow(strip, cmap="gray")
    else:
        ax_chars.text(0.5, 0.5, "Không tách được ký tự nào", ha="center", va="center")

    ax_chars.set_title(
        f"Ký tự tách (1.4, black_on_white)  |  OCR từng ký tự: '{ocr_chars_text}'  |  OCR nguyên biển: '{ocr_plate_text}'",
        fontsize=11,
    )
    ax_chars.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    img_paths = sorted(args.images_dir.glob("*.jpg"))[: args.num_samples]
    if not img_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh .jpg nào trong: {args.images_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pre_ms_list: list[float] = []
    seg_ms_list: list[float] = []
    char_counts: list[int] = []
    total_plates = 0

    print(
        f"Đang kiểm thử Mục 1.2 ({args.blur} + {args.enhance} + {args.thresh}) "
        f"& Mục 1.4 trên {len(img_paths)} ảnh..."
    )

    detect_and_warp_fn = None
    if not args.use_gt_labels:
        from src.plate_detector import detect_and_warp as detect_and_warp_fn

    for idx, p in enumerate(img_paths, start=1):
        img = cv2.imread(str(p))
        if img is None:
            continue

        if args.use_gt_labels:
            label_path = args.images_dir.parent / "labels" / f"{p.stem}.txt"
            plates = _load_gt_plates(img, label_path)
        else:
            plates = detect_and_warp_fn(img, model_path=args.yolo_model, conf_thres=args.conf)
        summary_items: list[str] = []

        for j, plate in enumerate(plates):
            total_plates += 1

            t0 = time.perf_counter()
            binary, pre_debug = preprocess_plate(
                plate["warped"],
                blur_method=args.blur,
                enhance_method=args.enhance,
                thresh_method=args.thresh,
                auto_gamma=args.auto_gamma,
                return_debug=True,
            )
            pre_ms_list.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            char_imgs, _, seg_debug = segment_characters(
                binary,
                plate_type=plate["plate_type"],
                return_debug=True,
            )
            seg_ms_list.append((time.perf_counter() - t1) * 1000.0)
            char_counts.append(len(char_imgs))

            if args.skip_ocr:
                ocr_chars_text = "(skip)"
                ocr_plate_text = "(skip)"
            else:
                from src.char_recognizer import recognize_chars, recognize_plate

                chars_pred = recognize_chars(char_imgs)
                ocr_chars_text = "".join(chars_pred)
                ocr_plate_text = recognize_plate(plate["warped"])

            out_file = args.out_dir / f"{p.stem}_plate{j}.png"
            save_step_visualization(
                plate, pre_debug, seg_debug, char_imgs, ocr_chars_text, ocr_plate_text, out_file
            )
            summary_items.append(
                f"{plate['plate_type']}: {len(char_imgs)} chars -> '{ocr_chars_text}'"
            )

        print(
            f"[{idx:02d}/{len(img_paths)}] {p.name}: "
            f"{' | '.join(summary_items) if summary_items else 'không phát hiện biển'}"
        )

    avg_pre = float(np.mean(pre_ms_list)) if pre_ms_list else 0.0
    avg_seg = float(np.mean(seg_ms_list)) if seg_ms_list else 0.0
    avg_chars = float(np.mean(char_counts)) if char_counts else 0.0
    print("\n--- TỔNG KẾT MỤC 1.2 & 1.4 ---")
    print(f"Tổng số biển xử lý: {total_plates}")
    print(f"Số ký tự tách trung bình/biển: {avg_chars:.2f}")
    print(f"Thời gian Mục 1.2 (preprocess_plate) trung bình: {avg_pre:.2f} ms/biển")
    print(f"Thời gian Mục 1.4 (segment_characters) trung bình: {avg_seg:.2f} ms/biển")
    print(f"Ảnh minh họa đã lưu tại: {args.out_dir}")


if __name__ == "__main__":
    main()
