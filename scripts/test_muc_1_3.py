"""Script kiểm thử nhanh Mục 1.3: detect_and_warp() + EasyOCR (recognize_plate & recognize_char).

Chạy thử trên tập ảnh test để:
  1. Kiểm tra trực quan kết quả phát hiện + tìm 4 góc + nắn phẳng + đọc biển số (lưu ảnh so sánh).
  2. Thống kê tỷ lệ phương pháp warp (quad / min_area_rect / fallback_crop) và thời gian ms/ảnh.
  3. Kiểm thử nhanh recognize_char() trên ảnh ký tự rời mẫu (chữ đen nền trắng).

Cách chạy:
    python scripts/test_muc_1_3.py --num_samples 12
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.char_recognizer import recognize_char, recognize_plate  # noqa: E402
from src.plate_detector import detect_and_warp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm thử Mục 1.3 (detect_and_warp + EasyOCR)")
    parser.add_argument(
        "--images_dir",
        type=Path,
        default=PROJECT_ROOT / "Vietnam License Plate.v2i.yolo26" / "test" / "images",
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
        default=PROJECT_ROOT / "runs" / "test_muc_1_3",
        help="Thư mục lưu ảnh trực quan kết quả",
    )
    parser.add_argument("--num_samples", type=int, default=12, help="Số ảnh test chạy thử")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng confidence YOLO")
    return parser.parse_args()


def save_plate_comparison(
    img_bgr: np.ndarray,
    plate: dict,
    ocr_text: str,
    ocr_conf: float,
    out_path: Path,
) -> None:
    """Lưu hình 4 khung: Ảnh gốc + bbox/4 góc | Crop thô | Edges | Biển đã nắn phẳng + OCR."""
    vis = img_bgr.copy()
    x1, y1, x2, y2 = plate["bbox"]
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if plate["corners"] is not None:
        pts = plate["corners"].astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 255), 2)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    axes[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"YOLO ({plate['plate_type']}, {plate['conf']:.2f})")

    axes[1].imshow(cv2.cvtColor(plate["crop"], cv2.COLOR_BGR2RGB))
    axes[1].set_title("Crop thô")

    edges = plate["debug"]["edges"]
    axes[2].imshow(edges, cmap="gray")
    axes[2].set_title(f"Edges ({plate['warp_method']})")

    axes[3].imshow(cv2.cvtColor(plate["warped"], cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"OCR: {ocr_text or '(trống)'} ({ocr_conf:.2f})")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    img_paths = sorted(args.images_dir.glob("*.jpg"))[: args.num_samples]
    if not img_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh .jpg nào trong: {args.images_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    method_counter: collections.Counter[str] = collections.Counter()
    detect_ms_list: list[float] = []
    ocr_ms_list: list[float] = []
    total_plates = 0

    print(f"Đang kiểm thử detect_and_warp() + recognize_plate() trên {len(img_paths)} ảnh...")
    for idx, p in enumerate(img_paths, start=1):
        img = cv2.imread(str(p))
        if img is None:
            continue

        t0 = time.perf_counter()
        plates = detect_and_warp(
            img, model_path=args.yolo_model, conf_thres=args.conf, return_debug=True
        )
        dt_detect = (time.perf_counter() - t0) * 1000.0
        detect_ms_list.append(dt_detect)

        plate_texts: list[str] = []
        for j, plate in enumerate(plates):
            total_plates += 1
            method_counter[plate["warp_method"]] += 1

            t1 = time.perf_counter()
            text, conf = recognize_plate(plate["warped"], return_conf=True)
            ocr_ms_list.append((time.perf_counter() - t1) * 1000.0)
            plate_texts.append(f"{text or '?'}({conf:.2f})")

            out_file = args.out_dir / f"{p.stem}_plate{j}.png"
            save_plate_comparison(img, plate, text, conf, out_file)

        print(
            f"[{idx:02d}/{len(img_paths)}] {p.name}: {len(plates)} biển "
            f"({dt_detect:.1f} ms) -> {', '.join(plate_texts) if plate_texts else 'không phát hiện'}"
        )

    avg_detect = float(np.mean(detect_ms_list)) if detect_ms_list else 0.0
    avg_ocr = float(np.mean(ocr_ms_list)) if ocr_ms_list else 0.0
    print("\n--- TỔNG KẾT MỤC 1.3 ---")
    print(f"Tổng số biển phát hiện: {total_plates}")
    print(f"Thống kê phương pháp warp: {dict(method_counter)}")
    print(f"Thời gian detect_and_warp trung bình: {avg_detect:.1f} ms/ảnh")
    print(f"Thời gian OCR trung bình: {avg_ocr:.1f} ms/biển")
    print(f"Ảnh minh họa đã lưu tại: {args.out_dir}")

    # Kiểm thử nhanh recognize_char() trên 1 ký tự đơn lẻ (chữ đen nền trắng)
    print("\n--- KIỂM THỬ NHANH recognize_char() ---")
    dummy = np.full((60, 40), 255, dtype=np.uint8)
    cv2.putText(dummy, "5", (6, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
    t0 = time.perf_counter()
    pred, conf = recognize_char(dummy, return_conf=True)
    dt_char = (time.perf_counter() - t0) * 1000.0
    print(f"Ảnh ký tự mẫu '5' -> Dự đoán: '{pred}' (conf={conf:.3f}, {dt_char:.1f} ms)")


if __name__ == "__main__":
    main()
