# PlateLab – Giao diện nhận dạng biển số xe

## Chạy trên Windows

Mở PowerShell ở thư mục gốc của repo. Các lệnh dưới đây dùng Python 3.13 và PyTorch cho CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Mở [trang nhận dạng](http://127.0.0.1:8501/). Nếu cổng đã bận, thêm `--port 8502` vào lệnh chạy và mở [cổng 8502](http://127.0.0.1:8502/). Lần đầu EasyOCR cần mạng để tải trọng số vào `.weights/model`.

## Kiểm tra giao diện

- Chọn hoặc kéo ảnh vào khung. Bấm **Dùng ảnh mẫu** rồi **Chạy nhận dạng** để thử biển hai dòng **30E-344.22**.
- Với video, tua đến khung cần đọc. Với camera, cấp quyền truy cập. Bấm **Nhận dạng khung hình** để xử lý một ảnh tại thời điểm bấm.
- Chọn ảnh trung gian để phóng to hoặc tải về. Có thể chạy lại với ngưỡng thích ứng hoặc Otsu.

## Mô hình và dữ liệu

YOLO dùng `models/best.pt` để định vị biển. EasyOCR đọc các ký tự đã tách và thử đọc toàn biển khi chuỗi ký tự thiếu hoặc sai định dạng.

- [FastPlateOCR – trọng số cct_s_v2_global.onnx](https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global.onnx) và [giấy phép của dự án](models/FastPlateOCR-LICENSE.txt).
- [Vietnam License Plate v2 – vietnam-license trên Roboflow](https://universe.roboflow.com/vietnam-license/vietnam-license-plate-hjswj/dataset/2) cung cấp ảnh mẫu Tgmt_0556 theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ảnh được đổi tên thành `assets/garage.jpg`.
