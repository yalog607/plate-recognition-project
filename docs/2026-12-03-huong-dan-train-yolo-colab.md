# Hướng dẫn train YOLO biển số trên Google Colab (vừa làm vừa học)

- Ngày soạn: 2026-12-03
- Người dùng: Nguyễn Thiện Nhân (đề tài 25, task 1.3 "train YOLO")
- Trạng thái: **bản hướng dẫn, chưa chạy thử trên Colab**. Nếu gặp lỗi khác với phần "Xử lý sự cố", ghi lại nguyên văn thông báo lỗi để hỏi tiếp.

## 1. Mục tiêu và phạm vi

**Mục tiêu:** có một file `best.pt` (YOLOv8 đã fine-tune) phát hiện được biển số xe, kèm đủ số liệu và hình để đưa vào báo cáo.

**Phạm vi của tài liệu này:** chỉ phần huấn luyện và đánh giá khung biển số. Không gồm OCR, tiền xử lý, `detect_and_warp()` (làm sau).

**Không sửa gì trong thư mục dự án.** Mọi thao tác nằm trên Google Drive và Colab. File `data.yaml` gốc của dataset có đường dẫn `../` sai nên ta tạo yaml riêng trên Colab.

**Kết quả đầu ra cần có khi xong:**

| Đầu ra | Dùng cho |
|---|---|
| `best.pt` | pipeline (`detect_and_warp()`), demo |
| `results.png`, `results.csv` | đường cong loss/mAP trong báo cáo |
| `confusion_matrix.png` | phân tích lỗi (task 2.3) |
| Bảng số liệu P, R, mAP50, mAP50-95, FPS | bảng so sánh mô hình (task 2.2) |
| Ảnh dự đoán trước và sau fine-tune | minh họa trong báo cáo |

## 2. Hiểu nhanh những khái niệm sẽ gặp

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **Epoch** | 1 lượt mô hình xem hết toàn bộ ảnh train. `epochs=50` là xem 50 lượt. |
| **Batch** | Số ảnh xử lý cùng lúc trước mỗi lần cập nhật trọng số. Batch lớn cần nhiều VRAM hơn. |
| **Loss** | Điểm "sai lệch" của mô hình. Càng nhỏ càng tốt. Gồm `box_loss` (khung lệch bao nhiêu), `cls_loss` (nhầm lớp), `dfl_loss` (độ chính xác biên khung). |
| **Optimizer / lr** | Cách cập nhật trọng số (SGD, AdamW) và bước nhảy mỗi lần cập nhật (`lr0`). |
| **Precision (P)** | Trong các khung mô hình báo, bao nhiêu % là đúng. |
| **Recall (R)** | Trong các biển số có thật, mô hình tìm ra bao nhiêu %. |
| **IoU** | Độ chồng khớp giữa khung dự đoán và khung thật (0–1). |
| **mAP50** | Độ chính xác trung bình khi coi khung đúng nếu IoU ≥ 0.5. |
| **mAP50-95** | Trung bình trên nhiều ngưỡng IoU (0.5 đến 0.95), khắt khe hơn. |
| **Overfit** | Mô hình học thuộc tập train, tập val thì kém dần. |
| **Early stopping** | Tự dừng nếu `patience` epoch liền không cải thiện. |

## 3. Chuẩn bị (làm tay, một lần)

1. Vào Google Drive, tạo thư mục `xla_bienso`.
2. Upload file `Vietnam License Plate.v2i.yolo26.zip` (nằm trong thư mục dự án) vào `MyDrive/xla_bienso/`.
3. Mở https://colab.research.google.com, tạo notebook mới, đặt tên `train_yolo_bienso`.
4. Bật GPU: menu **Runtime → Change runtime type → T4 GPU → Save**.

**Cách dùng Colab:** mỗi khối code dưới đây dán vào một ô (cell) riêng, bấm nút chạy (hoặc Shift+Enter). Chạy lần lượt từ trên xuống. Đừng bỏ qua ô nào.

## 4. Quy trình từng bước

### Bước 1. Kiểm tra GPU

```python
!nvidia-smi
```

**Phải thấy:** tên GPU (ví dụ Tesla T4) và bộ nhớ khoảng 15 GB. Nếu báo không có GPU thì quay lại bước 4 ở phần Chuẩn bị.

### Bước 2. Gắn Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

Một cửa sổ xin quyền sẽ hiện ra. Chọn tài khoản của bạn và cho phép.

### Bước 3. Chép và giải nén dataset vào ổ của Colab

Đọc từ ổ `/content` nhanh hơn đọc trực tiếp từ Drive nhiều lần.

```python
!cp "/content/drive/MyDrive/xla_bienso/Vietnam License Plate.v2i.yolo26.zip" /content/ds.zip
!mkdir -p /content/plate_ds
!unzip -q /content/ds.zip -d /content/plate_ds
!ls /content/plate_ds
```

**Phải thấy:** các mục `train`, `valid`, `test`, `data.yaml`.
Nếu chỉ thấy một thư mục con (zip bị lồng một cấp), hãy dùng `!ls /content/plate_ds/<tên thư mục đó>` và đổi `/content/plate_ds` thành đường dẫn đúng trong các bước sau.

### Bước 4. Đếm ảnh và nhãn

```python
import glob
for s in ["train", "valid", "test"]:
    n_img = len(glob.glob(f"/content/plate_ds/{s}/images/*.jpg"))
    n_lab = len(glob.glob(f"/content/plate_ds/{s}/labels/*.txt"))
    print(s, "ảnh:", n_img, "nhãn:", n_lab)
```

**Phải thấy:** train 3132, valid 1233, test 169, số nhãn bằng số ảnh. Sai khác nghĩa là giải nén lỗi, giải nén lại.

### Bước 5. Nhìn tận mắt dữ liệu (rất quan trọng khi mới học)

Vẽ nhãn lên 8 ảnh ngẫu nhiên để thấy nhãn nằm đúng biển số, và xác nhận lớp 0 và lớp 1 là gì.

```python
import cv2, random, os
import numpy as np
import matplotlib.pyplot as plt

imgs = sorted(glob.glob("/content/plate_ds/train/images/*.jpg"))
random.seed(0)
samples = random.sample(imgs, 8)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, p in zip(axes.ravel(), samples):
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    lab = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    for line in open(lab).read().strip().splitlines():
        v = line.split()
        c = int(v[0])
        pts = (np.array(v[1:], dtype=float).reshape(-1, 2) * [w, h]).astype(int)
        cv2.polylines(img, [pts], True, (255, 0, 0) if c == 0 else (0, 255, 0), 3)
        cv2.putText(img, str(c), tuple(int(x) for x in pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)
    ax.imshow(img); ax.set_title(os.path.basename(p)[:25]); ax.axis("off")
plt.show()
```

**Cần quan sát và ghi lại:**
- Đường viền có bao đúng biển số không?
- Lớp 0 (viền đỏ) và lớp 1 (viền xanh) khác nhau thế nào: theo hình dạng biển (một dòng, hai dòng) hay theo loại xe (ô tô, xe máy)? Chạy lại ô này với `random.seed(1)`, `random.seed(2)` để xem nhiều mẫu hơn rồi kết luận. Đây là thông tin cần ghi vào báo cáo.

### Bước 6. Kiểm tra nguy cơ trùng lặp giữa train và valid

Tên ảnh có tiền tố như `carlong_`, `Dieu_`, `Hung_`, có thể là các khung cắt từ cùng một video.

```python
import collections
for s in ["train", "valid", "test"]:
    names = [os.path.basename(p) for p in glob.glob(f"/content/plate_ds/{s}/images/*.jpg")]
    print(s, dict(collections.Counter(n.split("_")[0] for n in names)))
```

**Cách đọc:** nếu cùng một tiền tố xuất hiện ở cả train và valid, nhiều khả năng có khung hình gần giống nhau ở hai tập. Khi đó mAP trên valid có thể cao hơn thực tế. Chưa cần sửa ngay, nhưng **ghi lại để nêu trong báo cáo** và bàn với Hưng (người phụ trách dataset, task 2.1).

### Bước 7. Tạo file cấu hình dữ liệu (yaml)

```python
yaml_text = """path: /content/plate_ds
train: train/images
val: valid/images
test: test/images
nc: 2
names: ['0', '1']
"""
open('/content/plate.yaml', 'w').write(yaml_text)
print(open('/content/plate.yaml').read())
```

`path` là thư mục gốc, các dòng bên dưới là đường dẫn tính từ đó. Tên lớp tạm giữ `'0'`, `'1'`, đổi sau khi bạn đã chốt nghĩa ở Bước 5.

### Bước 8. Cài thư viện

```python
!pip install -q ultralytics
import ultralytics
ultralytics.checks()
```

**Phải thấy:** phiên bản, Python, và dòng có tên GPU (CUDA). Nếu thấy `CPU` thì GPU chưa bật.

### Bước 9. Chạy thử nhanh để bắt lỗi sớm

Dùng 20% dữ liệu và 1 epoch, mất vài phút.

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # tự tải trọng số COCO pretrained
model.train(data="/content/plate.yaml", epochs=1, fraction=0.2,
            imgsz=640, batch=16, name="smoke_test")
```

**Cách đọc log trong lúc chạy:**

```
Epoch  GPU_mem  box_loss  cls_loss  dfl_loss  Instances  Size
  1/1   2.6G     1.234     1.567     1.320       18      640
Class  Images  Instances  Box(P  R  mAP50  mAP50-95)
  all   1233     2500     0.5   0.4   0.45    0.2
```

**Phải thấy:** số ảnh train/val đúng và có dòng `Class ... all ...`. Giá trị mAP thấp ở 1 epoch là bình thường.

**Dấu hiệu phải dừng và xử lý:** `No labels found`, `corrupt`, `FileNotFoundError`, `CUDA out of memory`. Tra bảng Xử lý sự cố ở mục 6.

### Bước 10. Train chính thức (baseline)

```python
model = YOLO("yolov8n.pt")
results = model.train(
    data="/content/plate.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    optimizer="SGD",
    lr0=0.01,
    patience=15,
    workers=2,
    project="/content/drive/MyDrive/xla_bienso/runs",
    name="yolov8n_baseline",
)
```

**Ý nghĩa tham số:** `epochs` số lượt tối đa; `batch` số ảnh mỗi bước; `optimizer` và `lr0` cách cập nhật; `patience=15` dừng sớm nếu 15 epoch không cải thiện; `project` thư mục lưu kết quả (nằm trên Drive nên không mất khi Colab ngắt).

**Thời gian:** ước tính 25–40 phút trên T4 (chưa đo thật). Đừng đóng tab và giữ máy không ngủ trong lúc chạy.

**Nếu Colab bị ngắt giữa chừng:** chạy lại Bước 2, 3, 7, 8, rồi:

```python
model = YOLO("/content/drive/MyDrive/xla_bienso/runs/yolov8n_baseline/weights/last.pt")
model.train(resume=True)
```

### Bước 11. Xem kết quả huấn luyện

```python
from IPython.display import Image, display
run = "/content/drive/MyDrive/xla_bienso/runs/yolov8n_baseline"
display(Image(f"{run}/results.png"))
display(Image(f"{run}/confusion_matrix.png"))
```

**Cách đọc `results.png`:**
- `train/box_loss`, `train/cls_loss` giảm dần: bình thường.
- `val/box_loss` giảm rồi đi ngang: ổn. Nếu tăng trở lại trong khi loss train vẫn giảm: dấu hiệu overfit.
- `metrics/mAP50(B)` tăng rồi đi ngang. Nếu cao ngay từ epoch đầu và rất sát 1.0, nghi ngờ trùng lặp dữ liệu (Bước 6).

**Cách đọc `confusion_matrix.png`:** hàng và cột là lớp 0, lớp 1 và `background`. Ô lệch ra ngoài đường chéo là nhầm lẫn. Cột `background` cho biết biển bị bỏ sót hoặc phát hiện thừa.

### Bước 12. Đánh giá trên tập test (con số chính thức)

```python
best = YOLO(f"{run}/weights/best.pt")
m = best.val(data="/content/plate.yaml", split="test")
print("P:", m.box.mp, " R:", m.box.mr)
print("mAP50:", m.box.map50, " mAP50-95:", m.box.map)
print("mAP50-95 theo lớp:", m.box.maps)
print("Tốc độ (ms/ảnh):", m.speed)   # preprocess / inference / postprocess
```

`m.speed['inference']` là thời gian suy luận mỗi ảnh. FPS ước tính = 1000 / tổng ba giá trị (ms). Ghi lại vào bảng ở mục 5.

### Bước 13. So sánh trước và sau fine-tune

Dùng đúng các ảnh mẫu đã chạy với YOLO gốc (thư mục `samples`).

```python
# Nếu runtime mới, upload lại các ảnh mẫu vào thư mục samples trước
res = best.predict("samples", conf=0.25, save=True)
for r in res:
    print(os.path.basename(r.path),
          [(best.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)])
```

Ảnh kết quả nằm trong thư mục `runs/detect/predict*` của Colab. Tải về hoặc chép vào Drive để dùng trong báo cáo. Đặt cạnh ảnh chạy YOLO gốc: đây là cặp ảnh "trước và sau fine-tune".

### Bước 14. Lưu và tải kết quả về

```python
!ls "{run}/weights"        # phải thấy best.pt và last.pt
```

Kết quả đã nằm sẵn trên Drive: `MyDrive/xla_bienso/runs/yolov8n_baseline/`. Tải thư mục này về máy, đặt vào thư mục dự án (ví dụ `runs/`). **Tải `best.pt` trước, các file khác sau.**

## 5. Ghi lại thí nghiệm (cho báo cáo)

Đề bài yêu cầu bảng so sánh và nêu rõ epoch, batch, optimizer, lr. Mỗi lần train điền một dòng.

| Tên run | Model | imgsz | Epoch chạy thực | Batch | Optimizer | lr0 | P | R | mAP50 | mAP50-95 | ms/ảnh | Thời gian train | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8n_baseline | yolov8n | 640 | | 16 | SGD | 0.01 | | | | | | | |
| yolov8s | yolov8s | 640 | | 16 | SGD | 0.01 | | | | | | | |

## 6. Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `CUDA out of memory` | Batch quá lớn | Giảm `batch` xuống 8 hoặc 4, chạy lại |
| `No labels found` hoặc `FileNotFoundError` | Sai đường dẫn trong yaml hoặc zip lồng thư mục | Chạy lại Bước 3–4, kiểm tra `path:` trong yaml |
| Thấy `CPU` thay vì GPU | Chưa bật GPU | Runtime → Change runtime type → T4 GPU, chạy lại từ Bước 1 |
| Train rất chậm | Đọc ảnh từ Drive, hoặc quá ít CPU | Đảm bảo dataset nằm ở `/content/plate_ds`, đặt `workers=2` |
| Colab ngắt giữa chừng | Hết thời gian phiên hoặc rớt mạng | `resume=True` như Bước 10 |
| Hỏi API key của wandb | Thư viện theo dõi thí nghiệm bên thứ ba | Không cần, chọn tùy chọn bỏ qua / không dùng |
| mAP rất cao ngay epoch đầu | Có thể rò rỉ dữ liệu train/valid | Xem lại Bước 6, ghi chú trong báo cáo |
| Lỗi không có trong bảng | | Sao chép nguyên văn dòng lỗi gửi cho tôi |

## 7. Bước học tiếp sau baseline (đổi một biến mỗi lần)

Đổi **một** yếu tố mỗi lần để biết yếu tố nào gây ra thay đổi:

1. `yolov8s.pt` thay cho `yolov8n.pt`: mô hình lớn hơn có chính xác hơn không, chậm hơn bao nhiêu.
2. `epochs=100` so với 50: train lâu hơn có giúp không, hay chỉ overfit.
3. `optimizer="AdamW"`, `lr0=0.001`: so với SGD.
4. `imgsz=960` hoặc `imgsz=480`: ảnh lớn hơn thường phát hiện tốt hơn với biển số nhỏ, nhưng chậm hơn.

Mỗi lần xong, điền thêm một dòng ở bảng mục 5.

## 8. Edge case và rủi ro cần nhớ

- **Tập test nhỏ (169 ảnh):** số liệu dao động mạnh. Cần nêu trong báo cáo và bàn với Hưng về việc chia lại.
- **Rò rỉ dữ liệu giữa train/valid/test** (Bước 6): có thể làm số liệu đẹp hơn thực tế.
- **Nghĩa lớp 0/1 chưa được xác nhận** (Bước 5): xác nhận xong mới đổi tên lớp và viết báo cáo.
- **Nhãn là đa giác:** Ultralytics tự chuyển thành khung chữ nhật khi train detect. Khung chữ nhật này **không** giữ 4 góc nghiêng, nên bước làm thẳng biển số (Perspective Transform) cần lấy lại 4 góc, bàn với Huy và Hưng khi tới task `detect_and_warp()`.
- **Mốc nhóm:** ngày 11 là hạn có code lõi (Huy và Nhân), vì vậy cần có `best.pt` trước mốc này.

## 9. Cách kiểm tra từng bước đã đạt

| Bước | Bằng chứng cần có |
|---|---|
| 1 | Ảnh chụp kết quả `nvidia-smi` có tên GPU |
| 4 | Số ảnh/nhãn đúng 3132 / 1233 / 169 |
| 5 | Hình 8 ảnh có nhãn vẽ đúng biển số |
| 9 | Log chạy thử không lỗi, có dòng `Class all ...` |
| 10 | Thư mục `runs/yolov8n_baseline/weights` có `best.pt` |
| 12 | In ra P, R, mAP50, mAP50-95, tốc độ trên tập test |
| 13 | Ảnh dự đoán có khung biển số (trước fine-tune thì không có) |

## 10. Việc tiếp theo (ngoài phạm vi tài liệu này)

- Chốt nghĩa lớp 0/1 và có thể đổi tên lớp.
- Chia sẻ `best.pt` và bảng số liệu cho Huy (task 2.2) và Hưng.
- Viết `detect_and_warp()` (cắt biển số và làm thẳng) và `recognize_char()` (OCR).
