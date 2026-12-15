# BÁO CÁO KỸ THUẬT: HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE VIỆT NAM SỬ DỤNG YOLOV8 VÀ PADDLEOCR

**Môn học:** Nhập môn Trí tuệ nhân tạo
**Lớp:** D23CTAT01-B
**Đơn vị:** Học viện Công nghệ Bưu chính Viễn thông (PTIT)
**Nhóm thực hiện:** Nguyễn Đăng Khoa, Đỗ Trung Kiên, Hoàng Hoàng Tuấn, Hà Duy Long
**Năm thực hiện:** 2026

---

## 1. Tổng quan dự án

### 1.1 Tên đề tài
**Hệ thống Nhận diện Biển số Xe Việt Nam (Vietnamese License Plate Recognition System)**

### 1.2 Mục tiêu của dự án
Xây dựng một hệ thống AI hoàn chỉnh có khả năng:
- Phát hiện tự động vị trí biển số xe trong ảnh/video
- Nhận dạng các ký tự trên biển số xe
- Format kết quả theo chuẩn biển số Việt Nam

### 1.3 Bài toán cần giải quyết
Bài toán được chia thành hai giai đoạn:
1. **Object Detection:** Tìm vị trí và vùng chứa biển số xe trong ảnh
2. **OCR (Optical Character Recognition):** Đọc và nhận dạng các ký tự trên biển số đã phát hiện được

### 1.4 Đầu vào của hệ thống
- Ảnh chứa xe/biển số (định dạng JPG, JPEG, PNG)
- Video chứa xe/biển số (định dạng MP4, MOV, AVI, MKV)

### 1.5 Đầu ra của hệ thống
- Vị trí biển số (bounding box coordinates)
- Ảnh biển số đã crop
- Chuỗi biển số đã format (ví dụ: `29Y3-78729`)
- Độ tin cậy (confidence score) của kết quả

### 1.6 Ý nghĩa thực tế
- Quản lý bãi đỗ xe tự động
- Hệ thống giao thông thông minh (ITS)
- Phát hiện vi phạm giao thông
- Quản lý ra vào tòa nhà, khu công nghiệp
- Truy nguồn gốc xe trong trường hợp cần thiết

### 1.7 Tại sao kết hợp YOLOv8 và PaddleOCR?

| YOLOv8                       | PaddleOCR             |
| ---------------------------- | --------------------- |
| Phát hiện vùng biển số nhanh | Đọc ký tự chính xác   |
| Xử lý tốt ảnh nhiều biển số  | Hỗ trợ nhiều ngôn ngữ |
| Confidence score cao         | Tự động xoay ảnh      |
| Kích thước model nhỏ         | Dễ tích hợp           |

Kết hợp hai mô hình giúp tách bài toán phức tạp thành hai bài toán con đơn giản hơn, tăng độ chính xác tổng thể.

### 1.8 Phân loại bài toán AI
Hệ thống này thuộc nhóm:
- **Computer Vision:** Xử lý và phân tích ảnh/video
- **Object Detection:** Phát hiện vị trí đối tượng (biển số)
- **OCR:** Nhận dạng ký tự trong ảnh
- **Pattern Recognition:** Nhận dạng mẫu ký tự biển số Việt Nam

---

## 2. Kiến thức nền cần hiểu

### 2.1 Trí tuệ nhân tạo trong bài toán nhận diện biển số xe

**AI được sử dụng ở đâu:**
- YOLOv8: Deep learning model để phát hiện vị trí biển số
- PaddleOCR: Deep learning model để nhận dạng ký tự

**Tại sao không dùng rule-based:**
- Biển số có nhiều vị trí, kích thước khác nhau trong ảnh
- Điều kiện ánh sáng, góc chụp đa dạng
- Nhiều loại biển số (xe máy, ô tô, 1 dòng, 2 dòng)
- Rule-based không thể xử lý tốt các trường hợp biến động

### 2.2 Computer Vision

**Định nghĩa:** Lĩnh vực AI giúp máy tính "nhìn" và hiểu được nội dung ảnh/video.

**Trong dự án này:**
- OpenCV đọc và chuyển đổi định dạng ảnh
- Xử lý bounding box, crop vùng quan tâm
- Vẽ kết quả lên ảnh

### 2.3 Object Detection

**Khái niệm:** Nhiệm vụ tìm vị trí và phân loại các đối tượng trong ảnh.

**Khác với Image Classification:**
- Image Classification: Chỉ phân loại ảnh chứa gì
- Object Detection: Phân loại + xác định vị trí (bounding box)

**Bounding box:** Hình chữ nhật bao quanh đối tượng, được xác định bởi (x1, y1, x2, y2) - tọa độ góc trên trái và góc dưới phải.

**Confidence score:** Độ tin cậy của model đối với kết quả phát hiện (0-1).

**IoU (Intersection over Union):** Tỷ lệ giao giữa vùng dự đoán và vùng thực tế.

### 2.4 YOLOv8

**YOLO (You Only Look Once):** Thuật toán object detection thời gian thực, xử lý toàn bộ ảnh trong một lần forward pass.

**Hoạt động:**
1. Đầu vào: ảnh (640×640 pixel sau resize)
2. Qua backbone network (CSPDarknet)
3. Qua neck network (PANet)
4. Head network dự đoán bounding box, class, confidence
5. NMS (Non-Maximum Suppression) lọc kết quả

**Output YOLOv8:**
```python
results = model(img)[0]
for box in results.boxes:
    xyxy  # tọa độ bounding box
    conf  # confidence score
    cls   # class prediction
```

### 2.5 OCR và PaddleOCR

**OCR:** Chuyển văn bản trong ảnh thành văn bản máy tính.

**PaddleOCR:** Framework OCR mã nguồn mở của Baidu, hỗ trợ 80+ ngôn ngữ.

**Cấu trúc kết quả PaddleOCR:**
```python
result = ocr.ocr(img)
# Trả về: [[[bbox, (text, confidence)]], ...]
```

**Tại sao cần OCR sau YOLO:**
- YOLO chỉ tìm vị trí, không đọc được ký tự
- OCR chuyên dụng cho việc đọc ký tự, độ chính xác cao hơn

### 2.6 Tiền xử lý ảnh trong dự án

Các kỹ thuật được sử dụng trong [crop_plate.py](src/crop_plate.py):

```python
# 1. Crop vùng biển số
plate = img[y1:y2, x1:x2]

# 2. Resize giữ tỉ lệ
scale = resize_width / w
new_h = int(h * scale)
plate = cv2.resize(plate, (new_w, new_h))
```

---

## 3. Cấu trúc thư mục dự án

```
LicensePlateDetection/
│
├── app.py                          # Entry point - Giao diện Streamlit
├── requirements.txt                # Danh sách dependencies
├── README.md                       # Tài liệu dự án
├── CONTRIBUTING.md                 # Hướng dẫn đóng góp
├── LICENSE                         # Giấy phép MIT
├── .gitignore                      # Git ignore file
│
├── models/                         # Thư mục model
│   └── plate_yolo.pt              # Model YOLOv8 (6.2MB)
│
├── src/                            # Source code modules
│   ├── detect_plate.py            # PlateDetector - Phát hiện biển số
│   ├── crop_plate.py              # crop_plate() - Cắt biển số
│   ├── ocr_plate.py               # PlateOCR - Nhận dạng ký tự
│   └── plate_postprocess.py       # parse_plate() - Hậu xử lý
│
├── img/                            # Ảnh test mẫu
│   ├── 1.jpg, 2.jpg, ...          # 9 ảnh test
│   └── 1.MP4                      # 1 video test
│
└── .venv/                          # Virtual environment
```

### Giải thích chi tiết:

| File/Thư mục                                         | Vai trò                | Gọi bởi         |
| ---------------------------------------------------- | ---------------------- | --------------- |
| [app.py](app.py)                                     | Main app, UI Streamlit | Người dùng      |
| [src/detect_plate.py](src/detect_plate.py)           | Class PlateDetector    | app.py          |
| [src/crop_plate.py](src/crop_plate.py)               | Hàm crop_plate()       | app.py          |
| [src/ocr_plate.py](src/ocr_plate.py)                 | Class PlateOCR         | app.py          |
| [src/plate_postprocess.py](src/plate_postprocess.py) | Hàm parse_plate()      | app.py          |
| models/plate_yolo.pt                                 | Model weight YOLOv8    | detect_plate.py |

---

## 4. Luồng hoạt động tổng thể

### 4.1 Mô tả văn bản

```
1. Người dùng upload ảnh/video qua giao diện Streamlit
2. Hệ thống lưu file vào session state
3. Người dùng nhấn "Bắt đầu nhận diện"
4. Load model YOLOv8 và PaddleOCR (cache bằng @st.cache_resource)
5. Nếu là ảnh:
   - Chuyển PIL Image → OpenCV format (RGB → BGR)
   - YOLOv8 detect tất cả biển số
   - Với mỗi biển số:
     - Crop vùng biển số
     - Resize về width=320px
     - PaddleOCR đọc ký tự
     - Hậu xử lý kết quả
   - Vẽ bounding box lên ảnh
6. Nếu là video:
   - Đọc từng frame
   - Skip frame (mỗi 5 frame xử lý 1 lần)
   - Detect và OCR như ảnh
   - Ghi kết quả ra video mới
7. Hiển thị kết quả trên UI
```

### 4.2 Sơ đồ luồng Mermaid

```mermaid
flowchart TD
    A[Upload ảnh/video] --> B[Lưu session state]
    B --> C[Nhấn Bắt đầu nhận diện]
    C --> D[Load models]
    D --> E{Loại media?}

    E -->|Ảnh| F[RGB → BGR]
    F --> G[YOLOv8 detect]
    G --> H[Loop mỗi biển số]
    H --> I[Crop biển số]
    I --> J[Resize 320px]
    J --> K[PaddleOCR]
    K --> L[parse_plate regex]
    L --> M[Lưu kết quả]
    M --> N[Vẽ bounding box]
    N --> O[Hiển thị kết quả]

    E -->|Video| P[Đọc video frame by frame]
    P --> Q[Skip frame mỗi 5]
    Q --> G

    style A fill:#e1f5ff
    style O fill:#d4edda
    style G fill:#fff3cd
    style K fill:#f8d7da
```

### 4.3 Bảng chi tiết

| Bước | File/Hàm               | Input           | Output          | Ý nghĩa              |
| ---- | ---------------------- | --------------- | --------------- | -------------------- |
| 1    | app.py (file_uploader) | File từ user    | Bytes           | Nhận dữ liệu đầu vào |
| 2    | process_image()        | PIL Image       | img_cv          | Chuyển RGB→BGR       |
| 3    | PlateDetector.detect() | img_cv BGR      | List bbox, conf | Tìm vị trí biển số   |
| 4    | crop_plate()           | img_cv, bbox    | plate_img       | Cắt vùng biển số     |
| 5    | PlateOCR.read_text()   | plate_img       | List text       | Đọc ký tự            |
| 6    | parse_plate()          | List text       | String format   | Format biển số VN    |
| 7    | draw_bounding_boxes()  | img_cv, results | img_rgb         | Vẽ kết quả           |

---

## 5. Phân tích chi tiết từng module

### 5.1 app.py - Entry Point & UI

**Vai trò:** Ứng dụng Streamlit chính, giao diện người dùng.

**Imports quan trọng:**
```python
import streamlit as st      # UI framework
import cv2                  # Xử lý ảnh
import numpy as np          # Mảng dữ liệu
from PIL import Image       # Đọc ảnh
```

**Cấu trúc chính:**
1. **Page Config** (Dòng 22-27): Cấu hình trang web
2. **Custom CSS** (Dòng 33-529): Giao diện gradient, responsive
3. **Session State** (Dòng 535-548): Lưu trạng thái ứng dụng
4. **Helper Functions** (Dòng 554-804): Các hàm xử lý
5. **Main Flow** (Dòng 932-1075): Luồng chính

**Hàm quan trọng:**

| Hàm                     | Vai trò                            |
| ----------------------- | ---------------------------------- |
| `load_models()`         | Load YOLOv8 và PaddleOCR với cache |
| `process_image()`       | Xử lý ảnh: detect → crop → OCR     |
| `process_video()`       | Xử lý video: detect từng frame     |
| `draw_bounding_boxes()` | Vẽ kết quả lên ảnh                 |
| `render_viewer_panel()` | Hiển thị ảnh trên UI               |

### 5.2 src/detect_plate.py - PlateDetector

```python
from ultralytics import YOLO

class PlateDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, img):
        results = self.model(img)[0]
        plates = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf)
            plates.append({"bbox": (x1, y1, x2, y2), "conf": conf})
        return plates
```

**Giải thích:**
- Dòng 7: Load model YOLOv8 từ file .pt
- Dòng 11: Run inference, lấy kết quả đầu tiên
- Dòng 15: Extract tọa độ bounding box (xyxy format)
- Dòng 17: Extract confidence score
- Dòng 21-24: Return list dict chứa bbox và conf

### 5.3 src/crop_plate.py - crop_plate()

```python
def crop_plate(img, bbox, resize_width=320):
    x1, y1, x2, y2 = bbox
    plate = img[y1:y2, x1:x2]  # Crop vùng biển số

    h, w = plate.shape[:2]
    if w == 0 or h == 0:
        return plate

    scale = resize_width / w  # Tính scale giữ tỉ lệ
    new_w = resize_width
    new_h = int(h * scale)

    plate = cv2.resize(plate, (new_w, new_h))
    return plate
```

**Tại sao resize width=320:**
- Kích thước đủ lớn để OCR đọc chính xác
- Không quá lớn để xử lý nhanh
- Giữ tỉ lệ khung hình để không bị méo

### 5.4 src/ocr_plate.py - PlateOCR

```python
class PlateOCR:
    def __init__(self):
        self.ocr = PaddleOCR(use_angle_cls=True, lang="en")

    def read_text(self, img):
        result = self.ocr.ocr(img)
        texts = []
        if result is None:
            return texts
        for line in result:
            if line is None:
                continue
            for word in line:
                texts.append(word[1][0])  # Lấy text từ kết quả
        return texts
```

**Tham số khởi tạo:**
- `use_angle_cls=True`: Tự động xoay ảnh để đọc đúng hướng
- `lang="en"`: Biển số VN chỉ chứa chữ Latin và số

### 5.5 src/plate_postprocess.py - parse_plate()

```python
def parse_plate(texts):
    texts = [clean_text(t) for t in texts]  # Clean text

    # Tìm biển 1 dòng: 2 số tỉnh + 1-2 chữ seri + 4-5 số
    for t in texts:
        match = re.search(r'\d{2}[A-Z]{1,2}\d{4,5}', t)
        if match:
            p = match.group()
            province = p[:2]
            numbers = p[-5:]
            series = p[2:-5]
            return f"{province}{series}-{numbers}"

    # Tìm biển 2 dòng...
```

**Regex giải thích:**
- `\d{2}`: 2 chữ số (mã tỉnh)
- `[A-Z]{1,2}`: 1-2 chữ cái (seri)
- `\d{4,5}`: 4-5 chữ số (số xe)

---

## 6. Phân tích phần YOLOv8

### 6.1 Load model

Trong [app.py:556](app.py#L556):
```python
model_path = "models/plate_yolo.pt"
detector = PlateDetector(model_path)
```

### 6.2 Gọi predict

Trong [detect_plate.py:9-11](src/detect_plate.py#L9-L11):
```python
def detect(self, img):
    results = self.model(img)[0]  # Chạy inference
```

### 6.3 Xử lý kết quả YOLO

Kết quả YOLOv8 trả về:
```python
results.boxes  # List các box phát hiện được
    .xyxy[0]   # Tọa độ (x1, y1, x2, y2)
    .conf      # Confidence score
```

### 6.4 Xử lý nhiều biển số

Code trong [app.py:571-587](app.py#L571-L587):
```python
for i, plate_info in enumerate(plates):
    bbox = plate_info["bbox"]
    conf = plate_info["conf"]
    # Xử lý từng biển số riêng biệt
```

### 6.5 Xử lý khi không phát hiện được

Trong [app.py:1070-1074](app.py#L1070-L1074):
```python
elif st.session_state.uploaded_bytes and not st.session_state.is_processing:
    if st.session_state.media_kind == "image" and st.session_state.processed_image is not None:
        st.info("Không phát hiện được biển số nào trong ảnh.")
```

---

## 7. Phân tích phần PaddleOCR

### 7.1 Khởi tạo

Trong [ocr_plate.py:6-7](src/ocr_plate.py#L6-L7):
```python
def __init__(self):
    self.ocr = PaddleOCR(use_angle_cls=True, lang="en")
```

### 7.2 Tham số OCR

**Tham số:**
- `use_angle_cls=True`: Bật phân loại góc xoay
- `lang="en"`: Dùng model tiếng Anh (phù hợp biển số VN)

### 7.3 Cấu trúc kết quả

```python
result = ocr.ocr(img)
# Trả về: [[[bbox, (text, confidence)]], ...]
# Ví dụ: [[[[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ('29Y3-78729', 0.95)]]]
```

### 7.4 Lấy text

Trong [ocr_plate.py:24-25](src/ocr_plate.py#L24-L25):
```python
for word in line:
    texts.append(word[1][0])  # word[1] = (text, conf), [0] lấy text
```

### 7.5 Tại sao OCR có thể sai

1. **Ký tự giống nhau:** 0/O, 1/I, 8/B, 5/S, Z/2
2. **Ảnh mờ/chói:** Giảm độ chính xác
3. **Góc nghiêng:** Dù có angle_cls nhưng góc quá lớn vẫn sai
4. **Biển số cũ/bẩn:** Ký tự không rõ ràng

---

## 8. Xử lý ảnh bằng OpenCV

### 8.1 Đọc ảnh

```python
# Từ file uploader PIL Image
img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
```

### 8.2 Chuyển đổi định dạng

- PIL Image (RGB) → NumPy array → OpenCV (BGR)
- BGR → RGB khi hiển thị trên Streamlit

### 8.3 Crop ảnh

```python
plate = img[y1:y2, x1:x2]  # OpenCV slicing: [y, x]
```

### 8.4 Resize giữ tỉ lệ

```python
scale = resize_width / w
new_h = int(h * scale)
plate = cv2.resize(plate, (new_w, new_h))
```

### 8.5 Vẽ bounding box

Trong [app.py:712-756](app.py#L712-L756):
```python
cv2.rectangle(img_display, (x1, y1), (x2, y2), color, thickness)
cv2.putText(img_display, text, (x1, y1-10), font, 0.7, color, 2)
```

---

## 9. Giao diện Streamlit

### 9.1 Framework

Sử dụng **Streamlit 1.55+** - Python web framework cho ML/AI apps.

### 9.2 Cấu trúc UI

```
┌─────────────────────────────────────────────────────────┐
│                    Header (Gradient)                     │
├──────────┬──────────────────────────────────────────────┤
│          │                                               │
│ Sidebar  │           Main Content Area                   │
│          │                                               │
│ Upload   │  ┌─────────────────────────────────────────┐ │
│ Button   │  │                                         │ │
│ Preview  │  │          Image/Video Display            │ │
│ Status   │  │                                         │ │
│          │  └─────────────────────────────────────────┘ │
│          │                                               │
│          │  ┌─────────────────────────────────────────┐ │
│          │  │  Stats: Detected | Selected | Conf      │ │
│          │  └─────────────────────────────────────────┘ │
│          │                                               │
│          │  ┌─────────────────────────────────────────┐ │
│          │  │      Thumbnail Strip (7 cards/row)       │ │
│          │  └─────────────────────────────────────────┘ │
│          │                                               │
│          │  ┌─────────────────────────────────────────┐ │
│          │  │          Detail Card                     │ │
│          │  └─────────────────────────────────────────┘ │
└──────────┴──────────────────────────────────────────────┘
```

### 9.3 Chạy chương trình

```bash
streamlit run app.py
```

Mở tại: http://localhost:8501

---

## 10. Dữ liệu và mô hình

### 10.1 Dataset

**Dự án hiện tại không bao gồm dataset huấn luyện, chỉ sử dụng model weight để suy luận.**

### 10.2 Model weight

File: [models/plate_yolo.pt](models/plate_yolo.pt) (6.2MB)

- Format PyTorch (.pt)
- Đã train sẵn trên dataset biển số Việt Nam
- Class: 1 class (license_plate)

---

## 11. Dependencies và môi trường

### 11.1 Các thư viện chính

| Thư viện      | Phiên bản | Vai trò           |
| ------------- | --------- | ----------------- |
| streamlit     | 1.55.0    | Giao diện web     |
| ultralytics   | 8.4.21    | YOLOv8            |
| paddleocr     | 2.7.3     | OCR               |
| paddlepaddle  | 2.6.2     | Backend PaddleOCR |
| opencv-python | 4.6.0.66  | Xử lý ảnh         |
| numpy         | 1.26.4    | Mảng dữ liệu      |
| pillow        | 12.1.1    | Xử lý ảnh PIL     |
| torch         | 2.10.0    | Deep learning     |

### 11.2 Cài đặt môi trường

```bash
# Tạo venv
python -m venv .venv

# Kích hoạt (Windows)
.venv\Scripts\activate

# Cài dependencies
pip install -r requirements.txt

# Chạy
streamlit run app.py
```

### 11.3 Lưu ý phiên bản

- **NumPy 1.26.4**: Phiên bản ổn định, tương thích với PaddleOCR
- **Python 3.10+**: Yêu cầu tối thiểu
- **GPU**: Không bắt buộc, YOLOv8 tự động detect CUDA nếu có

---

## 12. Đánh giá kết quả

### 12.1 Metrics trong code

- **Confidence score**: Được tính từ YOLOv8 (0-1)
- **Average confidence**: Hiển thị trên UI

### 12.2 Đề xuất metrics

1. **Detection Accuracy**: Tỷ lệ phát hiện đúng biển số
2. **OCR Accuracy**: Tỷ lệ đọc đúng ký tự
3. **End-to-End Accuracy**: Tỷ lệ biển số đúng hoàn toàn
4. **Processing Time**: Thời gian xử lý trung bình

---

## 13. Ưu điểm của hệ thống

1. **Modular design**: Mỗi module riêng biệt, dễ bảo trì
2. **Pipeline rõ ràng**: Detect → Crop → OCR → Postprocess
3. **UI đẹp**: Gradient background, responsive design
4. **Hỗ trợ video**: Xử lý cả ảnh và video
5. **Nhiều biển số**: Hỗ trợ ảnh có nhiều biển số
6. **Session state**: Lưu trạng thái, không cần upload lại

---

## 14. Hạn chế

1. **Phụ thuộc chất lượng ảnh**: Mờ, thiếu sáng giảm accuracy
2. **Không có metric đánh giá**: Không đo lường độ chính xác
3. **Model fix**: Không train lại model mới
4. **Regex hạn chế**: Chỉ hỗ trợ format phổ biến
5. **Không có logging**: Khó debug khi lỗi
6. **Không có database**: Không lưu lịch sử

---

## 15. Đề xuất cải tiến

### 15.1 Về mô hình
- Train YOLOv8 trên dataset VN lớn hơn
- Data augmentation: xoay, nhiễu, thiếu sáng
- Fine-tune PaddleOCR cho biển số VN

### 15.2 Về OCR
- Tiền xử lý: denoise, sharpen, threshold
- Correction: 0→O, 1→I dự trên context
- Tách biệt 1 dòng vs 2 dòng

### 15.3 Về hệ thống
- Thêm logging
- Thêm metrics evaluation
- Thêm database lưu lịch sử
- Docker container
- API endpoint (FastAPI)

---

## 16. Các lỗi thường gặp

| Lỗi               | Nguyên nhân           | Cách sửa                               |
| ----------------- | --------------------- | -------------------------------------- |
| FileNotFoundError | Không tìm thấy model  | Đảm bảo `models/plate_yolo.pt` tồn tại |
| ImportError       | Thiếu thư viện        | `pip install -r requirements.txt`      |
| ValueError        | Ảnh rỗng/corrupt      | Kiểm tra file ảnh đầu vào              |
| OCR return None   | Không đọc được ký tự  | Kiểm tra chất lượng ảnh crop           |
| CUDA error        | GPU không tương thích | Chạy mode CPU: `device='cpu'`          |

---

## 17. Hướng dẫn chạy từ đầu

```bash
# 1. Clone repo
git clone https://github.com/hhtuann/LicensePlateDetection.git
cd LicensePlateDetection

# 2. Tạo venv
python -m venv .venv
.venv\Scripts\activate

# 3. Cài thư viện
pip install -r requirements.txt

# 4. Kiểm tra model
ls models/plate_yolo.pt

# 5. Chạy
streamlit run app.py

# 6. Mở trình duyệt
# http://localhost:8501
```

---

## 18. Sơ đồ kiến trúc hệ thống

```mermaid
flowchart TD
    subgraph "Input Layer"
        A[Upload Image/Video]
    end

    subgraph "Processing Layer"
        B[Streamlit UI]
        C[Session State Management]
        D[PlateDetector - YOLOv8]
        E[Crop Function - OpenCV]
        F[PlateOCR - PaddleOCR]
        G[parse_plate - Regex]
    end

    subgraph "Output Layer"
        H[Display with Bounding Box]
        I[Thumbnail Strip]
        J[Detail Card]
        K[Processed Video]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    D --> K

    style D fill:#FFE4B5
    style F fill:#FFB6C1
    style G fill:#98FB98
```

---

## 19. Kết luận

Dự án **Hệ thống Nhận diện Biển số Xe Việt Nam** là một hệ thống hoàn chỉnh kết hợp YOLOv8 và PaddleOCR để giải quyết bài toán phát hiện và đọc biển số xe. Code được viết theo hướng modular, dễ hiểu và có giao diện người dùng thân thiện.

### Thành tựu đạt được:
- Xây dựng được pipeline AI hoàn chỉnh: Detect → OCR → Postprocess
- Giao diện Streamlit hiện đại, responsive
- Hỗ trợ cả ảnh và video
- Hậu xử lý format biển số Việt Nam

### Hướng phát triển:
- Cần bổ sung thêm metrics đánh giá và logging
- Mở rộng dataset để train model tốt hơn
- Thêm các tính năng quản lý lịch sử, xuất báo cáo

---

*Tài liệu này được tạo nhằm phục vụ mục đích học tập và nghiên cứu tại Học viện Công nghệ Bưu chính Viễn thông.*
