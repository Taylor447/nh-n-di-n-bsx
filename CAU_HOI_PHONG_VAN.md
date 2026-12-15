# Câu Hỏi Phỏng Vấn - Dự Án Nhận Diện Biển Số Xe

> Dự án: **Hệ thống Nhận diện Biển số Xe Việt Nam**
> Môn học: Nhập môn Trí tuệ nhân tạo
> Năm: 2026

---

## 📋 Mục Lục

1. [Câu hỏi tổng quan](#1-câu-hỏi-tổng-quan)
2. [Câu hỏi về kiến trúc](#2-câu-hỏi-về-kiến-trúc)
3. [Câu hỏi về YOLOv8](#3-câu-hỏi-về-yolov8)
4. [Câu hỏi về OCR](#4-câu-hỏi-về-ocr)
5. [Câu hỏi về xử lý ảnh](#5-câu-hỏi-về-xử-lý-ảnh)
6. [Câu hỏi về hậu xử lý](#6-câu-hỏi-về-hậu-xử-lý)
7. [Câu hỏi về Streamlit/UI](#7-câu-hỏi-về-streamlitui)
8. [Câu hỏi về kết quả](#8-câu-hỏi-về-kết-quả)
9. [Câu hỏi mở rộng](#9-câu-hỏi-mở-rộng)

---

## 1. Câu Hỏi Tổng Quan

### Tại sao em chọn đề tài nhận diện biển số xe?

> **Gợi ý trả lời:** Biển số xe là bài toán thực tế, có ứng dụng cao trong cuộc sống (bãi đỗ xe, giao thông thông minh). Đồng thời bài toán này kết hợp được nhiều kiến thức AI: computer vision, object detection, OCR.

---

### Đề tài này giải quyết bài toán gì trong thực tế?

> **Gợi ý trả lời:**
> - Tự động hóa việc đọc biển số xe thay vì con người nhập thủ công
> - Quản lý bãi đỗ xe tự động
> - Phát hiện vi phạm giao thông
> - Quản lý ra vào tòa nhà, khu công nghiệp

---

### Em có thể tóm tắt ngắn gọn luồng hoạt động của hệ thống không?

> **Gợi ý trả lời:** Upload ảnh → YOLOv8 phát hiện vị trí biển số → Cắt biển số ra → PaddleOCR đọc ký tự → Regex format thành biển số VN → Hiển thị kết quả.

---

### Tại sao lại chia bài toán thành 2 giai đoạn: Detect + OCR thay vì làm trực tiếp?

> **Gợi ý trả lời:** Nếu làm trực tiếp sẽ rất phức tạp và độ chính xác thấp. Chia nhỏ thành:
> - Detect: chỉ cần tìm vị trí biển số
> - OCR: chỉ cần đọc ký tự trên vùng đã cắt
> Mỗi giai đoạn dùng model chuyên dụng sẽ chính xác hơn.

---

### Tại sao không dùng rule-based (ví dụ: tìm vùng trắng, chữ đen)?

> **Gợi ý trả lời:**
> - Biển số có nhiều vị trí, kích thước khác nhau
> - Điều kiện ánh sáng, góc chụp đa dạng
> - Nhiều loại biển số (xe máy, ô tô, 1 dòng, 2 dòng)
> - Rule-based không xử lý tốt các trường hợp biến động

---

## 2. Câu Hỏi Về Kiến Trúc

### Sơ đồ luồng hoạt động của dự án là gì?

> **Gợi ý trả lời:**
> ```
> Upload → Detect (YOLO) → Crop → OCR (Paddle) → Format (Regex) → Display
> ```

---

### Tại sao cần tách code thành nhiều file module thay vì viết tất cả trong app.py?

> **Gợi ý trả lời:**
> - Dễ bảo trì, sửa lỗi
> - Tái sử dụng code (có thể import module khác vào dự án khác)
> - Dễ test từng phần riêng lẻ
> - Code rõ ràng, dễ đọc hơn

---

### File nào đóng vai trò gì trong dự án?

> **Gợi ý trả lời:**
> | File | Vai trò |
> |------|---------|
> | `app.py` | Giao diện Streamlit, điều phối luồng chính |
> | `detect_plate.py` | Phát hiện vị trí biển số bằng YOLOv8 |
> | `crop_plate.py` | Cắt vùng biển số từ bounding box |
> | `ocr_plate.py` | Đọc ký tự bằng PaddleOCR |
> | `plate_postprocess.py` | Format kết quả theo chuẩn VN |

---

### Session state trong Streamlit là gì? Tại sao cần dùng?

> **Gợi ý trả lời:** Session state lưu trạng thái của ứng dụng giữa các lần tương tác. Nếu không có session state, mỗi lần bấm nút Streamlit sẽ chạy lại từ đầu và mất kết quả trước đó.

---

### `@st.cache_resource` là gì? Tại sao cần cache model?

> **Gợi ý trả lời:** Cache để model chỉ load một lần, không load lại mỗi lần chạy. Model YOLO + OCR nặng (~100MB), nếu load lại liên tục sẽ rất chậm.

---

## 3. Câu Hỏi Về YOLOv8

### YOLO viết tắt của gì? Tại sao gọi là "You Only Look Once"?

> **Gợi ý trả lời:** YOLO = You Only Look Once. Tên gọi đến từ việc model chỉ cần qua ảnh một lần (một forward pass) để phát hiện tất cả đối tượng, thay vì scan nhiều lần như các method cũ.

---

### YOLOv8 trả về kết quả gì?

> **Gợi ý trả lời:** YOLOv8 trả về:
> - `xyxy`: tọa độ bounding box (x1, y1, x2, y2)
> - `conf`: confidence score (độ tin cậy)
> - `cls`: class prediction

---

### Confidence score là gì?

> **Gợi ý trả lời:** Confidence score là độ tin cậy của model đối với kết quả phát hiện, từ 0 đến 1. Càng gần 1 thì model càng chắc chắn đó là biển số.

---

### Tại sao chọn YOLOv8 thay vì các model object detection khác?

> **Gợi ý trả lời:**
> - Nhanh, phù hợp real-time
> - Độ chính xác cao
> - Kích thước model nhỏ
> - Dễ sử dụng, documentation tốt
> - Cộng đồng lớn

---

### File `plate_yolo.pt` là gì?

> **Gợi ý trả lời:** Đó là model weight của YOLOv8 đã được train sẵn trên dataset biển số Việt Nam. File này chứa các tham số của neural network sau khi huấn luyện.

---

### Em có train model YOLOv8 này không?

> **Gợi ý trả lời:** (Tùy实际情况) Nếu có: nói qua quá trình train. Nếu không: model được download từ nguồn có sẵn, nhóm chỉ sử dụng để inference (suy luận).

---

### Bounding box là gì? Format xyxy là gì?

> **Gợi ý trả lời:**
> - Bounding box: hình chữ nhật bao quanh đối tượng
> - xyxy: tọa độ (x1, y1) là góc trên trái, (x2, y2) là góc dưới phải

---

## 4. Câu Hỏi Về OCR

### OCR viết tắt của gì?

> **Gợi ý trả lời:** OCR = Optical Character Recognition - Nhận dạng ký tự quang học.

---

### Tại sao chọn PaddleOCR thay vì Tesseract?

> **Gợi ý trả lời:**
> - PaddleOCR chính xác hơn với tiếng Anh/Việt
> - Hỗ trợ angle classification (tự động xoay ảnh)
> - Dễ tích hợp vào Python
> - Tesseract thường phải xử lý tiền xử lý nhiều

---

### `use_angle_cls=True` trong PaddleOCR nghĩa là gì?

> **Gợi ý trả lời:** Bật tính năng phân loại góc xoay. Model sẽ tự động phát hiện và xoay ảnh về đúng hướng trước khi đọc ký tự.

---

### Tại sao `lang="en"` mà không phải `"vi"` hay `"ch"`?

> **Gợi ý trả lời:** Biển số Việt Nam chỉ chứa:
> - Chữ cái Latin: A-Z
> - Số: 0-9
> Không có chữ cái tiếng Việt có dấu, nên dùng model tiếng Anh là phù hợp và chính xác nhất.

---

### PaddleOCR trả về kết quả như thế nào?

> **Gợi ý trả lời:**
> ```python
> result = ocr.ocr(img)
> # Trả về: [[[bbox, (text, confidence)]], ...]
> # Ví dụ: [[[[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ('29Y3-78729', 0.95)]]]
> ```

---

### OCR có thể bị sai ở đâu?

> **Gợi ý trả lời:**
> - Ký tự giống nhau: 0/O, 1/I/l, 8/B, 5/S, Z/2
> - Ảnh mờ, thiếu sáng, chói
> - Góc nghiêng quá lớn
> - Biển số cũ, bẩn, mờ chữ

---

## 5. Câu Hỏi Về Xử Lý Ảnh

### Tại sao cần chuyển RGB sang BGR trong OpenCV?

> **Gợi ý trả lời:** OpenCV mặc định dùng BGR format trong khi PIL Image và hầu hết thư viện khác dùng RGB. Nếu không chuyển, màu sắc sẽ bị sai (đỏ thành xanh, xanh thành đỏ).

---

### `crop_plate` làm gì? Tại sao cần resize về width=320?

> **Gợi ý trả lời:**
> - Crop: cắt vùng biển số theo bounding box
> - Resize width=320: đủ lớn để OCR đọc chính xác, không quá lớn để xử lý nhanh

---

### Tại sao resize phải giữ tỉ lệ (aspect ratio)?

> **Gợi ý trả lời:** Nếu không giữ tỉ lệ, biển số sẽ bị méo, biến dạng, làm OCR đọc sai. Giữ tỉ lệ đảm bảo biển số giữ được hình dáng gốc.

---

### Code crop `img[y1:y2, x1:x2]` nghĩa là gì?

> **Gợi ý trả lời:** OpenCV slicing: `[y, x]` - cắt từ dòng y1 đến y2, cột x1 đến x2. Lưu ý y trước x sau!

---

## 6. Câu Hỏi Về Hậu Xử Lý

### Tại sao cần hậu xử lý (postprocessing)?

> **Gợi ý trả lời:** OCR trả về raw text có thể:
> - Sai format (thiếu/trừ dấu gạch)
> - Dư khoảng trắng
> - Chữ thường/chưa chuẩn hóa
> Hậu xử lý để format thành biển số VN chuẩn: `XXY-XXXXX`

---

### Regex `\d{2}[A-Z]{1,2}\d{4,5}` nghĩa là gì?

> **Gợi ý trả lời:**
> - `\d{2}`: 2 chữ số (mã tỉnh)
> - `[A-Z]{1,2}`: 1-2 chữ cái (seri)
> - `\d{4,5}`: 4-5 chữ số (số xe)

---

### Biển số Việt Nam có những format nào?

> **Gợi ý trả lời:**
> - 1 dòng: `XXY-XXXXX` (ví dụ: `29Y3-78729`)
> - 2 dòng: dòng trên mã tỉnh, dòng dưới seri+số
> - Xe máy: 2 số + 1 chữ + 5 số
> - Ô tô: 2 số + 2 chữ + 4 số (hoặc 5 số)

---

### Nếu OCR đọc sai ký tự (0 thành O, 1 thành I) thì sao?

> **Gợi ý trả lời:** Hiện tại code chưa xử lý trường hợp này. Có thể cải tiến bằng:
> - Context-aware correction
> - Dictionary lookup
> - Second pass với model khác

---

## 7. Câu Hỏi Về Streamlit/UI

### Tại sao chọn Streamlit thay vì Flask/Django?

> **Gợi ý trả lời:**
> - Streamlit chuyên cho ML/AI apps
> - Code ít, nhanh prototyping
> - Tự động reload khi code thay đổi
> - Không cần viết HTML/CSS/JS

---

### Streamlit hoạt động như thế nào?

> **Gợi ý trả lời:** Streamlit chạy script Python từ đầu đến cuối mỗi khi có tương tác (bấm nút, upload file). Kết quả được render thành giao diện web.

---

### `st.rerun()` là gì? Tại sao cần dùng?

> **Gợi ý trả lời:** `st.rerun()` chạy lại script từ đầu. Dùng khi muốn cập nhật UI sau khi thay đổi session state (ví dụ: bấm nút "Xem chi tiết").

---

### Tại sao dùng BytesIO để lưu ảnh?

> **Gợi ý trả lời:** BytesIO cho phép xử lý file trong memory mà không cần ghi ra disk. Nhanh hơn và không tạo file tạm.

---

## 8. Câu Hỏi Về Kết Quả

### Làm sao để biết kết quả chính xác hay không?

> **Gợi ý trả lời:**
> - So sánh với ground truth (biển số thực)
> - Confidence score cao (>0.8) thường chính xác
> - Kiểm tra bằng mắt trên giao diện

---

### Hệ thống có xử lý được video không?

> **Gợi ý trả lời:** Có. Video được chia thành frames, mỗi frame được xử lý như ảnh. Để tối ưu, code skip frame (mỗi 5 frame xử lý 1 lần).

---

### Tại sao cần skip frame khi xử lý video?

> **Gợi ý trả lời:**
> - Tăng tốc độ xử lý
> - Giảm tải CPU/GPU
> - Các frame liên tiếp thường giống nhau, không cần xử lý tất cả

---

### Hệ thống có hỗ trợ nhiều biển số trong một ảnh không?

> **Gợi ý trả lời:** Có. YOLOv8 phát hiện tất cả biển số trong ảnh. Code loop qua từng biển số để OCR và format riêng.

---

### Limitations (hạn chế) của dự án là gì?

> **Gợi ý trả lời:**
> - Phụ thuộc chất lượng ảnh
> - Không có metric đánh giá chi tiết
> - Regex chỉ hỗ trợ format phổ biến
> - Không có logging, database
> - Model fix, không train lại

---

## 9. Câu Hỏi Mở Rộng

### Em sẽ cải thiện dự án như thế nào nếu có thêm thời gian?

> **Gợi ý trả lời:**
> - Thêm metrics đánh giá (accuracy, precision, recall)
> - Fine-tune model trên dataset VN lớn hơn
> - Data augmentation
> - Thêm logging, database lưu lịch sử
> - Tạo API endpoint (FastAPI)
> - Docker container

---

### Nếu muốn deploy lên thực tế, em sẽ làm gì?

> **Gợi ý trả lời:**
> - Container hóa với Docker
> - Deploy lên cloud (AWS, GCP, Azure)
> - Thêm authentication
> - Thêm database lưu lịch sử
> - Monitoring, logging

---

### Em học được gì từ dự án này?

> **Gợi ý trả lời:** (Tùy cá nhân)
> - Kỹ thuật: Computer vision, OCR, Object detection
> - Tool: Streamlit, OpenCV, YOLO, PaddleOCR
> - Kỹ năng: Làm việc nhóm, đọc documentation, debug

---

### Khó khăn lớn nhất em gặp phải là gì?

> **Gợi ý trả lời:** (Tùy实际情况)
> - Ví dụ: Hiểu format kết quả YOLO/PaddleOCR
> - Ví dụ: Xử lý video bị lag
> - Ví dụ: Format biển số VN phức tạp

---

### Nếu em phải làm lại từ đầu, em sẽ làm gì khác?

> **Gợi ý trả lời:** (Tùy cá nhân)
> - Ví dụ: Thêm unit tests
> - Ví dụ: Chia nhỏ module sớm hơn
> - Ví dụ: Logging ngay từ đầu

---

## 📝 Tips Trả Lời Phỏng Vấn

1. **Ngắn gọn, súc tích**: Giảng viên không thích dài dòng. Đi thẳng vào vấn đề.
2. **Dùng ví dụ**: Nếu có thể, cho ví dụ cụ thể từ code của dự án.
3. **Thành thật**: Không biết thì nói không biết, nhưng cho biết sẽ tìm hiểu.
4. **Chuẩn bị demo**: Nếu có thể, demo trực tiếp trên hệ thống.
5. **Đọc báo cáo kỹ**: Nhiều câu hỏi có câu trả lời trong báo cáo kỹ thuật.

---

## 🎯 Câu Hỏi "Chí mạng" (Dễ bị hỏi nhất)

| Câu hỏi | Mức độ |
|---------|--------|
| Tóm tắt luồng hoạt động | ⭐⭐⭐⭐⭐ |
| Tại sao YOLO + OCR? | ⭐⭐⭐⭐⭐ |
| Confidence score là gì? | ⭐⭐⭐⭐ |
| Bounding box là gì? | ⭐⭐⭐⭐ |
| Tại sao cần hậu xử lý? | ⭐⭐⭐⭐ |
| Session state là gì? | ⭐⭐⭐ |
| Hạn chế của dự án? | ⭐⭐⭐⭐⭐ |
| Cải tiến gì nếu có thời gian? | ⭐⭐⭐⭐ |

---

*Chúc các bạn bảo vệ dự án thành công! 🎉*
