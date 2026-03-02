# YOLOv11 Helmet Detection Web App

## Giới thiệu

YOLOv11 Helmet Detection Web App là một hệ thống Computer Vision ứng dụng công nghệ Deep Learning để phát hiện và phân loại hành vi đội mũ bảo hiểm trong thời gian thực. Project này được xây dựng nhằm hỗ trợ công tác giám sát an toàn lao động tại các khu vực như công trường xây dựng, nhà máy sản xuất, hoặc các môi trường làm việc yêu cầu trang bị bảo hộ lao động.

Hệ thống sử dụng mô hình YOLOv11 (You Only Look Once version 11) từ Ultralytics - một trong những kiến trúc Object Detection tiên tiến nhất hiện nay, kết hợp với giao diện web trực quan được xây dựng bằng Streamlit, tạo nên một giải pháp dễ sử dụng và hiệu quả cao.

## Mục tiêu

- **Phát hiện tự động**: Nhận diện người có đội và không đội mũ bảo hiểm trong hình ảnh, video hoặc luồng webcam
- **Cảnh báo vi phạm**: Giúp xác định nhanh chóng các trường hợp không tuân thủ quy định an toàn
- **Hỗ trợ giám sát**: Cung cấp công cụ hỗ trợ cho công tác quản lý an toàn lao động
- **Dễ dàng triển khai**: Giao diện web thân thiện, không yêu cầu kiến thức chuyên sâu để sử dụng

## Các chức năng chính

### 1. Phát hiện từ hình ảnh

Cho phép người dùng upload ảnh và nhận kết quả phát hiện ngay lập tức. Hệ thống sẽ:

- Vẽ bounding box xung quanh đối tượng được phát hiện
- Hiển thị nhãn phân loại (Có đội mũ / Không đội mũ)
- Hiển thị độ tin cậy (confidence score) của mỗi prediction
- Thống kê số lượng từng loại đối tượng

![Image Detection Demo](docs/images_demo/img_demo01.png)

### 2. Phát hiện từ video

Xử lý file video và phát hiện đối tượng trên từng frame:

- Hỗ trợ các định dạng video phổ biến (MP4, AVI, MOV, ...)
- Hiển thị video đã được xử lý với các bounding box
- Theo dõi số lượng phát hiện theo thời gian
- Xuất thống kê tổng quan sau khi xử lý

![Video Detection Demo](docs/video_demo/video_demo1.gif)

### 3. Phát hiện từ webcam (Real-time)

Phát hiện trực tiếp từ camera:

- Xử lý luồng video real-time từ webcam
- Cập nhật kết quả liên tục
- Phù hợp cho mục đích giám sát trực tiếp
- Có thể điều chỉnh các tham số trong quá trình chạy

![Webcam Detection Demo](docs/video_demo/video_demo02.gif)

### 4. Tùy chỉnh tham số

Người dùng có thể điều chỉnh:

- **Confidence Threshold**: Ngưỡng tin cậy (0.1 - 1.0) - Chỉ hiển thị các detection có độ tin cậy cao hơn ngưỡng này
- **IoU Threshold**: Ngưỡng IoU (0.1 - 1.0) - Sử dụng cho Non-Maximum Suppression để loại bỏ các bounding box trùng lặp

### 5. Lịch sử và thống kê

Hệ thống lưu trữ và hiển thị:

- Lịch sử các lần phát hiện
- Thống kê số lượng đối tượng theo từng loại
- Dữ liệu được trình bày dưới dạng bảng dễ đọc

## Công nghệ sử dụng

### Core Technologies

- **Python 3.x**: Ngôn ngữ lập trình chính
- **YOLOv11 (Ultralytics)**: Framework Deep Learning cho Object Detection
- **Streamlit**: Framework để xây dựng giao diện web tương tác
- **OpenCV**: Thư viện xử lý hình ảnh và video
- **PyTorch**: Backend cho mô hình Deep Learning

### Supporting Libraries

- **NumPy**: Xử lý mảng và tính toán số học
- **Pandas**: Quản lý và phân tích dữ liệu dạng bảng
- **Pillow (PIL)**: Xử lý và thao tác hình ảnh
- **ONNX Runtime**: Tối ưu hóa inference cho mô hình ONNX

### Model Format

- **PyTorch (.pt)**: Format chính cho training và inference
- **ONNX (.onnx)**: Format tối ưu cho deployment và cross-platform compatibility

## Cách hệ thống hoạt động

### 1. Kiến trúc tổng quan

```
User Input (Image/Video/Webcam)
          ↓
    Preprocessing
          ↓
    YOLOv11 Model
          ↓
    Post-processing (NMS)
          ↓
    Visualization
          ↓
    Display Results
```

### 2. Quy trình xử lý chi tiết

#### Bước 1: Tiền xử lý (Preprocessing)

- Đọc dữ liệu đầu vào (ảnh, video, hoặc webcam frame)
- Resize ảnh về kích thước phù hợp với model (thường là 640x640)
- Chuẩn hóa giá trị pixel về khoảng [0, 1]
- Chuyển đổi format màu nếu cần thiết (BGR to RGB)

#### Bước 2: Inference với YOLOv11

- Model nhận đầu vào là tensor đã được chuẩn hóa
- Thực hiện forward pass qua các layer của neural network
- Output là các predictions bao gồm:
  - Tọa độ bounding box (x, y, width, height)
  - Class probabilities (xác suất cho mỗi class)
  - Confidence score (độ tin cậy của detection)

#### Bước 3: Hậu xử lý (Post-processing)

- **Non-Maximum Suppression (NMS)**: Loại bỏ các bounding box trùng lặp
  - Sắp xếp các box theo confidence score
  - Loại bỏ các box có IoU > threshold với box có score cao hơn
- **Confidence Filtering**: Chỉ giữ lại các detection có confidence > threshold
- Chuyển đổi tọa độ về không gian ảnh gốc

#### Bước 4: Visualization

- Vẽ bounding box với màu sắc phân biệt:
  - Xanh lá: Có đội mũ bảo hiểm
  - Đỏ: Không đội mũ bảo hiểm
- Hiển thị label và confidence score
- Tạo thống kê tổng quan

### 3. Giải thích thuật toán YOLO

**YOLO (You Only Look Once)** là một kiến trúc Object Detection sử dụng phương pháp one-stage:

- **Chia lưới (Grid Division)**: Chia ảnh thành grid cells (ví dụ 20x20)
- **Prediction**: Mỗi cell dự đoán nhiều bounding boxes và class probabilities
- **Single Pass**: Chỉ cần một lần forward pass qua network (rất nhanh)
- **End-to-End**: Training từ đầu đến cuối, tối ưu hóa trực tiếp detection performance

**YOLOv11** cải tiến so với các phiên bản trước:

- Kiến trúc backbone mạnh mẽ hơn
- Độ chính xác cao hơn với cùng tốc độ
- Tối ưu hóa cho cả accuracy và speed

## Hướng dẫn cài đặt

### Yêu cầu hệ thống

- Python 3.8 trở lên
- Webcam (nếu sử dụng chức năng phát hiện real-time)
- RAM: Tối thiểu 4GB (khuyến nghị 8GB)
- Hệ điều hành: Windows, Linux, hoặc macOS

### Bước 1: Clone repository

```bash
git clone https://github.com/trwfng24/YOLOv11-Helmet-Detection.git
cd YOLOv11-Helmet-Detection
```

### Bước 2: Tạo môi trường ảo (Virtual Environment)

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

Sau khi activate, bạn sẽ thấy `(venv)` xuất hiện ở đầu dòng lệnh.

### Bước 3: Cài đặt dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Hướng dẫn sử dụng

### Chạy ứng dụng

Từ thư mục gốc của project:

```bash
cd src
streamlit run main.py
```

Hoặc trên Windows:

```bash
cd src
py -m streamlit run main.py
```

Ứng dụng sẽ tự động mở trên trình duyệt mặc định tại địa chỉ `http://localhost:8501`

### Sử dụng giao diện

1. **Chọn nguồn dữ liệu**: Chọn một trong ba tùy chọn (Hình ảnh, Video, Webcam)
2. **Điều chỉnh tham số**: Sử dụng sidebar để tùy chỉnh confidence threshold và IoU threshold
3. **Upload/Bắt đầu**:
   - Với ảnh/video: Click để upload file
   - Với webcam: Click để bắt đầu stream
4. **Xem kết quả**: Kết quả sẽ hiển thị cùng với thống kê
5. **Kiểm tra lịch sử**: Xem lịch sử phát hiện ở phần dưới cùng

### Dừng ứng dụng

Nhấn `Ctrl + C` trong terminal để dừng server Streamlit.

## Cấu trúc thư mục

```
YOLOv11-Helmet-Detection/
│
├── models/                      # Thư mục chứa model files
│   ├── best.pt                  # Model PyTorch đã train (best checkpoint)
│   ├── best.onnx                # Model ONNX format (best)
│   ├── bestyolo.pt              # Alternative PyTorch model
│   ├── bestyolo.onnx            # Alternative ONNX model
│   └── last.pt                  # Model checkpoint cuối cùng
│
├── src/                         # Source code chính
│   ├── main.py                  # Entry point - Streamlit app
│   ├── requirements.txt         # Python dependencies cho src
│   │
│   ├── config/                  # Configuration modules
│   │   ├── __init__.py
│   │   └── model_loader.py      # Load và khởi tạo YOLO model
│   │
│   ├── core/                    # Core processing modules
│   │   ├── __init__.py
│   │   ├── image_processing.py  # Xử lý phát hiện từ ảnh
│   │   ├── video_processing.py  # Xử lý phát hiện từ video
│   │   └── webcam_processing.py # Xử lý phát hiện từ webcam
│   │
│   └── utils/                   # Utility modules
│       ├── __init__.py
│       ├── log_history.py       # Quản lý lịch sử phát hiện
│       └── visualization.py     # Vẽ bounding boxes và labels
│
├── test/                        # Test files và sample data
│
├── requirements.txt             # Python dependencies cho toàn project
└── Readme.md                    # Tài liệu hướng dẫn (file này)
```

### Giải thích các module chính

- **main.py**: File khởi chạy ứng dụng Streamlit, quản lý UI và điều phối các module
- **model_loader.py**: Tải model YOLOv11 vào memory, xử lý cấu hình model
- **image_processing.py**: Logic xử lý detection cho ảnh tĩnh
- **video_processing.py**: Logic xử lý detection cho video files
- **webcam_processing.py**: Logic xử lý detection real-time từ webcam
- **log_history.py**: Lưu trữ và tạo báo cáo từ lịch sử phát hiện
- **visualization.py**: Chứa các hàm vẽ bounding boxes, labels lên ảnh/video

## Đóng góp

Mọi đóng góp để cải thiện project đều được hoan nghênh. Bạn có thể đóng góp bằng cách:

### Báo lỗi (Bug Report)

Nếu phát hiện lỗi, vui lòng tạo Issue với thông tin:

- Mô tả lỗi chi tiết
- Các bước để tái hiện lỗi
- Môi trường (OS, Python version, ...)
- Screenshots (nếu có)

### Đề xuất tính năng (Feature Request)

Nếu có ý tưởng cải tiến, vui lòng tạo Issue với:

- Mô tả tính năng đề xuất
- Lý do tại sao tính năng này hữu ích
- Ví dụ use case

### Pull Request

1. Fork repository này
2. Tạo branch mới cho feature (`git checkout -b feature/TenTinhNang`)
3. Commit các thay đổi (`git commit -m 'Thêm tính năng XYZ'`)
4. Push lên branch (`git push origin feature/TenTinhNang`)
5. Tạo Pull Request với mô tả chi tiết

## Tác giả

**Nguyễn Công Trường**

- Email: [truongnc1602@gmail.com]

---

## License

Project này được phát triển cho mục đích học tập và nghiên cứu.
