# SCRFD OCR biển số xe

Dự án huấn luyện và chạy mô hình phát hiện từng ký tự trên biển số xe. Mô hình phân loại 36 lớp: chữ số `0–9` và chữ in hoa `A–Z`; các hộp ký tự được ghép thành chuỗi biển số sau bước phát hiện.

## Chức năng

- Huấn luyện detector với backbone MobileNet, feature pyramid và các đầu phát hiện ở stride 4, 8, 16, 32.
- Đọc annotation JSON, áp dụng letterbox và augmentation khi huấn luyện.
- Chạy suy luận cho một ảnh hoặc một thư mục ảnh; có thể xuất ảnh đã vẽ kết quả hoặc báo cáo Excel.
- Chuyển đổi annotation YOLO và gộp dữ liệu OCR bổ sung.

## Cấu trúc mã nguồn

| Tệp | Mục đích |
| --- | --- |
| `main.py` | Định nghĩa backbone, detection head, model và tiện ích phát hiện. |
| `train.py` | Huấn luyện và đánh giá detector. |
| `dataset.py` | Đọc annotation, tiền xử lý ảnh và augmentation. |
| `assigner.py`, `losses.py` | Gán nhãn cho điểm phát hiện và tính loss. |
| `process.py` | Suy luận một ảnh, giải mã ký tự và ghi ảnh kết quả. |
| `inferd.py` | Suy luận theo thư mục ảnh. |
| `infer_report_excel.py` | Suy luận và xuất báo cáo `.xlsx`. |
| `infer.py` | Công cụ xem đóng góp dự đoán theo từng stride. |
| `yolotojson.py`, `convert_yolo_dataset_json.py`, `merge_ocr_supplement.py` | Công cụ chuyển đổi/gộp dữ liệu. |
| `rename_by_yolo_labels.py` | Tiện ích đổi tên ảnh theo nhãn YOLO. |

## Yêu cầu

- Python 3.10 trở lên (chưa xác định phiên bản tối thiểu chính thức).
- PyTorch và torchvision có phiên bản tương thích với nhau. Chọn bản CPU/CUDA phù hợp với máy tại trang cài đặt chính thức của PyTorch.
- Các thư viện Python: `numpy`, `Pillow`, `matplotlib`; `openpyxl` để xuất Excel; `PyYAML` cho một số tiện ích dữ liệu.

Tạo môi trường ảo và cài các thư viện:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate      # Windows PowerShell

python -m pip install --upgrade pip
python -m pip install numpy Pillow matplotlib openpyxl PyYAML
# Cài torch và torchvision tương thích theo hướng dẫn chính thức của PyTorch.
```

## Ảnh kiểm thử và dữ liệu huấn luyện

Thư mục `images/` trong workspace hiện chứa ảnh kiểm thử dùng cho suy luận, không phải tập ảnh huấn luyện. `test/` và `test_merged/` là nơi lưu ảnh/kết quả thử nghiệm. Các thư mục này được giữ lại khi đưa toàn bộ dự án lên Git. Hãy chọn repository private nếu ảnh biển số chưa phù hợp để công khai.

Khi huấn luyện, chuẩn bị annotation và ảnh huấn luyện riêng. Không đưa ảnh, nhãn, checkpoint hoặc dữ liệu khách hàng lên repository công khai nếu chưa có quyền chia sẻ.

`train.py` nhận annotation JSON dạng danh sách. Mỗi mẫu có đường dẫn ảnh, hộp `[x1, y1, x2, y2]` và ID lớp tương ứng:

```json
[
  {
    "image": "images/sample.jpg",
    "boxes": [[10, 20, 30, 60]],
    "labels": [10]
  }
]
```

ID lớp là `0–9` cho chữ số và `10–35` cho `A–Z`. Đường dẫn tương đối được nối với `--image-root`. Có thể cung cấp tập validation riêng bằng `--val-annotations`.

## Huấn luyện

```bash
python train.py \
  --annotations /path/to/train.json \
  --val-annotations /path/to/val.json \
  --image-root /path/to/dataset \
  --output-dir runs/traffic \
  --size 640 \
  --epochs 100 \
  --batch-size 8 \
  --device cuda
```

Nếu không có CUDA, bỏ `--device cuda` để chương trình tự chọn thiết bị. Xem toàn bộ tùy chọn bằng `python train.py --help`. Checkpoint và log được ghi vào thư mục output.

## Suy luận

Chạy với một ảnh và checkpoint đã huấn luyện:

```bash
python process.py /path/to/image.jpg \
  --checkpoint /path/to/best.pt \
  --output traffic_result.jpg
```

Chạy trên một thư mục:

```bash
python inferd.py \
  --input-dir /path/to/images \
  --output-dir results \
  --checkpoint /path/to/best.pt
```

Xuất báo cáo Excel:

```bash
python infer_report_excel.py \
  --input-dir /path/to/images \
  --checkpoint /path/to/best.pt \
  --output-xlsx inference_report.xlsx
```

## C++ inference scaffold với ONNX Runtime

`onnx_infer.cpp` là khung inference C++ cho giai đoạn triển khai. Hiện tại file này đọc ảnh, tiền xử lý grayscale + letterbox giống `process.py`, gọi ONNX Runtime và in tên/kích thước các tensor đầu ra. Nó chưa giải mã box/ký tự, chưa chạy NMS và chưa vẽ kết quả.

Chưa có file ONNX trong repository; hiện mới có checkpoint PyTorch `weight/best.pt`. Sau này cần export model sang ONNX, kiểm tra thứ tự và shape của output, rồi mới hoàn thiện bước decode/NMS trong C++.

Yêu cầu build: C++17, OpenCV development files và ONNX Runtime C++ SDK. Trên Linux/macOS với `pkg-config` cho OpenCV, có thể build như sau sau khi tải/cài ONNX Runtime:

```bash
export ONNXRUNTIME_ROOT=/path/to/onnxruntime
g++ -std=c++17 onnx_infer.cpp -o onnx_infer \
  -I"${ONNXRUNTIME_ROOT}/include" \
  -L"${ONNXRUNTIME_ROOT}/lib" \
  -Wl,-rpath,"${ONNXRUNTIME_ROOT}/lib" \
  $(pkg-config --cflags --libs opencv4) \
  -lonnxruntime
```

Khi đã có model ONNX:

```bash
./onnx_infer /path/to/model.onnx /path/to/image.jpg 640
```

Lệnh hiện chỉ kiểm tra session và in raw output để làm rõ interface của model đã export; chưa tạo ra dự đoán dạng biển số.

## Công cụ dữ liệu

Các script chuyển đổi dữ liệu nhận đường dẫn đầu vào/đầu ra qua tham số dòng lệnh. Xem cách dùng cụ thể trước khi chạy:

```bash
python yolotojson.py --help
python convert_yolo_dataset_json.py --help
python merge_ocr_supplement.py --help
python rename_by_yolo_labels.py --help
```



Repository hiện chưa khai báo bộ test tự động, tệp khóa dependency hoặc cấu hình đóng gói. Cần tạo các tệp này khi chốt môi trường triển khai để việc cài đặt có thể tái lập chính xác.

# OCR-SCRFD_BASE-
