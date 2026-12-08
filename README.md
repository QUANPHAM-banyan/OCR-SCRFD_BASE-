# OCR biển số xe — mô hình phát hiện ký tự

Repository này giới thiệu mô-đun AI OCR biển số, được phát triển như một phần của dự án camera giao thông thuộc Bộ Công an Việt Nam. Phạm vi repository là mô hình nhận diện ký tự và pipeline xử lý ảnh; đây không phải toàn bộ hệ thống camera, truy vết hay xử phạt.

Mô hình phát hiện từng ký tự trên biển số với 36 lớp (`0–9`, `A–Z`), sau đó ghép các ký tự thành chuỗi. Mục tiêu của repository là trình bày phần mô hình và quy trình kỹ thuật trong portfolio tuyển dụng.

## Kết quả nổi bật

| Hạng mục | Kết quả |
| --- | --- |
| Quy mô dữ liệu dự án | Khoảng 17.000 ảnh |
| mAP@0.50:0.95 | 0.87 (cao nhất ghi nhận) |
| mAP@0.50 | 0.99 |

`mAP@0.50:0.95` là trung bình AP trên các ngưỡng IoU từ 0.50 đến 0.95. Đây là kết quả cao nhất ghi nhận trong quá trình đánh giá; tập train/validation/test và cấu hình đánh giá cụ thể không được công bố trong repository này. Thư mục `images/` chứa ảnh demo kiểm thử, không phải toàn bộ tập dữ liệu 17.000 ảnh.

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

- Python 3.10 trở lên.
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

## Dữ liệu

Mô hình được phát triển với tập dữ liệu dự án khoảng 17.000 ảnh. Repository chứa một số ảnh demo kiểm thử để minh họa inference; không chứa toàn bộ dataset huấn luyện. Khi chạy huấn luyện, chuẩn bị annotation JSON và đường dẫn ảnh riêng theo định dạng bên dưới.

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
