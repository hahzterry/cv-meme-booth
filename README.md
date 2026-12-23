# Meme Booth — Real-Time Computer Vision Automatic Meme Filter

Ứng dụng **Computer Vision** thời gian thực tự động nhận diện tư thế tay, cơ thể và vật thể đang cầm qua webcam để hiển thị meme tương ứng theo phong cách **Indie Zine / Instant Photo Booth**.

![Meme Booth Web Studio — Chế độ Chia đôi nhận diện tự động](docs/screenshots/web-booth.png)

## Ảnh demo

### Danh mục 15 tư thế (không kích nhầm khi nói chuyện)
![Bảng 15 tư thế Meme Booth](docs/screenshots/pose-guide-15.jpg)

### Chế độ Góc màn hình (PiP) & Khung xương Debug (MediaPipe + YOLO11n)
![Chế độ Góc màn hình và Khung xương Debug](docs/screenshots/pip-debug.jpg)

## Tính năng nổi bật

- **15 meme chọn lọc có độ chính xác cao** (chỉ kích hoạt bằng cử chỉ tay, tay + điểm neo khuôn mặt, dáng cơ thể hoặc cầm ly — loại bỏ hoàn toàn các meme chỉ dựa vào biểu cảm mặt dễ báo nhầm khi nói chuyện):
  - **2 tay & cơ thể:** Absolute Cinema, Shocked Black Guy, Trade Offer, Khaby Lame, 6-7 Kid, Disappointed Cricket Fan
  - **1 tay & tay + mặt:** Thinking Monkey, Shushing Face, Roll Safe, Thumbs Up Cat, Peace Out, Success Kid, Leonardo DiCaprio Pointing, One Does Not Simply
  - **Vật thể (YOLO11n ONNX):** Hide the Pain Harold (chỉ kích hoạt khi cầm ly/cốc nước trên tay, bỏ qua ly đặt trên bàn)
- **Kiến trúc CV lai (Hybrid V2 Pro):**
  - MediaPipe `GestureRecognizer` + `PoseLandmarker Full` + `FaceLandmarker` + `YOLO11n ONNX`
  - **Personal Few-Shot Learning:** dạy máy học đúng dáng tay và góc camera của riêng bạn chỉ trong 2 giây + hiệu chuẩn trạng thái bình thường (`NEUTRAL`) để chống nhận diện nhầm.
- **Giao diện Zine Photo Booth đồng bộ Web & Desktop:**
  - Ưu tiên mở **Web Booth** tự động trên trình duyệt (`http://127.0.0.1:8765`), hỗ trợ chế độ cửa sổ không viền (`--app`) và cửa sổ OpenCV Desktop (`--desktop`).
  - Hỗ trợ **đổi độ phân giải camera trực tiếp** (preset `360p` đến `1080p Full HD` + nhập `Rộng × Cao` tùy chỉnh trên Web, hoặc phím `R` trên Desktop).
  - 3 bố cục hiển thị: **Chia đôi**, **Góc màn hình (PiP)**, **Toàn màn hình**.

## Khởi chạy nhanh (Windows / Linux / macOS)

Các script khởi chạy sẽ **tự động cài đặt môi trường Python 3.12 (`.venv`), thư viện, 4 model AI và bộ 15 ảnh meme** ở lần chạy đầu tiên rồi tự mở giao diện Web trên trình duyệt:

- **Windows:** double-click `run.bat` (hoặc chạy `run.bat` trong Terminal)
- **macOS:** double-click `run.command` hoặc chạy `./run.sh`
- **Linux:** chạy `./run.sh` (hoặc `python3 run.py`)

### Các tùy chọn dòng lệnh

```bash
python3 run.py                             # Mặc định: mở Web Booth trên trình duyệt
python3 run.py --app                       # Mở cửa sổ App riêng không viền (Chrome/Edge)
python3 run.py --desktop                   # Mở cửa sổ Desktop OpenCV
python3 run.py --no-open                   # Chạy server Web không tự mở trình duyệt
python3 run.py --width 1920 --height 1080  # Chỉ định độ phân giải webcam khởi đầu
python3 run.py --debug                     # Hiện khung xương, cử chỉ ML và khung YOLO
python3 run.py --setup-only                # Chỉ cài đặt dependencies, model & ảnh meme
```

## Kiểm thử

```bash
python3 run.py --setup-only
.venv/bin/python tests/test_detector.py          # Linux/macOS
.venv\Scripts\python.exe tests/test_detector.py  # Windows
```

## License

Phát hành theo giấy phép [MIT License](LICENSE).
