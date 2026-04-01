# Panoramic Image Stitching Pipeline

Dự án này triển khai một pipeline xử lý ảnh toàn cảnh (Panorama) chuyên nghiệp sử dụng OpenCV. Hệ thống hỗ trợ nhiều thuật toán trích xuất đặc trưng khác nhau (SIFT, ORB, AKAZE, BRISK) và áp dụng các kỹ thuật xử lý hình học tiên tiến để tạo ra kết quả sắc nét, không bị méo và không để lại vệt đen tại các điểm ghép.

## 📁 Cấu trúc Dự án

```text
├── main.py              # Điểm chạy chính của chương trình (Orchestration)
├── src/
│   ├── feature_extractor.py # Trích xuất Keypoints & Descriptors (SIFT, ORB...)
│   ├── matcher.py           # Khớp các điểm đặc trưng (Lowe's Ratio Test)
│   ├── homography.py        # Tính toán ma trận biến đổi RANSAC
│   ├── blender.py           # Hoà trộn ảnh (Distance Transform & Feathering)
│   └── utils.py             # Tiền xử lý (Cylindrical Warp & Resize)
└── data/
    ├── BK-H6-imgs/      # Thư mục chứa ảnh đầu vào
    └── output_images/   # Thư mục lưu kết quả panorama
```

## 🚀 Tính năng & Thuật toán nổi bật

### 1. Cylindrical Warping (Chiếu trụ)
*   **Vấn đề:** Khi chụp ảnh góc rộng (Wide angle), góc nhìn phẳng (Perspective) khiến các vật thể ở rìa bị kéo giãn cực mạnh (Fanning effect), dẫn tới ma trận Homography bị phóng đại quá mức và gây lỗi tràn bộ nhớ (OOM).
*   **Giải pháp:** Áp dụng `cylindrical_warp` để bẻ cong các bức ảnh thành hình trụ trước khi ghép. Điều này biến các phép xoay camera thành các phép tịnh tiến (translation) đơn giản, giúp ảnh không bị méo và tiết kiệm RAM.

### 2. Global Homography to Center (Hệ quy chiếu tâm)
*   **Cải tiến:** Thay vì ghép nối tiếp 1-2, 12-3 (gây nhoè tích luỹ), pipeline xác định một ảnh ở trung tâm danh sách (Center Image) làm gốc toạ độ.
*   **Cách thức:** Từng ảnh trong danh sách chỉ được Warp **một lần duy nhất** trực tiếp về hệ quy chiếu của ảnh tâm, giúp giữ nguyên độ sắc nét (sharpness) cho toàn bộ bức Panorama.

### 3. Advanced Feather Blending (Hoà trộn Distance Transform)
*   **Vấn đề:** Các vệt đen răng cưa xuất hiện tại các mép ảnh sau khi chiếu trụ.
*   **Giải pháp:** Pipeline sử dụng `Distance Transform` trên phần nội dung thực của ảnh (non-zero pixels). Trọng số được tính toán mượt dần từ tâm ra viền thực tế của vật thể, giúp triệt tiêu hoàn toàn các vệt đen và tạo sự chuyển tiếp màu sắc cực kỳ tự nhiên.

## 🛠️ Cài đặt & Sử dụng

### Cài đặt thư viện:
```bash
pip install opencv-python numpy
```

### Cách chạy:
Sử dụng tham số `-method` để chọn thuật toán trích xuất đặc trưng:
```bash
# Sử dụng SIFT (Chính xác cao nhất)
python main.py -method SIFT

# Sử dụng AKAZE (Tốc độ cao, độ ổn định tốt)
python main.py -method AKAZE

# Sử dụng ORB (Nhanh nhất)
python main.py -method ORB

# Sử dụng BRISK
python main.py -method BRISK
```

## 📊 Kết quả so sánh sơ bộ

| Thuật toán | Độ ổn định | Tốc độ | Khuyến nghị |
| :--- | :--- | :--- | :--- |
| **SIFT** | ⭐⭐⭐⭐⭐ | Trung bình | Tốt nhất cho ảnh phong cảnh kiến trúc. |
| **AKAZE** | ⭐⭐⭐⭐ | Nhanh | Cân bằng hoàn hảo giữa tốc độ và chất lượng. |
| **ORB** | ⭐⭐⭐ | Rất nhanh | Phù hợp cho thiết bị cấu hình thấp. |
| **BRISK** | ⭐⭐⭐ | Trung bình | Tìm thấy rất nhiều keypoints nhưng tốn thời gian khớp. |

---
*Dự án được xây dựng cho bài tập lớn Computer Vision (BTL3).*
