# Báo cáo Kỹ thuật: Hệ thống Ghép ảnh Panorama (Toàn cảnh)

Tài liệu này trình bày chi tiết về quy trình (pipeline), các hàm, lớp và giải thích kỹ thuật được áp dụng trong dự án ghép ảnh panorama từ nhiều ảnh đầu vào.

---

## Phần 1: Pipeline - Các bước xử lý chính

Quy trình ghép ảnh được thực hiện qua 6 giai đoạn chính:

1.  **Tiền xử lý ảnh (Preprocessing):**
    *   Đọc ảnh từ thư mục đầu vào.
    *   Resize ảnh về kích thước phù hợp (giảm nhiễu và tăng cường tốc độ xử lý).
    *   **Cylindrical Warping:** Chuyển đổi định dạng ảnh phẳng sang dạng hình trụ để giảm thiểu hiện tượng méo hình (fanning effect) khi ghép nhiều ảnh góc rộng.
    *   Chuyển sang ảnh xám (Grayscale) để phục vụ việc trích xuất đặc trưng.

2.  **Trích xuất đặc trưng (Feature Extraction):**
    *   Sử dụng các thuật toán như SIFT, ORB, AKAZE hoặc BRISK để tìm các điểm đặc trưng (KeyPoints) và mô tả (Descriptors) của từng ảnh.

3.  **Khớp đặc trưng (Feature Matching):**
    *   So sánh các bộ mô tả giữa các cặp ảnh kế tiếp (ví dụ: ảnh 1 với ảnh 2, ảnh 2 với ảnh 3).
    *   Sử dụng **Lowe's Ratio Test** để loại bỏ các điểm khớp sai (outliers).

4.  **Ước lượng Ma trận Homography (Homography Estimation):**
    *   Tính toán ma trận dịch chuyển $H$ giữa từng cặp ảnh dựa trên các điểm đã khớp.
    *   Sử dụng thuật toán **RANSAC** để loại bỏ nhiễu và tìm ra ma trận tối ưu nhất.

5.  **Căn chỉnh toàn cục (Global Alignment):**
    *   Chọn ảnh ở giữa làm gốc (Anchor).
    *   Nhân tích lũy các ma trận Homography để đưa tất cả các ảnh về cùng một hệ tọa độ của ảnh gốc.

6.  **Ghép và Hòa trộn ảnh (Warping & Blending):**
    *   Tạo một Canvas cực đại chứa được toàn bộ các ảnh sau khi dịch chuyển.
    *   Sử dụng **Distance Transform** để tính toán trọng số (mask).
    *   Áp dụng **Feather Blending** (Hòa trộn lông tơ) để làm mờ các vết cắt giữa các ảnh, tạo ra kết quả mượt mà.

---

## Phần 2: Các Hàm và Kỹ thuật sử dụng

| Module (File) | Hàm / Kỹ thuật | Vai trò / Thuật toán sử dụng |
| :--- | :--- | :--- |
| `main.py` | Luồng chính | Điều phối toàn bộ pipeline, tính toán ma trận tích lũy về ảnh trung tâm. |
| `utils.py` | `preprocess_image` | Resize ảnh bằng `cv2.resize`. |
| `utils.py` | `cylindrical_warp` | Thuật toán chiếu hình trụ (Cylindrical Projection). |
| `feature_extractor.py`| `extract_features` | SIFT, ORB, AKAZE, BRISK (tùy chọn ngừoi dùng). |
| `matcher.py` | `match_features` | Brute-Force Matcher + Lowe's Ratio Test. |
| `homography.py` | `get_homography` | `cv2.findHomography` với thuật toán RANSAC. |
| `blender.py` | `create_mask_from_content`| Distance Transform (Tính khoảng cách đến biên để tạo trọng số). |
| `blender.py` | `warp_and_blend_all` | Multi-image Warping & Weighted Averaging (Cân bình quân có trọng số). |

---

## Phần 3: Giải thích Chi tiết Kỹ thuật và Code

### 3.1. Cylindrical Warping (Chiếu hình trụ)
Kỹ thuật này rất quan trọng khi ghép panorama. Nếu để ảnh phẳng, khi ghép nhiều ảnh sẽ gây ra hiện tượng uốn cong quá mức ở các cạnh.
*   **Công thức:** Chuyển đổi tọa độ $(x, y)$ sang tọa độ $(x', y')$ trên mặt trụ.
*   **Code giải thích (`utils.py`):**
    ```python
    # Tính toán lưới tọa độ x, y
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    # Chuyển tâm ảnh về gốc tọa độ (0,0)
    x_c = x - w / 2.0
    y_c = y - h / 2.0
    # Áp dụng công thức chiếu hình trụ
    theta = x_c / focal_length
    h_cyl = y_c / focal_length
    X = np.tan(theta) * focal_length
    Y = h_cyl * np.sqrt(X**2 + focal_length**2)
    ```

### 3.2. Feature Matching & Ratio Test
Để biết ảnh A khớp với ảnh B ở đâu, ta dùng bộ mô tả (Descriptor). Tuy nhiên, có nhiều điểm giống nhau nhưng không phải là một.
*   **Kỹ thuật:** **Lowe's Ratio Test** so sánh khoảng cách của điểm khớp tốt nhất ($d_1$) và điểm khớp tốt thứ hai ($d_2$).
*   **Giải thích code (`matcher.py`):**
    ```python
    # Tìm 2 điểm khớp tốt nhất cho mỗi Keypoint (k=2)
    raw_matches = matcher.knnMatch(desc1, desc2, k=2)
    for m in raw_matches:
        # Nếu điểm gần nhất vượt trội rõ rệt so với điểm thứ hai (thường là 0.75)
        if m[0].distance < ratio * m[1].distance:
            good_matches.append(m[0])
    ```

### 3.3. RANSAC trong Homography
Dù đã có Ratio Test, vẫn còn những điểm khớp sai. **RANSAC** (Random Sample Consensus) sẽ chọn ngẫu nhiên các nhóm điểm để tính Homography, sau đó kiểm tra xem bao nhiêu điểm khác tuân theo ma trận đó (inliers). Ma trận nào có nhiều inliers nhất sẽ được chọn.

### 3.4. Multi-image Alignment (Căn chỉnh đa ảnh)
Chúng ta không ghép nối tiếp lần lượt (A->B, sau đó AB->C) vì lỗi sẽ bị cộng dồn. Thay vào đó:
1.  Tính $H_{i \to i+1}$.
2.  Chọn ảnh giữa (ví dụ ảnh 3 trong bộ 5 ảnh) làm chuẩn.
3.  Ảnh 1 sẽ được chuyển về ảnh 3 qua ma trận: $H_{1 \to 3} = H_{2 \to 3} \times H_{1 \to 2}$.
4.  Việc này giúp giảm sai số lan truyền.

### 3.5. Feather Blending & Distance Transform
Khi đè các ảnh lên nhau, đường biên thường bị lộ (do khác biệt về ánh sáng). 
*   **Kỹ thuật:** Chúng ta tạo một "mặt nạ" trọng số cho mỗi ảnh. Ở trung tâm ảnh, trọng số là 1.0, càng ra gần biên, trọng số càng giảm dần về 0.
*   **Giải thích code (`blender.py`):**
    ```python
    # Tạo mask nhị phân (vùng có ảnh là 255, vùng đen là 0)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    # Tính khoảng cách từ mỗi pixel đến điểm 0 gần nhất (tức là đến biên)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # Chuẩn hóa về [0, 1]
    cv2.normalize(dist, dist, 0, 1, cv2.NORM_MINMAX)
    ```
Khi cộng các ảnh đã nhân với mask này, kết quả tại các vùng chồng lấn sẽ là sự pha trộn mượt mà của cả hai ảnh, loại bỏ hoàn toàn vết cắt sắc cạnh.
