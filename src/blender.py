import cv2
import numpy as np

def create_mask_from_content(img):
    """
    Tạo mask từ phần nội dung thực của ảnh (loại bỏ vùng đen tuyệt đối).
    Sau đó áp dụng distanceTransform để lấy trọng số mượt dần từ tâm.
    """
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    
    cv2.normalize(dist, dist, 0, 1, cv2.NORM_MINMAX)
    
    return dist.astype(np.float32)

def warp_and_blend_all(images, H_to_center):
    """
    Dán tất cả ảnh lên một canvas chung, sử dụng Distance Transform 
    để xoá sạch vết cắt và các điểm đen gây ra bởi cylindrical warp.
    """
    x_min_all, y_min_all = np.inf, np.inf
    x_max_all, y_max_all = -np.inf, -np.inf
    
    for i, img in enumerate(images):
        h, w = img.shape[:2]
        corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, H_to_center[i])
        [x_min, y_min] = np.int32(warped_corners.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(warped_corners.max(axis=0).ravel() + 0.5)
        x_min_all, y_min_all = min(x_min_all, x_min), min(y_min_all, y_min)
        x_max_all, y_max_all = max(x_max_all, x_max), max(y_max_all, y_max)
        
    t_x, t_y = -x_min_all, -y_min_all
    T = np.array([[1, 0, t_x], [0, 1, t_y], [0, 0, 1]], dtype=np.float32)
    
    canvas_w, canvas_h = int(x_max_all - x_min_all), int(y_max_all - y_min_all)
    
    accumulator = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    weight_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    
    for i, img in enumerate(images):
        mask = create_mask_from_content(img)
        
        H_final = T.dot(H_to_center[i])
        warped_img = cv2.warpPerspective(img, H_final, (canvas_w, canvas_h))
        warped_mask = cv2.warpPerspective(mask, H_final, (canvas_w, canvas_h))
        
        accumulator += warped_img.astype(np.float32) * warped_mask[:, :, np.newaxis]
        weight_map += warped_mask
        
    weight_map_3d = np.repeat(weight_map[:, :, np.newaxis], 3, axis=2)

    valid_weights = weight_map_3d > 0
    accumulator[valid_weights] /= weight_map_3d[valid_weights]
    
    return np.uint8(np.clip(accumulator, 0, 255))