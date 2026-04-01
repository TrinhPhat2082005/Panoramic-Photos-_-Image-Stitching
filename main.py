import cv2
import glob
import os
import numpy as np
from src.feature_extractor import extract_features
from src.matcher import match_features
from src.homography import get_homography
from src.blender import warp_and_blend_all
from src.utils import preprocess_image, cylindrical_warp
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chương trình ví dụ lấy tham số")
    
    parser.add_argument("-method", help="Nhập phương thức bạn muốn sử dụng")

    args = parser.parse_args()

    if args.method:
        print(f"Phương thức bạn đã chọn là: {args.method}")
    else:
        print("Bạn chưa nhập phương thức.")
    METHOD = args.method
    
    if METHOD in ['ORB', 'AKAZE', 'BRISK']:
         RATIO = 0.85 
    else: # SIFT 
        RATIO = 0.75 
         
    output_path = "data/output_images"
    folder_path = "data/BK-H6-imgs"
    file_pattern = f"{folder_path}/*.jpg"

    os.makedirs(output_path, exist_ok=True)

    image_list = sorted(glob.glob(file_pattern))
    if not image_list:
        raise FileNotFoundError(f"Không tìm thấy ảnh nào trong thư mục {folder_path}")
    
    print(f"--- Bắt đầu Panorama với thuật toán: {METHOD} ---")
    
    images = []
    grays = []
    
    for img_path in image_list:
        raw_img = cv2.imread(img_path)
        img = preprocess_image(raw_img, scale=0.5)
        cyl_img = cylindrical_warp(img)
        gray = cv2.cvtColor(cyl_img, cv2.COLOR_BGR2GRAY)
        
        images.append(cyl_img)
        grays.append(gray)

    n = len(images)
    if n < 2:
        print("Cần ít nhất 2 ảnh để ghép.")
        exit()

    kps_all = []
    des_all = []
    import time
    start_time = time.time()
    
    # Extract features
    for i, gray in enumerate(grays):
        kps, des = extract_features(gray, method=METHOD)
        kps_all.append(kps) 
        des_all.append(des)
        print(f"Ảnh {i}: Tìm thấy {len(kps)} keypoints")

    # Match consecutive pairs
    H_pair = {}
    for i in range(n - 1):
        matches = match_features(des_all[i+1], des_all[i], method=METHOD, ratio=RATIO)
        print(f"Khớp {i+1} -> {i}: {len(matches)} matches")
        
        H, status = get_homography(kps_all[i+1], kps_all[i], matches)
        if H is None:
            raise ValueError(f"Không thể tính Homography giữa ảnh {i+1} và {i}")
        H_pair[i] = H

    # Map all to center image
    center_idx = n // 2
    H_to_center = [np.eye(3, dtype=np.float32) for _ in range(n)]

    for i in range(center_idx + 1, n):
        H_to_center[i] = H_to_center[i-1].dot(H_pair[i-1])

    for i in range(center_idx - 1, -1, -1):
        H_inv = np.linalg.inv(H_pair[i])
        H_to_center[i] = H_to_center[i+1].dot(H_inv)

    # Warp and blend
    print("Đang tiến hành Warp và Feather Blending...")
    final_pano = warp_and_blend_all(images, H_to_center)

    output_file = os.path.join(output_path, f'panorama_{METHOD}.jpg')
    cv2.imwrite(output_file, final_pano)
    
    print(f"--- Hoàn thành ({METHOD}) ---")
    print(f"Thời gian xử lý: {time.time() - start_time:.2f} giây")
    print("Ảnh kết quả:", output_file)