import cv2

def extract_features(gray_img, method = "ORB"):
    if method == "SIFT":
        extractor = cv2.SIFT_create()
    elif method == 'ORB':
        extractor = cv2.ORB_create(nfeatures=5000)
    elif method == 'AKAZE':
        extractor = cv2.AKAZE_create()
    elif method == 'BRISK':
        extractor = cv2.BRISK_create()
    else:
        raise ValueError(f"Phương pháp {method} không được hỗ trợ!")
        
    keypoints, descriptors = extractor.detectAndCompute(gray_img, None)
    
    return keypoints, descriptors