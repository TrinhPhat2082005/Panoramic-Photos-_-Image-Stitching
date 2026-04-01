import cv2
import numpy as np

def preprocess_image(img, scale=0.5):
    """Hàm phụ trợ: Resize ảnh."""
    if scale != 1.0:
        width = int(img.shape[1] * scale)
        height = int(img.shape[0] * scale)
        img = cv2.resize(img, (width, height))
    return img

def cylindrical_warp(img, focal_length=None):
    """
    Project image onto cylinder.
    """
    h, w = img.shape[:2]
    if focal_length is None:
        focal_length = w * 0.8  
        
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    x_c = x - w / 2.0
    y_c = y - h / 2.0
    
    theta = x_c / focal_length
    h_cyl = y_c / focal_length
    
    X = np.tan(theta) * focal_length
    Y = h_cyl * np.sqrt(X**2 + focal_length**2)
    
    map_x = np.float32(X + w / 2.0)
    map_y = np.float32(Y + h / 2.0)
    
    warped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    
    return warped
