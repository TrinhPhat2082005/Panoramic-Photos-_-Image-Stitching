import cv2 
import numpy as np 

def get_homography(kps1, kps2, matches, reproj_thresh=4.0):
    if len(matches) > 4:
        pts1 = np.float32([kps1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kps2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        H, status = cv2.findHomography(pts1, pts2, cv2.RANSAC, reproj_thresh)
        return H, status
    else:
        print("Không đủ điểm khớp để tính Homography.")
        return None, None