import cv2

def match_features(desc1, desc2, method="ORB", ratio=0.75):
    
    if method in ['SIFT']:
        norm_type = cv2.NORM_L2
    elif method in ['ORB', 'AKAZE', 'BRISK']:
        norm_type = cv2.NORM_HAMMING
    else:
        norm_type = cv2.NORM_L2 
        
    matcher = cv2.BFMatcher(norm_type)
    

    if desc1 is None or desc2 is None:
        return []
        
    raw_matches = matcher.knnMatch(desc1, desc2, k=2)
    
    good_matches = []
    for m in raw_matches:
        if len(m) == 2:
            if m[0].distance < ratio * m[1].distance:
                good_matches.append(m[0])
            
    return good_matches
