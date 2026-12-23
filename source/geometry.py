"""Geometric verification with RANSAC (fundamental matrix or homography)."""
import cv2, numpy as np

def verify(a, b, model="F", thresh=2.0, iters=2000, method="ransac"):
    """Return (inlier mask, estimated matrix).
    F (fundamental, >= 8 matches): general 3D scene, any camera motion -> epipolar constraint.
    H (homography, >= 4 matches): only valid for planar scenes or pure camera rotation."""
    n = len(a); empty = (np.zeros(n, bool), None)
    if n < (8 if model == "F" else 4): return empty
    try:
        if model == "F" and method == "magsac":
            M, mask = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, thresh, 0.999999, 10000)
        elif model == "F": M, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, thresh, 0.999, iters)
        else:            M, mask = cv2.findHomography(a, b, cv2.RANSAC, thresh, maxIters=iters, confidence=0.999)
    except cv2.error: return empty
    if mask is None or M is None: return empty
    return mask.ravel().astype(bool), M
