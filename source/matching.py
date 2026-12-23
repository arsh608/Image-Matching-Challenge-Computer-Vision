"""Descriptor matching with OpenCV matchers + Lowe's ratio test."""
import cv2, numpy as np

def make_matcher(method, matcher="bf"):
    """SIFT: float descriptors -> L2 distance. ORB: binary descriptors -> Hamming distance."""
    if matcher == "flann":
        if method == "sift": return cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        return cv2.FlannBasedMatcher(dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1), dict(checks=50))
    return cv2.BFMatcher(cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING)

def knn(d1, d2, method, matcher="bf"):
    """Raw 2-nearest-neighbour matches (list of (m, n) pairs)."""
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2: return []
    return [p for p in make_matcher(method, matcher).knnMatch(d1, d2, k=2) if len(p) == 2]

def ratio_filter(pairs, ratio=0.75):
    """Keep m only if it is clearly better than the second-best candidate n."""
    return [m for m, n in pairs if m.distance < ratio * n.distance]

def to_points(matches, p1, p2):
    a = np.float32([p1[m.queryIdx] for m in matches]).reshape(-1, 2)
    b = np.float32([p2[m.trainIdx] for m in matches]).reshape(-1, 2)
    return a, b

def mutual_filter(pairs12, pairs21):
    """Keep a match i->j only if j's nearest neighbour back in image 1 is i ("both" strategy)."""
    back = {p[0].queryIdx: p[0].trainIdx for p in pairs21}
    return [p for p in pairs12 if back.get(p[0].trainIdx) == p[0].queryIdx]
