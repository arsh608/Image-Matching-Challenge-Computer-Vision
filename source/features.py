"""Local feature extraction (SIFT / ORB) and the controlled blur transformation."""
import cv2, numpy as np

def load_gray(path, max_side=1024, blur_sigma=0.0, motion_blur=0):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: raise FileNotFoundError(path)
    s = max_side / max(img.shape)
    if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return apply_blur(img, blur_sigma, motion_blur)

def apply_blur(img, sigma=0.0, motion=0):
    """Controlled degradation for the blur research track."""
    if sigma > 0: img = cv2.GaussianBlur(img, (0, 0), sigma)
    if motion > 1:
        k = np.zeros((motion, motion), np.float32); k[motion // 2, :] = 1.0 / motion
        img = cv2.filter2D(img, -1, k)
    return img

def make_detector(method="sift", n_features=4000):
    if method == "sift": return cv2.SIFT_create(nfeatures=n_features)
    if method == "orb":  return cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
    raise ValueError(method)

def extract(img, method="sift", n_features=4000, rootsift=False):
    kps, desc = make_detector(method, n_features).detectAndCompute(img, None)
    if rootsift and method == "sift" and desc is not None:   # RootSIFT (Arandjelovic & Zisserman 2012):
        desc = desc / (desc.sum(1, keepdims=True) + 1e-7)     # L1-normalise then sqrt -> Hellinger kernel,
        desc = np.sqrt(desc).astype(np.float32)               # more robust to bursty gradients
    pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
    return kps, pts, desc
