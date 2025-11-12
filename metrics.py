# metrics.py
from __future__ import annotations
import cv2
import numpy as np
from skimage.filters.rank import entropy
from skimage.morphology import disk

def to_gray_u8(img_bgr_or_gray: np.ndarray) -> np.ndarray:
    """Ensure single-channel uint8 grayscale."""
    if img_bgr_or_gray is None:
        raise ValueError("Empty image")
    if len(img_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray

def laplacian_variance(gray_u8: np.ndarray, ksize: int = 3) -> float:
    """Variance of Laplacian as a blur/sharpness proxy."""
    lap = cv2.Laplacian(gray_u8, cv2.CV_64F, ksize=ksize)
    return float(lap.var())

def tenengrad(gray_u8: np.ndarray, ksize: int = 3, thresh: float | None = None) -> float:
    """Tenengrad focus measure: mean squared gradient magnitude with optional threshold."""
    gx = cv2.Sobel(gray_u8, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray_u8, cv2.CV_64F, 0, 1, ksize=ksize)
    mag2 = gx * gx + gy * gy
    if thresh is not None and thresh > 0:
        mag2 = mag2[mag2 >= thresh]
        if mag2.size == 0:
            return 0.0
    return float(np.mean(mag2))

def local_entropy_map(gray_u8: np.ndarray, radius: int = 5) -> np.ndarray:
    """Local entropy (base-2) to visualize local complexity/contrast."""
    r = max(1, int(radius))
    ent = entropy(gray_u8, disk(r))
    ent_u8 = cv2.normalize(ent, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return ent_u8

def canny_edges(gray_u8: np.ndarray, t1: int = 50, t2: int = 150) -> np.ndarray:
    """Canny edge map for visual ridge clarity."""
    return cv2.Canny(gray_u8, t1, t2)

def minmax_0_100(val: float, vmin: float, vmax: float) -> float:
    """Map a scalar to [0,100] using min–max scaling."""
    if vmax <= vmin:
        return 0.0
    return float(100.0 * (val - vmin) / (vmax - vmin))

def combine_score(lap_0_100: float, ten_0_100: float, w_lap: float = 0.5, w_ten: float = 0.5) -> float:
    wsum = max(1e-9, w_lap + w_ten)
    return float((w_lap * lap_0_100 + w_ten * ten_0_100) / wsum)
