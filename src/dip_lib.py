
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

def correlate2d(img, k):
    # slide the kernel over the image without flipping; border = reflect
    img = img.astype(np.float64); k = np.asarray(k, dtype=np.float64)
    kh, kw = k.shape
    p = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode='reflect')
    return np.einsum('ijkl,kl->ij', sliding_window_view(p, (kh, kw)), k)

def convolve2d(img, k):
    # true convolution = correlation with the kernel flipped
    return correlate2d(img, np.flip(np.asarray(k), (0, 1)))

def gaussian_kernel(size, sigma):
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2)); g /= g.sum()
    return np.outer(g, g)

def sharpness(gray):
    # variance of the Laplacian: high for sharp images
    return correlate2d(gray, LAP).var()

def hist_equalize(gray):
    hist = np.bincount(gray.ravel(), minlength=256); cdf = hist.cumsum()
    first = hist[hist > 0][0]
    lut = np.round((cdf - first) / (gray.size - first) * 255).clip(0, 255).astype(np.uint8)
    return lut[gray]

def entropy(g):
    p = np.bincount(g.ravel(), minlength=256) / g.size; p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def cv_sigma(k):
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8

# OpenCV GaussianBlur with sigma=0 uses fixed kernels for k = 3, 5, 7
CV_FIXED = {3: [0.25, 0.5, 0.25],
            5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
            7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}

def cv_gaussian_kernel(k):
    if k in CV_FIXED:
        g = np.array(CV_FIXED[k]); return np.outer(g, g)
    return gaussian_kernel(k, cv_sigma(k))

def my_gaussian(img, k):
    out = correlate2d(img.astype(np.float64), cv_gaussian_kernel(k))
    return np.round(out).clip(0, 255).astype(np.uint8)

def my_median(img, k):
    p = np.pad(img, k // 2, mode='edge')
    return np.median(sliding_window_view(p, (k, k)), axis=(2, 3)).astype(np.uint8)

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def to_ycrcb(bgr):
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128; cb = (b - y) * 0.564 + 128
    return np.stack([y, cr, cb], -1).round().clip(0, 255).astype(np.uint8)

def erode(m, k):
    p = np.pad(m, k // 2, mode='constant', constant_values=1)
    return sliding_window_view(p, (k, k)).min(axis=(2, 3))

def dilate(m, k):
    p = np.pad(m, k // 2, mode='constant', constant_values=0)
    return sliding_window_view(p, (k, k)).max(axis=(2, 3))

def opening(m, k): return dilate(erode(m, k), k)
def closing(m, k): return erode(dilate(m, k), k)

def box_metrics(p, r):
    # p, r = (x, y, w, h); precision, recall, IoU of box p against reference r
    px, py, pw, ph = p; rx, ry, rw, rh = r
    ix = max(0, min(px + pw, rx + rw) - max(px, rx)); iy = max(0, min(py + ph, ry + rh) - max(py, ry))
    inter = ix * iy
    return inter / (pw * ph), inter / (rw * rh), inter / (pw * ph + rw * rh - inter)
