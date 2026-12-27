"""Preprocessing written from scratch (library convolution and colour conversion only)."""
from dataclasses import dataclass, asdict
import numpy as np, cv2
from numpy.lib.stride_tricks import sliding_window_view

def mean_filter(img, k=3):
    return cv2.filter2D(img, -1, np.ones((k, k), np.float32) / (k * k), borderType=cv2.BORDER_REFLECT_101)

def gaussian_kernel(k=3, sigma=1.0):
    x = np.arange(k) - k // 2
    g = np.exp(-x ** 2 / (2 * sigma ** 2)); g /= g.sum()
    return np.outer(g, g).astype(np.float32)

def gaussian_filter(img, k=5, sigma=1.0):
    return cv2.filter2D(img, -1, gaussian_kernel(k, sigma), borderType=cv2.BORDER_REFLECT_101)

def median_filter(img, k=3):
    p = k // 2
    pad = [(p, p), (p, p)] + [(0, 0)] * (img.ndim - 2)
    win = sliding_window_view(np.pad(img, pad, mode="reflect"), (k, k), axis=(0, 1))
    return np.median(win, axis=(-2, -1)).astype(img.dtype)

def histogram256(channel):
    return np.bincount(channel.ravel(), minlength=256)

def equalise_channel(ch):
    cdf = histogram256(ch).cumsum()
    first = cdf[cdf > 0][0]
    if cdf[-1] == first:            # flat image
        return ch.copy()
    lut = np.clip(np.round((cdf - first) / (cdf[-1] - first) * 255), 0, 255).astype(np.uint8)
    return lut[ch]

def stretch_channel(ch, low=2, high=98):
    cdf = histogram256(ch).cumsum() / ch.size
    a, b = np.searchsorted(cdf, low / 100), np.searchsorted(cdf, high / 100)
    if b <= a:
        return ch.copy()
    return np.clip((ch.astype(np.float32) - a) * 255 / (b - a), 0, 255).round().astype(np.uint8)

def normalise_channel(ch, mean=128.0, std=64.0):
    x = ch.astype(np.float32)
    return np.clip((x - x.mean()) / (x.std() + 1e-6) * std + mean, 0, 255).round().astype(np.uint8)

def _on_value(img, fn):
    """Apply an intensity operation to V of HSV so that hue is preserved."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

@dataclass(frozen=True)
class Config:
    size: int = 128
    filter: str = "none"       # none | mean | gaussian | median
    contrast: str = "none"     # none | equalise | stretch
    normalise: bool = False

    def tag(self):
        return f"s{self.size}_{self.filter}_{self.contrast}_{'norm' if self.normalise else 'raw'}"

    def as_dict(self):
        return asdict(self)

def apply(img, cfg):
    """img: RGB uint8 already resized to cfg.size. Order: filter, contrast, normalise."""
    if cfg.filter != "none":
        img = {"mean": mean_filter, "gaussian": gaussian_filter, "median": median_filter}[cfg.filter](img)
    if cfg.contrast != "none":
        img = _on_value(img, {"equalise": equalise_channel, "stretch": stretch_channel}[cfg.contrast])
    if cfg.normalise:
        img = _on_value(img, normalise_channel)
    return img
