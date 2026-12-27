"""Family A: colour statistics."""
import numpy as np, cv2

def moments(x):
    x = x.astype(np.float64)
    m, s = x.mean(), x.std()
    if s < 1e-8:
        return [m, 0.0, 0.0, 0.0]
    z = (x - m) / s
    return [m, s, (z ** 3).mean(), (z ** 4).mean() - 3.0]     # excess kurtosis

def colour_features(img, rgb_bins=16, hue_bins=18):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out = []
    for space in (img, hsv):
        for c in range(3):
            out += moments(space[..., c])
    n = img.shape[0] * img.shape[1]
    for c in range(3):
        out += (np.histogram(img[..., c], bins=rgb_bins, range=(0, 256))[0] / n).tolist()
    out += (np.histogram(hsv[..., 0], bins=hue_bins, range=(0, 180))[0] / n).tolist()   # OpenCV hue is 0..179
    return np.asarray(out, np.float32)

def colour_names(rgb_bins=16, hue_bins=18):
    names = [f"{sp}_{ch}_{st}" for sp, chs in (("rgb", "RGB"), ("hsv", "HSV")) for ch in chs
             for st in ("mean", "std", "skew", "kurtosis")]
    names += [f"hist_{c}_bin{i}" for c in "RGB" for i in range(rgb_bins)]
    return names + [f"hist_hue_bin{i}" for i in range(hue_bins)]
