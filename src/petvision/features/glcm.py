"""Family B: grey-level co-occurrence statistics."""
import numpy as np

STATS = ("contrast", "homogeneity", "energy", "correlation", "entropy")

def glcm(q, dy, dx, levels):
    """Symmetric, normalised co-occurrence matrix of a quantised image for one offset."""
    h, w = q.shape
    a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = q[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    m = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    m += m.T
    return m / m.sum()

def glcm_stats(p):
    i, j = np.indices(p.shape)
    mi, mj = (i * p).sum(), (j * p).sum()
    si, sj = np.sqrt(((i - mi) ** 2 * p).sum()), np.sqrt(((j - mj) ** 2 * p).sum())
    corr = ((i - mi) * (j - mj) * p).sum() / (si * sj) if si * sj > 1e-12 else 1.0
    nz = p[p > 0]
    return [((i - j) ** 2 * p).sum(), (p / (1 + (i - j) ** 2)).sum(), np.sqrt((p ** 2).sum()),
            corr, -(nz * np.log2(nz)).sum()]

def _offset(d, angle):
    a = np.deg2rad(angle)
    return int(round(-d * np.sin(a))), int(round(d * np.cos(a)))

def glcm_features(grey, distances=(1, 3), angles=(0, 45, 90, 135), levels=32):
    q = (grey.astype(np.int64) * levels) // 256
    out = []
    for d in distances:
        for a in angles:
            out += glcm_stats(glcm(q, *_offset(d, a), levels))
    return np.asarray(out, np.float32)

def glcm_names(distances=(1, 3), angles=(0, 45, 90, 135)):
    return [f"glcm_d{d}_a{a}_{s}" for d in distances for a in angles for s in STATS]
