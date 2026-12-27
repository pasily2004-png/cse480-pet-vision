"""Family C: histogram of oriented gradients with block normalisation."""
import numpy as np

def cell_histograms(grey, cell, bins):
    g = grey.astype(np.float64) / 255.0
    gx, gy = np.zeros_like(g), np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0            # unsigned orientation
    pos = ang / (180.0 / bins) - 0.5                        # soft vote between two nearest bins
    lo = np.floor(pos).astype(int); frac = pos - lo
    ny, nx = g.shape[0] // cell, g.shape[1] // cell
    mag, lo, frac = (a[:ny * cell, :nx * cell] for a in (mag, lo, frac))
    cid = (np.arange(ny * cell)[:, None] // cell) * nx + (np.arange(nx * cell)[None, :] // cell)
    size = ny * nx * bins
    h = np.bincount((cid * bins + lo % bins).ravel(), (mag * (1 - frac)).ravel(), size)
    h += np.bincount((cid * bins + (lo + 1) % bins).ravel(), (mag * frac).ravel(), size)
    return h.reshape(ny, nx, bins)

def hog_blocks(grey, cell=16, block=2, bins=9, clip=0.2):
    """L2-Hys normalised blocks with a stride of one cell: (by, bx, block*block*bins)."""
    h = cell_histograms(grey, cell, bins)
    by, bx = h.shape[0] - block + 1, h.shape[1] - block + 1
    out = np.stack([np.stack([h[y:y + block, x:x + block].ravel() for x in range(bx)]) for y in range(by)])
    norm = lambda v: v / np.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-10)
    return norm(np.minimum(norm(out), clip)).astype(np.float32)

def hog_features(grey, cell=16, block=2, bins=9):
    return hog_blocks(grey, cell, block, bins).ravel()

def pooled_hog_features(grey, cell=16, block=2, bins=9, pool=2):
    """Average the normalised blocks over a pool x pool spatial grid."""
    b = hog_blocks(grey, cell, block, bins)
    return np.concatenate([c.mean((0, 1)) for r in np.array_split(b, pool, 0) for c in np.array_split(r, pool, 1)])

def hog_names(size=128, cell=16, block=2, bins=9):
    n = size // cell - block + 1
    return [f"hog_block{y}_{x}_v{i}" for y in range(n) for x in range(n) for i in range(block * block * bins)]

def pooled_hog_names(block=2, bins=9, pool=2):
    return [f"hogpool_region{r}_v{i}" for r in range(pool * pool) for i in range(block * block * bins)]
