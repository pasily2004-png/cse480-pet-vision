"""Family B: uniform local binary patterns."""
import numpy as np

def _uniform_table(p):
    """Map each p-bit code to its own bin if it has <= 2 circular 0/1 transitions, else one shared bin."""
    table, nxt = np.zeros(2 ** p, np.int64), 0
    uniform = []
    for code in range(2 ** p):
        rot = ((code >> 1) | ((code & 1) << (p - 1)))
        uniform.append(bin(code ^ rot).count("1") <= 2)
    for code in range(2 ** p):
        if uniform[code]:
            table[code] = nxt; nxt += 1
    table[~np.array(uniform)] = nxt
    return table, nxt + 1

_TABLES = {}

def lbp_map(grey, radius=1, points=8):
    """Per-pixel uniform LBP label, using bilinear sampling on the circle."""
    if points not in _TABLES:
        _TABLES[points] = _uniform_table(points)
    table, n_bins = _TABLES[points]
    g = grey.astype(np.float64)
    pad = int(np.ceil(radius)) + 1
    gp = np.pad(g, pad, mode="reflect")
    h, w = g.shape
    yy, xx = np.mgrid[pad:pad + h, pad:pad + w]
    code = np.zeros(g.shape, np.int64)
    for i in range(points):
        a = 2 * np.pi * i / points
        dy, dx = np.round(-radius * np.sin(a), 6), np.round(radius * np.cos(a), 6)
        y0, x0 = int(np.floor(dy)), int(np.floor(dx))
        fy, fx = dy - y0, dx - x0
        v = ((1 - fy) * (1 - fx) * gp[yy + y0, xx + x0] + (1 - fy) * fx * gp[yy + y0, xx + x0 + 1]
             + fy * (1 - fx) * gp[yy + y0 + 1, xx + x0] + fy * fx * gp[yy + y0 + 1, xx + x0 + 1])
        code |= (v >= g - 1e-7).astype(np.int64) << i
    return table[code], n_bins

def lbp_features(grey, radius=1, points=8, grid=4):
    """Histogram of the full image followed by one histogram per grid cell."""
    m, n = lbp_map(grey, radius, points)
    def hist(block):
        h = np.bincount(block.ravel(), minlength=n).astype(np.float32)
        return h / h.sum()
    out = [hist(m)]
    for row in np.array_split(m, grid, axis=0):
        out += [hist(cell) for cell in np.array_split(row, grid, axis=1)]
    return np.concatenate(out)

def lbp_names(points=8, grid=4):
    n = points * (points - 1) + 3
    cells = ["full"] + [f"cell{r}{c}" for r in range(grid) for c in range(grid)]
    return [f"lbp_{cell}_bin{i}" for cell in cells for i in range(n)]
