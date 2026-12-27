"""Extract all handcrafted families for a list of images, with per-family timing."""
from dataclasses import dataclass, asdict
import time
import numpy as np, cv2
from joblib import Parallel, delayed
from .. import data, preprocess
from .. import config as C
from .colour import colour_features, colour_names
from .lbp import lbp_features, lbp_names
from .glcm import glcm_features, glcm_names
from .hog import hog_features, hog_names, pooled_hog_features, pooled_hog_names

FAMILIES = ("colour", "lbp", "glcm", "hog", "hogpool")

@dataclass(frozen=True)
class Params:
    rgb_bins: int = 16
    hue_bins: int = 18
    lbp_radius: int = 1
    lbp_points: int = 8
    lbp_grid: int = 4
    glcm_distances: tuple = (1, 3)
    glcm_levels: int = 32
    hog_cells: int = 8          # cells per side, so the length is the same at every resolution
    hog_block: int = 2
    hog_bins: int = 9
    def as_dict(self):
        return asdict(self)

def extract_one(path, cfg, p):
    cv2.setNumThreads(1)
    img = preprocess.apply(data.read_rgb(path, cfg.size), cfg)
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    cell = cfg.size // p.hog_cells
    fns = {
        "colour": lambda: colour_features(img, p.rgb_bins, p.hue_bins),
        "lbp": lambda: lbp_features(grey, p.lbp_radius, p.lbp_points, p.lbp_grid),
        "glcm": lambda: glcm_features(grey, p.glcm_distances, levels=p.glcm_levels),
        "hog": lambda: hog_features(grey, cell, p.hog_block, p.hog_bins),
        "hogpool": lambda: pooled_hog_features(grey, cell, p.hog_block, p.hog_bins),
    }
    feats, times = {}, {}
    for name in FAMILIES:
        t = time.perf_counter(); feats[name] = fns[name](); times[name] = time.perf_counter() - t
    return feats, times

def extract(items, cfg, p=Params()):
    """Return ({family: matrix}, {family: seconds per image})."""
    res = Parallel(n_jobs=max(1, C.WORKERS))(delayed(extract_one)(it[0], cfg, p) for it in items)
    feats = {f: np.stack([r[0][f] for r in res]) for f in FAMILIES}
    times = {f: float(np.mean([r[1][f] for r in res])) for f in FAMILIES}
    return feats, times

def names(cfg, p=Params()):
    return {"colour": colour_names(p.rgb_bins, p.hue_bins),
            "lbp": lbp_names(p.lbp_points, p.lbp_grid),
            "glcm": glcm_names(p.glcm_distances),
            "hog": hog_names(cfg.size, cfg.size // p.hog_cells, p.hog_block, p.hog_bins),
            "hogpool": pooled_hog_names(p.hog_block, p.hog_bins)}

def how(p=Params()):
    return {"colour": "mean/std/skew/excess kurtosis per RGB and HSV channel; normalised histograms",
            "lbp": f"uniform LBP (R={p.lbp_radius}, P={p.lbp_points}), full image and {p.lbp_grid}x{p.lbp_grid} cells, L1 normalised",
            "glcm": f"symmetric GLCM, {p.glcm_levels} grey levels, distances {list(p.glcm_distances)}, angles 0/45/90/135",
            "hog": f"unsigned HOG, {p.hog_cells}x{p.hog_cells} cells, {p.hog_block}x{p.hog_block} blocks, {p.hog_bins} bins, L2-Hys",
            "hogpool": "HOG blocks averaged over a 2x2 spatial grid"}
