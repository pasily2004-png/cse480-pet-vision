"""All required figures."""
import numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from . import data, preprocess
from . import config as C
from .features import lbp, glcm, hog

def save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(C.FIGURES / f"{name}.png", dpi=150); plt.close(fig)

def _preprocessing_page(item, steps, page):
    raw = data.read_rgb(item[0], 128)
    fig, ax = plt.subplots(len(steps) + 1, 4, figsize=(10, 2.2 * (len(steps) + 1)))
    ax = np.atleast_2d(ax)
    rows = [("original", raw)] + [(n, preprocess.apply(data.read_rgb(item[0], c.size), c)) for n, c in steps]
    for r, (name, img) in enumerate(rows):
        for c, (title, im) in enumerate((("before", raw), (name, img))):
            ax[r, 2 * c].imshow(im); ax[r, 2 * c].set_title(title, fontsize=9); ax[r, 2 * c].axis("off")
            g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            ax[r, 2 * c + 1].bar(range(256), preprocess.histogram256(g), width=1)
            ax[r, 2 * c + 1].set_title(f"histogram ({title})", fontsize=9); ax[r, 2 * c + 1].set_yticks([])
    save(fig, f"preprocessing_examples_{page}")

def preprocessing_examples(item, steps):
    for page, i in enumerate(range(0, len(steps), 3), 1):
        _preprocessing_page(item, steps[i:i + 3], page)

def bars(names, values, name, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values); ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    save(fig, name)

def lines(series, name, xlabel, ylabel, logx=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, (x, y) in series.items():
        ax.plot(x, y, marker="o", label=label)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=.3); ax.legend(fontsize=8)
    if logx:
        ax.set_xscale("log")
    save(fig, name)

def confusion(m, classes, name, title):
    fig, ax = plt.subplots(figsize=(10, 9))
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.colorbar(im, shrink=.7)
    save(fig, name)

def descriptor_examples(items, classes, cfg):
    """Colour and LBP histograms plus GLCM statistics for images of different breeds."""
    picks, seen = [], set()
    for it in items:
        if it[2] not in seen:
            picks.append(it); seen.add(it[2])
        if len(picks) == 4:
            break
    fig, ax = plt.subplots(len(picks), 4, figsize=(13, 2.6 * len(picks)))
    for r, it in enumerate(picks):
        img = preprocess.apply(data.read_rgb(it[0], cfg.size), cfg)
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ax[r, 0].imshow(img); ax[r, 0].set_title(classes[it[2]], fontsize=9); ax[r, 0].axis("off")
        for c, col in enumerate(("red", "green", "blue")):
            ax[r, 1].plot(np.histogram(img[..., c], 32, (0, 256))[0], color=col)
        ax[r, 1].set_title("RGB histogram", fontsize=9)
        m, n = lbp.lbp_map(g)
        ax[r, 2].bar(range(n), np.bincount(m.ravel(), minlength=n) / m.size); ax[r, 2].set_title("uniform LBP", fontsize=9)
        s = glcm.glcm_features(g).reshape(-1, 5).mean(0)
        ax[r, 3].axis("off"); ax[r, 3].set_title("GLCM (mean over offsets)", fontsize=9)
        ax[r, 3].text(0, .9, "\n".join(f"{k}: {v:.3f}" for k, v in zip(glcm.STATS, s)), va="top", family="monospace")
    save(fig, "descriptor_examples")

def visualisations(items, cfg):
    """HOG, LBP and SIFT keypoint pictures."""
    items = items[:: max(1, len(items) // 4)][:4]
    fig, ax = plt.subplots(len(items), 4, figsize=(11, 2.8 * len(items)))
    for r, it in enumerate(items):
        img = data.read_rgb(it[0], 224)
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        cells = hog.cell_histograms(g, 16, 9)
        cells = cells / (cells.max() + 1e-9)
        canvas = np.zeros(g.shape, np.float32)
        for y in range(cells.shape[0]):
            for x in range(cells.shape[1]):
                for b, v in enumerate(cells[y, x]):
                    a = np.deg2rad((b + .5) * 20 + 90)          # edge direction is normal to the gradient
                    cx, cy, dx, dy = x * 16 + 8, y * 16 + 8, 7 * np.cos(a), 7 * np.sin(a)
                    p0, p1 = (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy))
                    tmp = np.zeros_like(canvas); cv2.line(tmp, p0, p1, float(v), 1, cv2.LINE_AA)
                    np.maximum(canvas, tmp, out=canvas)
        kp = cv2.SIFT_create().detect(g, None)
        shown = cv2.drawKeypoints(img.copy(), kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        for c, (t, im, cm) in enumerate((("image", img, None), ("HOG", canvas, "gray"),
                                         ("LBP map", lbp.lbp_map(g)[0], "gray"), ("SIFT keypoints", shown, None))):
            ax[r, c].imshow(im, cmap=cm); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis("off")
    save(fig, "visualisations")

def block_diagram(blocks, name, title):
    """blocks: list of (text, status) with status in pretrained | frozen | finetuned | new | io."""
    colours = {"pretrained": "#cfe2ff", "frozen": "#d9d9d9", "finetuned": "#ffe2b3", "new": "#c9f0c9", "io": "#ffffff"}
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(6, .8 * n + 1))
    ax.set_xlim(0, 1); ax.set_ylim(0, n); ax.axis("off"); ax.set_title(title, fontsize=10)
    for i, (text, status) in enumerate(blocks):
        y = n - 1 - i
        ax.add_patch(FancyBboxPatch((.08, y + .2), .84, .6, boxstyle="round,pad=0.01", fc=colours[status], ec="#333"))
        ax.text(.5, y + .5, text + ("" if status == "io" else f"  [{status}]"), ha="center", va="center", fontsize=8)
        if i < n - 1:
            ax.annotate("", xy=(.5, y - .2), xytext=(.5, y + .2), arrowprops={"arrowstyle": "->"})
    save(fig, name)
