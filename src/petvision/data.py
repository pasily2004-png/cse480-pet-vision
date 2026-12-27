"""Dataset access and the fixed TRAIN / VAL / TEST index files."""
import numpy as np, cv2
from . import config as C

def _synthetic(root, n_classes=4, per_trainval=10, per_test=5):
    """Coloured, textured ellipses with trimaps. Only for checking that the code runs."""
    rng = np.random.default_rng(C.SEED)
    out = {}
    for part, per in (("trainval", per_trainval), ("test", per_test)):
        items = []
        for c in range(n_classes):
            for i in range(per):
                h, w = rng.integers(150, 230, 2)
                img = rng.integers(60, 120, (h, w, 3), dtype=np.uint8)
                yy, xx = np.mgrid[:h, :w]
                r = ((yy - h / 2) / (h * .32)) ** 2 + ((xx - w / 2) / (w * .3)) ** 2
                col = np.array([(220, 60, 40), (40, 200, 60), (50, 70, 220), (210, 200, 40)][c % 4])
                stripes = (np.sin((xx * (c % 2) + yy * (1 - c % 2)) / (2 + c)) * 35)[..., None]
                img[r < 1] = np.clip(col + stripes + rng.normal(0, 8, (h, w, 3)), 0, 255)[r < 1]
                tri = np.full((h, w), 2, np.uint8); tri[r < 1.15] = 3; tri[r < 1] = 1
                ip, mp = root / f"{part}_{c}_{i}.png", root / f"{part}_{c}_{i}_mask.png"
                cv2.imwrite(str(ip), img[..., ::-1]); cv2.imwrite(str(mp), tri)
                items.append((str(ip), str(mp), c))
        out[part] = items
    return out, [f"class_{c}" for c in range(n_classes)]

def _official():
    from torchvision.datasets import OxfordIIITPet
    out, classes = {}, None
    for part in ("trainval", "test"):
        ds = OxfordIIITPet(str(C.DATA), split=part, target_types=["category", "segmentation"], download=True)
        out[part] = [(str(i), str(s), int(y)) for i, s, y in zip(ds._images, ds._segs, ds._labels)]
        classes = ds.classes
    return out, classes

def stratified_split(labels, val_fraction, seed):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    train, val = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n = max(1, int(round(len(idx) * val_fraction)))
        val += idx[:n].tolist(); train += idx[n:].tolist()
    return sorted(train), sorted(val)

def load():
    """Return ({'train': items, 'val': items, 'test': items}, class_names)."""
    C.ensure_dirs()
    if C.SMOKE:
        d = C.DATA / "synthetic"; d.mkdir(exist_ok=True)
        parts, classes = _synthetic(d)
    else:
        parts, classes = _official()
    files = {s: C.SPLITS / f"{s}.txt" for s in ("train", "val", "test")}
    if not all(f.exists() for f in files.values()):
        tr, va = stratified_split([x[2] for x in parts["trainval"]], C.VAL_FRACTION, C.SEED)
        for s, idx in (("train", tr), ("val", va), ("test", range(len(parts["test"])))):
            np.savetxt(files[s], np.asarray(list(idx)), fmt="%d")
    idx = {s: np.loadtxt(f, dtype=int, ndmin=1) for s, f in files.items()}
    split = {s: [parts["test" if s == "test" else "trainval"][i] for i in idx[s]] for s in idx}
    return split, classes

def labels(items):
    return np.array([x[2] for x in items])

def read_rgb(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:          # a few dataset files are not really JPEG; Pillow can still open them
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))
    else:
        img = img[..., ::-1]
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)

def read_mask(path, size=None):
    """Trimap as 0 = pet, 1 = background, 2 = border."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if size:
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return m.astype(np.int64) - 1
