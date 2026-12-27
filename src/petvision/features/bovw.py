"""Method 3: SIFT bag of visual words."""
import time
import numpy as np, cv2
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from .. import data
from .. import config as C

def descriptors(path):
    cv2.setNumThreads(1)
    grey = cv2.cvtColor(data.read_rgb(path, 224), cv2.COLOR_RGB2GRAY)
    _, d = cv2.SIFT_create().detectAndCompute(grey, None)
    return np.zeros((0, 128), np.float32) if d is None else d.astype(np.float32)

def extract_descriptors(items):
    t = time.perf_counter()
    out = Parallel(n_jobs=max(1, C.WORKERS))(delayed(descriptors)(it[0]) for it in items)
    return out, (time.perf_counter() - t) / len(items)

def build_vocabulary(train_desc, k, per_image=200, seed=C.SEED):
    """TRAIN descriptors only, at most `per_image` from each image."""
    rng = np.random.default_rng(seed)
    pool = np.concatenate([d if len(d) <= per_image else d[rng.choice(len(d), per_image, replace=False)]
                           for d in train_desc])
    k = min(k, len(pool))
    return MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=100, random_state=seed).fit(pool)

def encode(desc_list, vocab, k):
    """L1-normalised word histogram per image (all zeros if no keypoints)."""
    out = np.zeros((len(desc_list), k), np.float32)
    for i, d in enumerate(desc_list):
        if len(d):
            h = np.bincount(vocab.predict(d), minlength=k)[:k]
            out[i] = h / h.sum()
    return out
