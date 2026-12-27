"""1-NN and K-NN from scratch, NumPy only."""
import numpy as np

class Standardiser:
    def fit(self, x):
        self.mean = x.mean(0, dtype=np.float64)
        std = x.std(0, dtype=np.float64)
        self.std = np.where(std < 1e-8, 1.0, std)          # constant columns become zero
        return self
    def __call__(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

def distances(a, b, metric):
    """All pairwise distances (len(a) x len(b)) with matrix products, no loop over pairs."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    if metric == "cosine":
        na = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        nb = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        return 1.0 - na @ nb.T
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))

def neighbours(train_x, query_x, k, metric="euclidean", chunk=512):
    """Indices of the k nearest training rows for every query, nearest first."""
    k = min(k, len(train_x))
    out = np.empty((len(query_x), k), np.int64)
    for s in range(0, len(query_x), chunk):
        d = distances(query_x[s:s + chunk], train_x, metric)
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(d, part, 1), axis=1, kind="stable")
        out[s:s + chunk] = np.take_along_axis(part, order, 1)
    return out

def vote(neighbour_labels):
    """Majority vote; a tie goes to the tied class that has the nearest neighbour."""
    n, k = neighbour_labels.shape
    n_classes = neighbour_labels.max() + 1
    counts = np.zeros((n, n_classes), np.int64)
    np.add.at(counts, (np.arange(n)[:, None], neighbour_labels), 1)
    tied = np.take_along_axis(counts, neighbour_labels, 1) == counts.max(1)[:, None]
    return neighbour_labels[np.arange(n), tied.argmax(1)]

def predict(train_x, train_y, query_x, k=1, metric="euclidean"):
    return vote(train_y[neighbours(train_x, query_x, k, metric)])
