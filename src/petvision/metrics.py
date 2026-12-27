import numpy as np

def confusion(y, p, n):
    m = np.zeros((n, n), np.int64); np.add.at(m, (y, p), 1); return m

def accuracy(y, p):
    return float((np.asarray(y) == np.asarray(p)).mean())

def macro_f1(y, p, n):
    m = confusion(y, p, n)
    tp = np.diag(m).astype(float)
    den = m.sum(0) + m.sum(1)
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros(n), where=den > 0)))

def seg_scores(m):
    """From a pixel confusion matrix (rows = truth)."""
    tp = np.diag(m).astype(float)
    union = m.sum(0) + m.sum(1) - tp
    iou = np.divide(tp, union, out=np.zeros(len(m)), where=union > 0)
    return {"mIoU": float(iou.mean()), "IoU_pet": float(iou[0]), "IoU_background": float(iou[1]),
            "IoU_border": float(iou[2]), "pixel_acc": float(tp.sum() / m.sum())}
