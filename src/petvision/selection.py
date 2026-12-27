"""mRMR feature selection (library: mrmr_selection)."""
from importlib.metadata import version
import numpy as np, pandas as pd
from mrmr import mrmr_classif

def select(train_x, train_y, k):
    """Fit on TRAIN only. Returns selected column indices in selection order."""
    live = np.flatnonzero(train_x.std(0) > 1e-8)           # constant columns carry no information
    df = pd.DataFrame(train_x[:, live], columns=live)
    chosen = mrmr_classif(X=df, y=pd.Series(train_y), K=min(k, len(live)),
                          relevance="f", redundancy="c", denominator="mean", show_progress=False)
    return np.asarray(chosen, dtype=int)

def description():
    return {"package": "mrmr_selection", "version": version("mrmr_selection"),
            "relevance": "ANOVA F statistic between feature and breed label",
            "redundancy": "mean absolute Pearson correlation with already selected features",
            "combination": "ratio (quotient): relevance / redundancy"}
