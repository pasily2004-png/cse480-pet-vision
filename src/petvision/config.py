"""All paths, seeds and fixed settings live here."""
import json, os, platform, random, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
SMOKE = os.environ.get("PET_SMOKE") == "1"      # tiny synthetic run that checks the code
OUT = Path(os.environ.get("PET_OUT", ROOT / "smoke_out" if SMOKE else ROOT))
DATA = Path(os.environ.get("PET_DATA", OUT / "data"))
SPLITS, FEATURES, RESULTS, FIGURES = OUT / "splits", OUT / "features", OUT / "results", OUT / "results" / "figures"
CACHE = OUT / "cache"
VAL_FRACTION = 0.2
WORKERS = 0 if SMOKE else min(8, os.cpu_count() or 2)

def ensure_dirs():
    for p in (DATA, SPLITS, FEATURES, RESULTS, FIGURES, CACHE):
        p.mkdir(parents=True, exist_ok=True)

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass

def hardware():
    info = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "gpu": "none"}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        info["torch"] = torch.__version__
    except ImportError:
        pass
    return info

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float)); tmp.replace(path)

def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default

class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
