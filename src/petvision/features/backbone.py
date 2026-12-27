"""Method 2: frozen ImageNet Vision Transformer as a feature extractor."""
import time
import numpy as np, torch, timm
from torch.utils.data import DataLoader, Dataset
from .. import data
from .. import config as C

NAME = "deit_small_patch16_224.fb_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

class _Images(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        x = torch.from_numpy(data.read_rgb(self.items[i][0], 224).copy()).permute(2, 0, 1).float() / 255
        return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]

def build():
    m = timm.create_model(NAME, pretrained=not C.SMOKE, num_classes=0)
    return m.eval().requires_grad_(False)

@torch.inference_mode()
def extract(items, model=None, batch=64):
    """One class-token vector per image. Returns (matrix, seconds per image incl. loading)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (model or build()).to(dev)
    t = time.perf_counter()
    out = [model(x.to(dev)).cpu().numpy() for x in DataLoader(_Images(items), batch, num_workers=C.WORKERS)]
    return np.concatenate(out).astype(np.float32), (time.perf_counter() - t) / len(items)
