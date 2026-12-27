"""Shared pieces for Milestone 2."""
import io, time
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from torchvision import tv_tensors
from .. import data
from .. import config as C

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_CACHE = {}

def cached(item, size, mask=False):
    """Decode and resize once, keep uint8 in RAM."""
    key = (item[1] if mask else item[0], size)
    if key not in _CACHE:
        if mask:
            _CACHE[key] = torch.from_numpy(data.read_mask(item[1], size).astype(np.uint8))[None]
        else:
            _CACHE[key] = torch.from_numpy(data.read_rgb(item[0], size).copy()).permute(2, 0, 1)
    return _CACHE[key]

def augmentation(strength):
    """Classification augmentation, 0 (none) to 3 (strong). Input is a 256 px image."""
    if strength == 0:
        return v2.Resize((224, 224), antialias=True)
    scale = {1: 0.8, 2: 0.6, 3: 0.4}[strength]
    t = [v2.RandomResizedCrop(224, scale=(scale, 1.0), antialias=True), v2.RandomHorizontalFlip()]
    if strength >= 2:
        t.append(v2.ColorJitter(0.2, 0.2, 0.2))
    if strength >= 3:
        t += [v2.RandomRotation(15), v2.RandomGrayscale(0.1)]
    return v2.Compose(t)

def to_model(x):
    return (x.float() / 255 - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]

class Classification(Dataset):
    def __init__(self, items, strength=None):
        self.items = items
        self.size = 224 if strength is None else 256
        self.tf = None if strength is None else augmentation(strength)
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        x = cached(self.items[i], self.size)
        if self.tf is not None:
            x = self.tf(x)
        return to_model(x), self.items[i][2]

class Masks(Dataset):
    """256 px image and trimap; the flip is applied to both together."""
    def __init__(self, items, train=False, normalise=True):
        self.items, self.normalise = items, normalise
        self.tf = v2.Compose([v2.RandomHorizontalFlip(), v2.ColorJitter(0.2, 0.2, 0.2)]) if train else None
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        x = tv_tensors.Image(cached(self.items[i], 256))
        m = tv_tensors.Mask(cached(self.items[i], 256, mask=True))
        if self.tf is not None:
            x, m = self.tf(x, m)
        x = x.as_subclass(torch.Tensor)
        x = to_model(x) if self.normalise else x.float() / 255
        return x, m.as_subclass(torch.Tensor)[0].long()

def loader(ds, batch, shuffle=False, **kw):
    g = torch.Generator().manual_seed(C.SEED)
    return DataLoader(ds, batch, shuffle=shuffle, generator=g, num_workers=C.WORKERS,
                      pin_memory=DEVICE == "cuda", persistent_workers=C.WORKERS > 0, **kw)

def n_params(model):
    return sum(p.numel() for p in model.parameters())

def size_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell() / 1e6

@torch.inference_mode()
def latency(model, size, as_list=False, n=50):
    """Seconds per image at batch size 1, after warm-up."""
    model.eval()
    x = torch.rand(1, 3, size, size, device=DEVICE)
    inp = [x[0]] if as_list else x
    for _ in range(5):
        model(inp)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(3 if C.SMOKE else n):
        model(inp)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / (3 if C.SMOKE else n)
