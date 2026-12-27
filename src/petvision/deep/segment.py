"""Semantic segmentation of the trimap: U-Net with an ImageNet-pretrained ResNet-34 encoder."""
import time
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from . import common as K
from .. import data, metrics, plots
from .. import config as C

LRS, EPOCHS = (1e-4, 3e-4, 1e-3), 20
if C.SMOKE:
    LRS, EPOCHS = (3e-4,), 1

def build(pretrained=True):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained and not C.SMOKE else None, classes=3)

@torch.inference_mode()
def evaluate(model, loader):
    model.eval(); m = np.zeros((3, 3), np.int64); loss = 0.0; n = 0
    for x, y in loader:
        out = model(x.to(K.DEVICE)); y = y.to(K.DEVICE)
        loss += torch.nn.functional.cross_entropy(out, y).item() * len(x); n += len(x)
        idx = (y * 3 + out.argmax(1)).flatten()
        m += torch.bincount(idx, minlength=9).reshape(3, 3).cpu().numpy()
    return {**metrics.seg_scores(m), "loss": loss / n}

def train(lr, split):
    C.seed_all()
    model = build().to(K.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    scaler = torch.amp.GradScaler(enabled=K.DEVICE == "cuda")
    tl = K.loader(K.Masks(split["train"], train=True), 16, True, drop_last=True)
    vl = K.loader(K.Masks(split["val"]), 16)
    hist, best, state, start = [], -1.0, None, time.perf_counter()
    for ep in range(EPOCHS):
        model.train(); tot = n = 0
        for x, y in tl:
            x, y = x.to(K.DEVICE), y.to(K.DEVICE); opt.zero_grad(set_to_none=True)
            with torch.autocast(K.DEVICE, enabled=K.DEVICE == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(x); n += len(x)
        sched.step(); v = evaluate(model, vl)
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": v["loss"], "val_mIoU": v["mIoU"]})
        print(f"unet lr={lr} epoch {ep + 1} mIoU {v['mIoU']:.4f}", flush=True)
        if v["mIoU"] > best:
            best, state = v["mIoU"], {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    return {"lr": lr, "val_mIoU": best, "history": hist, "train_s": time.perf_counter() - start}, state

def run():
    C.ensure_dirs()
    split, _ = data.load()
    ck, results = C.CACHE / "unet.pt", []
    for lr in LRS:
        f = C.RESULTS / "trials" / f"unet_{lr:.0e}.json"
        res = C.load_json(f)
        if res is None or not (C.CACHE / f"unet_{lr:.0e}.pt").exists():
            res, state = train(lr, split)
            torch.save(state, C.CACHE / f"unet_{lr:.0e}.pt"); C.save_json(f, res)
        results.append(res)
    best = max(results, key=lambda r: r["val_mIoU"])
    model = build(False); model.load_state_dict(torch.load(C.CACHE / f"unet_{best['lr']:.0e}.pt", map_location="cpu"))
    torch.save(model.state_dict(), ck); model.to(K.DEVICE)
    final = C.RESULTS / "final_unet.json"
    fin = C.load_json(final)
    if fin is None:
        fin = {"VAL": evaluate(model, K.loader(K.Masks(split["val"]), 16)),
               "TEST": evaluate(model, K.loader(K.Masks(split["test"]), 16)),
               "infer_s": K.latency(model, 256), "params": K.n_params(model), "size_MB": K.size_mb(model)}
        C.save_json(final, fin)
    rows = [{"model": "U-Net / ResNet-34", "lr": r["lr"], "epochs_max": EPOCHS,
             "best_epoch": int(np.argmax([h["val_mIoU"] for h in r["history"]])) + 1,
             "VAL_mIoU": r["val_mIoU"], "train_s": r["train_s"], "chosen": r is best} for r in results]
    for row in rows:
        if row["chosen"]:
            for s in ("VAL", "TEST"):
                for k in ("mIoU", "IoU_pet", "IoU_background", "IoU_border", "pixel_acc"):
                    row[f"final_{s}_{k}"] = fin[s][k]
            row["infer_s"] = fin["infer_s"]
    pd.DataFrame(rows).to_csv(C.RESULTS / "table_2_2_semantic.csv", index=False)
    h = best["history"]; e = [x["epoch"] for x in h]
    plots.lines({"train": (e, [x["train_loss"] for x in h]), "val": (e, [x["val_loss"] for x in h])},
                "curve_loss_unet", "epoch", "cross-entropy")
    plots.lines({"val mIoU": (e, [x["val_mIoU"] for x in h])}, "curve_miou_unet", "epoch", "mIoU")
    ds = K.Masks(split["test"]); model.eval()
    fig, ax = plt.subplots(4, 3, figsize=(8, 10))
    for r, i in enumerate(np.linspace(0, len(ds) - 1, 4).astype(int)):
        x, y = ds[int(i)]
        with torch.inference_mode():
            p = model(x[None].to(K.DEVICE)).argmax(1)[0].cpu()
        for c, (t, im) in enumerate((("image", data.read_rgb(split["test"][i][0], 256)),
                                     ("ground truth", y), ("prediction", p))):
            ax[r, c].imshow(im, **({} if c == 0 else {"vmin": 0, "vmax": 2})); ax[r, c].set_title(t); ax[r, c].axis("off")
    plots.save(fig, "predictions_semantic")
    enc = sum(p.numel() for p in model.encoder.parameters())
    plots.block_diagram([("input 3x256x256", "io"), (f"ResNet-34 encoder, {enc:,} params (ImageNet)", "finetuned"),
                         ("features down to 512x8x8, skip connections at 4 scales", "finetuned"),
                         (f"U-Net decoder, 5 upsampling blocks, {K.n_params(model.decoder):,} params", "new"),
                         ("3x3 conv head -> 3x256x256 (pet, background, border)", "new")],
                        "arch_unet", f"U-Net, {K.n_params(model):,} params")
