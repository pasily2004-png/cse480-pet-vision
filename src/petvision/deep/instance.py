"""Instance segmentation: COCO-pretrained Mask R-CNN, one 'pet' class plus background.

Targets: trimap class 'pet' is the instance mask; border pixels are NOT merged, so the pet
definition is identical to the semantic model's pet class and their IoUs are comparable.
"""
import time
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchmetrics.detection import MeanAveragePrecision
from . import common as K, segment
from .. import data, plots
from .. import config as C

LRS, EPOCHS, INPUT = (0.002, 0.005, 0.01), 8, 512
if C.SMOKE:
    LRS, EPOCHS, INPUT = (0.002,), 1, 256

def build(pretrained=True):
    real = pretrained and not C.SMOKE
    kw = {"min_size": INPUT, "max_size": INPUT}
    if real:
        m = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1, **kw)
    else:
        m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, **kw)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return m

def target(trimap):
    mask = trimap == 0
    ys, xs = torch.where(mask)
    if len(ys) == 0:
        return {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.int64),
                "masks": torch.zeros((0, *mask.shape), dtype=torch.uint8)}
    box = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32)
    return {"boxes": box, "labels": torch.ones(1, dtype=torch.int64), "masks": mask[None].to(torch.uint8)}

class Instances(K.Masks):
    def __init__(self, items, train=False):
        super().__init__(items, train, normalise=False)        # the model normalises internally
    def __getitem__(self, i):
        x, tri = super().__getitem__(i)
        return x, target(tri)

def collate(b):
    return tuple(zip(*b))

@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    metric = MeanAveragePrecision(iou_type=("bbox", "segm"))
    for xs, ts in loader:
        out = model([x.to(K.DEVICE) for x in xs])
        preds = [{"boxes": o["boxes"].cpu(), "scores": o["scores"].cpu(), "labels": o["labels"].cpu(),
                  "masks": (o["masks"][:, 0] > 0.5).cpu()} for o in out]
        metric.update(preds, [{**t, "masks": t["masks"].bool()} for t in ts])
    r = metric.compute()
    return {k: max(0.0, float(r[v])) for k, v in (("box_AP50", "bbox_map_50"), ("box_AP", "bbox_map"),
                                                  ("mask_AP50", "segm_map_50"), ("mask_AP", "segm_map"))}

def train(lr, split):
    C.seed_all()
    model = build().to(K.DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    tl = K.loader(Instances(split["train"], True), 2 if C.SMOKE else 8, True, collate_fn=collate)
    vl = K.loader(Instances(split["val"]), 4, collate_fn=collate)
    warm = torch.optim.lr_scheduler.LinearLR(opt, 0.05, total_iters=min(300, len(tl)))
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * len(tl))
    scaler = torch.amp.GradScaler(enabled=K.DEVICE == "cuda")
    hist, best, state, start = [], -1.0, None, time.perf_counter()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0
        for xs, ts in tl:
            xs = [x.to(K.DEVICE) for x in xs]; ts = [{k: v.to(K.DEVICE) for k, v in t.items()} for t in ts]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(K.DEVICE, enabled=K.DEVICE == "cuda"):
                loss = sum(model(xs, ts).values())
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt); scaler.update(); warm.step(); cos.step()
            tot += loss.item()
        # Validation loss: the model only returns losses in train mode; no gradients, weights unchanged.
        vloss = 0.0
        with torch.no_grad():
            for xs, ts in vl:
                vloss += sum(model([x.to(K.DEVICE) for x in xs],
                                   [{k: v.to(K.DEVICE) for k, v in t.items()} for t in ts]).values()).item()
        ap = evaluate(model, vl)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(tl), "val_loss": vloss / len(vl), **ap})
        print(f"maskrcnn lr={lr} epoch {ep + 1} mask AP {ap['mask_AP']:.4f}", flush=True)
        if ap["mask_AP"] > best:
            best, state = ap["mask_AP"], {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    return {"lr": lr, "val_mask_AP": best, "history": hist, "train_s": time.perf_counter() - start}, state

@torch.inference_mode()
def compare_pet_iou(model, split):
    """Same TEST images, same ground truth (trimap pet class) for both models."""
    unet = segment.build(False); unet.load_state_dict(torch.load(C.CACHE / "unet.pt", map_location="cpu"))
    unet.to(K.DEVICE).eval(); model.eval()
    raw, norm = K.Masks(split["test"], normalise=False), K.Masks(split["test"])
    inter, union = np.zeros(2), np.zeros(2)
    show = set(np.linspace(0, len(raw) - 1, 4).astype(int).tolist()); shown = []
    for i in range(len(raw)):
        x, tri = raw[i]; gt = tri == 0
        o = model([x.to(K.DEVICE)])[0]
        keep = o["scores"] > 0.5
        a = (o["masks"][keep, 0] > 0.5).any(0).cpu() if keep.any() else torch.zeros_like(gt)
        b = unet(norm[i][0][None].to(K.DEVICE)).argmax(1)[0].cpu() == 0
        for j, p in enumerate((a, b)):
            inter[j] += (p & gt).sum().item(); union[j] += (p | gt).sum().item()
        if i in show:
            shown.append((x.permute(1, 2, 0), gt, a, b))
    fig, ax = plt.subplots(len(shown), 4, figsize=(11, 2.8 * len(shown)), squeeze=False)
    for r, row in enumerate(shown):
        for c, (t, im) in enumerate(zip(("image", "ground truth", "Mask R-CNN", "U-Net"), row)):
            ax[r, c].imshow(im, **({} if c == 0 else {"vmin": 0, "vmax": 1})); ax[r, c].set_title(t); ax[r, c].axis("off")
    plots.save(fig, "predictions_instance_vs_semantic")
    iou = inter / np.maximum(union, 1)
    return {"pet_IoU_maskrcnn": float(iou[0]), "pet_IoU_unet": float(iou[1])}

def run():
    C.ensure_dirs()
    split, _ = data.load()
    results = []
    for lr in LRS:
        f, ck = C.RESULTS / "trials" / f"maskrcnn_{lr}.json", C.CACHE / f"maskrcnn_{lr}.pt"
        res = C.load_json(f)
        if res is None or not ck.exists():
            res, state = train(lr, split)
            torch.save(state, ck); C.save_json(f, res)
        results.append(res)
    best = max(results, key=lambda r: r["val_mask_AP"])
    model = build(False); model.load_state_dict(torch.load(C.CACHE / f"maskrcnn_{best['lr']}.pt", map_location="cpu"))
    model.to(K.DEVICE)
    final = C.RESULTS / "final_maskrcnn.json"
    fin = C.load_json(final)
    if fin is None:
        fin = {s.upper(): evaluate(model, K.loader(Instances(split[s]), 4, collate_fn=collate)) for s in ("val", "test")}
        fin.update(compare_pet_iou(model, split))
        fin.update(infer_s=K.latency(model, 256, as_list=True), params=K.n_params(model), size_MB=K.size_mb(model))
        C.save_json(final, fin)
    rows = [{"model": "Mask R-CNN R50-FPN", "lr": r["lr"], "epochs_max": EPOCHS,
             "VAL_mask_AP": r["val_mask_AP"], "train_s": r["train_s"], "chosen": r is best} for r in results]
    for row in rows:
        if row["chosen"]:
            for s in ("VAL", "TEST"):
                row.update({f"final_{s}_{k}": v for k, v in fin[s].items()})
            row.update({k: fin[k] for k in ("infer_s", "pet_IoU_maskrcnn", "pet_IoU_unet")})
    pd.DataFrame(rows).to_csv(C.RESULTS / "table_2_3_instance.csv", index=False)
    h = best["history"]; e = [x["epoch"] for x in h]
    plots.lines({"train": (e, [x["train_loss"] for x in h]), "val": (e, [x["val_loss"] for x in h])},
                "curve_loss_maskrcnn", "epoch", "multi-task loss")
    plots.lines({"mask AP": (e, [x["mask_AP"] for x in h]), "box AP": (e, [x["box_AP"] for x in h])},
                "curve_ap_maskrcnn", "epoch", "VAL AP")
    plots.block_diagram([("input 3x256x256 (resized inside to 512)", "io"),
                         ("ResNet-50 (stem + layer1 frozen by torchvision default)", "frozen"),
                         ("ResNet-50 layer2-4 + FPN, 256 channels per level", "finetuned"),
                         ("Region Proposal Network", "finetuned"), ("RoIAlign + two FC layers", "finetuned"),
                         ("new box/class head: pet vs background", "new"),
                         ("mask convolutions", "finetuned"), ("new mask predictor: 28x28 per RoI", "new")],
                        "arch_maskrcnn", f"Mask R-CNN, {K.n_params(model):,} params")
