"""Fine-tune three classifiers under identical rules, then random-search the best one."""
import copy, gc, time
import numpy as np, pandas as pd, torch, timm
from torch import nn
from . import common as K
from .. import data, metrics, plots
from .. import config as C

MODELS = {"resnet50": "resnet50.a1_in1k",
          "swin_tiny": "swin_tiny_patch4_window7_224.ms_in1k",
          "convnext_tiny": "convnext_tiny.fb_in1k"}
LAST_STAGE = {"resnet50": ("layer4",), "swin_tiny": ("layers.3", "norm"), "convnext_tiny": ("stages.3",)}
# Same trials for all three models (5 of the allowed 8).
TRIALS = [{"freeze": "all", "lr": 3e-5}, {"freeze": "all", "lr": 1e-4}, {"freeze": "last", "lr": 1e-4},
          {"freeze": "last", "lr": 3e-4}, {"freeze": "head", "lr": 1e-3}]
FIXED = {"weight_decay": 0.05, "batch": 32, "dropout": 0.0, "label_smoothing": 0.0, "augment": 2}
EPOCHS, PATIENCE, SEARCH_TRIALS = 15, 4, 30
if C.SMOKE:
    TRIALS, EPOCHS, SEARCH_TRIALS = TRIALS[3:], 1, 2

def build(name, n_classes, dropout=0.0, pretrained=True):
    return timm.create_model(MODELS[name], pretrained=pretrained and not C.SMOKE,
                             num_classes=n_classes, drop_rate=dropout)

def set_trainable(model, name, freeze):
    """freeze: 'all' = nothing frozen (fine-tune all), 'last' = last stage + head, 'head' = head only."""
    head = {id(p) for p in model.get_classifier().parameters()}
    for n, p in model.named_parameters():
        p.requires_grad_(freeze == "all" or id(p) in head
                         or (freeze == "last" and n.startswith(LAST_STAGE[name])))

def train_mode(model):
    """Frozen modules stay in eval mode so their BatchNorm statistics do not drift."""
    model.train()
    for m in model.modules():
        own = list(m.parameters(recurse=False))
        if own and not any(p.requires_grad for p in own):
            m.eval()

@torch.inference_mode()
def predict(model, loader):
    model.eval()
    out = [model(x.to(K.DEVICE)).argmax(1).cpu() for x, _ in loader]
    return torch.cat(out).numpy()

def train(name, hp, split, n_classes):
    C.seed_all()
    model = build(name, n_classes, hp["dropout"]).to(K.DEVICE)
    set_trainable(model, name, hp["freeze"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=K.DEVICE == "cuda")
    tl = K.loader(K.Classification(split["train"], hp["augment"]), hp["batch"], True)
    vl = K.loader(K.Classification(split["val"]), 64)
    yv = data.labels(split["val"])
    history, best, state, wait = [], -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        train_mode(model); tot = correct = seen = 0
        for x, y in tl:
            x, y = x.to(K.DEVICE), y.to(K.DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(K.DEVICE, enabled=K.DEVICE == "cuda"):
                out = model(x); loss = loss_fn(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); seen += len(y)
        sched.step()
        model.eval(); vloss = 0.0; preds = []
        with torch.inference_mode():
            for x, y in vl:
                out = model(x.to(K.DEVICE))
                vloss += nn.functional.cross_entropy(out, y.to(K.DEVICE), reduction="sum").item()
                preds.append(out.argmax(1).cpu())
        acc = metrics.accuracy(yv, torch.cat(preds).numpy())
        history.append({"epoch": epoch + 1, "train_loss": tot / seen, "train_acc": correct / seen,
                        "val_loss": vloss / len(yv), "val_acc": acc})
        print(f"{name} {hp['freeze']} lr={hp['lr']:.1e} epoch {epoch + 1} val_acc {acc:.4f}", flush=True)
        if acc > best:
            best, wait = acc, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    res = {"model": name, "hp": hp, "val_acc": best, "train_s": time.perf_counter() - start, "history": history,
           "trainable_params": sum(p.numel() for p in params)}
    del model; gc.collect()
    if K.DEVICE == "cuda":
        torch.cuda.empty_cache()
    return res, state

def run_trials(name, trials, tag, split, n_classes):
    """Resumable: finished trials are read from disk. Keeps the checkpoint of the best trial on VAL."""
    ck = C.CACHE / f"{tag}_{name}.pt"
    results = []
    for i, hp in enumerate(trials):
        f = C.RESULTS / "trials" / f"{tag}_{name}_{i:02d}.json"
        res = C.load_json(f)
        if res is None:
            res, state = train(name, hp, split, n_classes)
            if not results or res["val_acc"] > max(r["val_acc"] for r in results):
                torch.save({"state": state, "trial": i}, ck)
            C.save_json(f, res)
        results.append(res)
    best = int(np.argmax([r["val_acc"] for r in results]))
    if not ck.exists() or torch.load(ck, map_location="cpu")["trial"] != best:
        _, state = train(name, trials[best], split, n_classes)          # checkpoint lost: retrain it
        torch.save({"state": state, "trial": best}, ck)
    return results, best, ck

def test_once(name, hp, ck, tag, split, classes):
    """TEST is evaluated a single time; a stored result is never recomputed."""
    f = C.RESULTS / f"final_{tag}_{name}.json"
    res = C.load_json(f)
    if res:
        return res
    n = len(classes)
    model = build(name, n, hp["dropout"], pretrained=False)
    model.load_state_dict(torch.load(ck, map_location="cpu")["state"]); model.to(K.DEVICE)
    yt = data.labels(split["test"])
    pred = predict(model, K.loader(K.Classification(split["test"]), 64))
    res = {"TEST_acc": metrics.accuracy(yt, pred), "TEST_F1": metrics.macro_f1(yt, pred, n),
           "params": K.n_params(model), "size_MB": K.size_mb(model), "infer_s": K.latency(model, 224)}
    plots.confusion(metrics.confusion(yt, pred, n), classes, f"confusion_{tag}_{name}", f"{tag} {name} (TEST)")
    C.save_json(f, res); return res

def architecture_diagram(name, n_classes):
    m = build(name, n_classes, pretrained=False)
    total = K.n_params(m); head = sum(p.numel() for p in m.get_classifier().parameters())
    body = {"resnet50": [("7x7 conv stem + max pool -> 64x56x56", ""), ("layer1: 3 bottlenecks -> 256x56x56", ""),
                         ("layer2: 4 bottlenecks -> 512x28x28", ""), ("layer3: 6 bottlenecks -> 1024x14x14", ""),
                         ("layer4: 3 bottlenecks -> 2048x7x7", "last"), ("global average pool -> 2048", "last")],
            "swin_tiny": [("4x4 patch embedding -> 56x56x96", ""), ("stage 1: 2 Swin blocks, 56x56x96", ""),
                          ("stage 2: merge + 2 blocks, 28x28x192", ""), ("stage 3: merge + 6 blocks, 14x14x384", ""),
                          ("stage 4: merge + 2 blocks, 7x7x768", "last"), ("LayerNorm + average pool -> 768", "last")],
            "convnext_tiny": [("4x4 conv stem -> 96x56x56", ""), ("stage 1: 3 ConvNeXt blocks, 96x56x56", ""),
                              ("stage 2: 3 blocks, 192x28x28", ""), ("stage 3: 9 blocks, 384x14x14", ""),
                              ("stage 4: 3 blocks, 768x7x7", "last"), ("average pool + LayerNorm -> 768", "last")]}[name]
    return total, head, body

def run():
    C.ensure_dirs()
    split, classes = data.load(); n = len(classes)
    rows, best_runs = [], {}
    for name in MODELS:
        results, b, ck = run_trials(name, [{**FIXED, **t} for t in TRIALS], "compare", split, n)
        r, hp = results[b], results[b]["hp"]
        fin = test_once(name, hp, ck, "compare", split, classes)
        best_runs[name] = r
        total, head, body = architecture_diagram(name, n)
        status = {"all": "finetuned", "last": "frozen", "head": "frozen"}[hp["freeze"]]
        blocks = [("input 3x224x224", "io")]
        for text, where in body:
            blocks.append((text, "finetuned" if hp["freeze"] == "last" and where == "last" else status))
        blocks.append((f"new linear head -> {n} breeds ({head:,} params); total {total:,}", "new"))
        plots.block_diagram(blocks, f"arch_{name}", f"{name} (chosen: freeze={hp['freeze']})")
        plots.lines({"train": ([h["epoch"] for h in r["history"]], [h["train_loss"] for h in r["history"]]),
                     "val": ([h["epoch"] for h in r["history"]], [h["val_loss"] for h in r["history"]])},
                    f"curve_loss_{name}", "epoch", "loss")
        plots.lines({"train": ([h["epoch"] for h in r["history"]], [h["train_acc"] for h in r["history"]]),
                     "val": ([h["epoch"] for h in r["history"]], [h["val_acc"] for h in r["history"]])},
                    f"curve_acc_{name}", "epoch", "accuracy")
        rows.append({"model": name, "freeze": hp["freeze"], "lr": hp["lr"], "VAL_acc": r["val_acc"],
                     "trials": len(results), "trainable_params": r["trainable_params"],
                     "train_s_chosen": r["train_s"], "train_s_all_trials": sum(x["train_s"] for x in results), **fin})

    best = max(best_runs, key=lambda k: best_runs[k]["val_acc"])
    knn_csv = C.RESULTS / "table_1_2_feature_sets.csv"
    if knn_csv.exists():
        k = pd.read_csv(knn_csv).sort_values("KNN_VAL_acc", ascending=False, kind="stable").iloc[0]
        rows.append({"model": f"K-NN {k.feature_set} (K={k.K}, {k.distance})", "VAL_acc": k.KNN_VAL_acc,
                     "TEST_acc": k.KNN_TEST_acc, "TEST_F1": k.KNN_TEST_F1})
    pd.DataFrame(rows).to_csv(C.RESULTS / "table_2_1_classifiers.csv", index=False)
    search(best, split, classes)

def sample(rng):
    return {"lr": float(10 ** rng.uniform(-5, -3)), "weight_decay": float(10 ** rng.uniform(-4, -1)),
            "batch": int(rng.choice([16, 32, 64])), "dropout": float(round(rng.uniform(0, 0.5), 2)),
            "label_smoothing": float(round(rng.uniform(0, 0.2), 2)), "augment": int(rng.integers(0, 4)),
            "freeze": str(rng.choice(["head", "last", "all"]))}

def search(name, split, classes):
    rng = np.random.default_rng(C.SEED)
    trials = [sample(rng) for _ in range(SEARCH_TRIALS)]
    results, b, ck = run_trials(name, trials, "search", split, len(classes))
    fin = test_once(name, trials[b], ck, "search", split, classes)
    rows = [{"trial": i, "model": name, **r["hp"], "VAL_acc": r["val_acc"], "epochs": len(r["history"]),
             "train_s": r["train_s"], "chosen": i == b,
             "TEST_acc_once": fin["TEST_acc"] if i == b else None, "TEST_F1_once": fin["TEST_F1"] if i == b else None}
            for i, r in enumerate(results)]
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "table_2_4_search.csv", index=False)
    import matplotlib.pyplot as plt
    keys = ["lr", "weight_decay", "batch", "dropout", "label_smoothing", "augment", "freeze"]
    fig, ax = plt.subplots(2, 4, figsize=(14, 6))
    for a, key in zip(ax.ravel(), keys):
        a.scatter(df[key], df.VAL_acc); a.set_xlabel(key); a.set_ylabel("VAL accuracy")
        if key in ("lr", "weight_decay"):
            a.set_xscale("log")
    ax.ravel()[-1].axis("off")
    plots.save(fig, "search_hyperparameters")
    h = results[b]["history"]; e = [x["epoch"] for x in h]
    plots.lines({"train": (e, [x["train_loss"] for x in h]), "val": (e, [x["val_loss"] for x in h])},
                "curve_loss_tuned", "epoch", "loss")
