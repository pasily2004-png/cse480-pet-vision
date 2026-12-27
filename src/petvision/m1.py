"""Milestone 1 experiments. Every decision uses VAL; TEST is evaluated once, at the end."""
import gc, tracemalloc
import numpy as np, pandas as pd, cv2
from . import data, knn, metrics, selection, plots
from . import config as C
from .preprocess import Config
from .features import handcrafted as H, backbone, bovw

KS, METRICS = (3, 5, 9, 15), ("euclidean", "cosine")
MRMR_KS, VOCABS = (20, 50, 100), (100, 200, 500)

def concat(d, keys):
    return np.concatenate([d[k] for k in keys], 1)

def table(rows, name):
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / f"{name}.csv", index=False)
    print(f"\n== {name}\n{df.to_string(index=False)}"); return df

def nn_val(tr, ytr, va, yva, k=1, metric="euclidean"):
    s = knn.Standardiser().fit(tr)
    return metrics.accuracy(yva, knn.predict(s(tr), ytr, s(va), k, metric))

def preprocessing_study(split, y):
    """One change at a time from the baseline; handcrafted features and 1-NN."""
    base = Config()
    variants = {"baseline 128": base, "mean filter": Config(filter="mean"), "gaussian filter": Config(filter="gaussian"),
                "median filter": Config(filter="median"), "hist equalisation": Config(contrast="equalise"),
                "contrast stretch": Config(contrast="stretch"), "normalisation": Config(normalise=True),
                "resize 96": Config(size=96), "resize 64": Config(size=64)}
    acc, rows = {}, []

    def run(label, cfg):
        with C.Timer() as t:
            tr, _ = H.extract(split["train"], cfg)
        va, _ = H.extract(split["val"], cfg)
        xtr, xva = concat(tr, H.FAMILIES[:4]), concat(va, H.FAMILIES[:4])
        row = {"change": label, "config": cfg.tag(), "features": xtr.shape[1],
               "VAL_acc_1NN": nn_val(xtr, y["train"], xva, y["val"]), "seconds_per_image": t.s / len(split["train"])}
        for f in H.FAMILIES[:4]:
            row[f"VAL_{f}"] = nn_val(tr[f], y["train"], va[f], y["val"])
        rows.append(row); return row["VAL_acc_1NN"]

    for label, cfg in variants.items():
        acc[label] = run(label, cfg)
    pick = lambda names: max(names, key=lambda n: acc[n])          # first (simplest) wins ties
    final = Config(
        size=variants[pick(["baseline 128", "resize 96", "resize 64"])].size,
        filter=variants[pick(["baseline 128", "mean filter", "gaussian filter", "median filter"])].filter,
        contrast=variants[pick(["baseline 128", "hist equalisation", "contrast stretch"])].contrast,
        normalise=variants[pick(["baseline 128", "normalisation"])].normalise)
    # Winning steps may not combine well, so compare the combination against the best single change.
    candidates = {pick(list(variants)): variants[pick(list(variants))]}
    if final not in variants.values():
        acc["combined winners"] = run("combined winners", final); candidates["combined winners"] = final
    else:
        candidates["combined winners"] = final
        acc.setdefault("combined winners", acc[next(k for k, v in variants.items() if v == final)])
    best = max(candidates, key=lambda n: acc[n])
    table(rows, "table_1_1_preprocessing")
    plots.bars([r["change"] for r in rows], [r["VAL_acc_1NN"] for r in rows], "preprocessing_1nn", "VAL accuracy (1-NN)")
    plots.preprocessing_examples(split["train"][0], [(k, v) for k, v in variants.items() if k != "baseline 128"])
    return candidates[best]

def descriptor_parameters(split, y, cfg):
    """Choose bins, LBP, GLCM and HOG settings on VAL, one family at a time."""
    P = H.Params
    grid = {"colour": [P(), P(rgb_bins=8, hue_bins=12), P(rgb_bins=32, hue_bins=36)],
            "lbp": [P(), P(lbp_radius=2), P(lbp_grid=2)],
            "glcm": [P(), P(glcm_distances=(1, 2, 4)), P(glcm_levels=16)],
            "hog": [P(), P(hog_cells=4), P(hog_bins=12)]}
    cache, rows, chosen = {}, [], {}
    for fam, options in grid.items():
        best = None
        for p in options:
            if p not in cache:
                cache[p] = (H.extract(split["train"], cfg, p)[0], H.extract(split["val"], cfg, p)[0])
            tr, va = cache[p]
            a = nn_val(tr[fam], y["train"], va[fam], y["val"])
            rows.append({"family": fam, "settings": str({k: v for k, v in p.as_dict().items() if k.startswith(
                {"colour": ("rgb", "hue"), "lbp": ("lbp",), "glcm": ("glcm",), "hog": ("hog",)}[fam])}),
                         "features": tr[fam].shape[1], "VAL_acc_1NN": a})
            if best is None or a > best[0]:
                best = (a, p)
        chosen[fam] = best[1]
    table(rows, "table_1_1b_descriptor_settings")
    c, l, g, h = (chosen[f] for f in ("colour", "lbp", "glcm", "hog"))
    return P(rgb_bins=c.rgb_bins, hue_bins=c.hue_bins, lbp_radius=l.lbp_radius, lbp_grid=l.lbp_grid,
             glcm_distances=g.glcm_distances, glcm_levels=g.glcm_levels, hog_cells=h.hog_cells, hog_bins=h.hog_bins)

def build_features(split, y, cfg, p):
    """Return feature sets {name: {split: matrix}}, column metadata and per-method seconds per image."""
    hand, times = {}, {}
    for s, items in split.items():
        hand[s], t = H.extract(items, cfg, p)
        if s == "train":
            times = t
    names = H.names(cfg, p)
    model = backbone.build()
    back = {}
    for s, items in split.items():
        back[s], sec = backbone.extract(items, model)
        if s == "train":
            times["backbone"] = sec
    desc = {}
    for s, items in split.items():
        desc[s], sec = bovw.extract_descriptors(items)
        if s == "train":
            times["sift"] = sec
    best, rows = None, []
    for k in VOCABS:
        vocab = bovw.build_vocabulary(desc["train"], k)
        k_eff = vocab.n_clusters
        with C.Timer() as t:
            h = {s: bovw.encode(desc[s], vocab, k_eff) for s in split}
        a = max(nn_val(h["train"], y["train"], h["val"], y["val"], kk, m) for kk in KS for m in METRICS)
        rows.append({"vocabulary": k_eff, "VAL_acc_best_KNN": a})
        if best is None or a > best[0]:
            best = (a, h, k_eff, t.s / sum(map(len, split.values())))
    table(rows, "table_1_1c_vocabulary")
    _, bv, k_eff, enc = best
    times["bovw"] = times.pop("sift") + enc

    sets = {f: {s: hand[s][f] for s in split} for f in H.FAMILIES}
    sets["handcrafted"] = {s: concat(hand[s], H.FAMILIES) for s in split}
    sets["backbone"] = back
    sets["bovw"] = bv
    sets["ALL"] = {s: np.concatenate([sets[m][s] for m in ("handcrafted", "backbone", "bovw")], 1) for s in split}

    prep, how = cfg.as_dict(), H.how(p)
    meta = []
    for f in H.FAMILIES:
        meta += [{"name": n, "method": f"handcrafted/{f}", "computed": how[f], "preprocessing": prep,
                  "resolution": [cfg.size, cfg.size]} for n in names[f]]
    meta += [{"name": f"deit_cls_{i}", "method": "backbone", "computed": f"class token of frozen {backbone.NAME}",
              "preprocessing": "resize, ImageNet mean/std normalisation", "resolution": [224, 224]}
             for i in range(back["train"].shape[1])]
    meta += [{"name": f"bovw_word_{i}", "method": "bovw", "computed": f"SIFT + k-means (k={k_eff}) word histogram, L1",
              "preprocessing": "greyscale, resize", "resolution": [224, 224]} for i in range(k_eff)]
    for i, m in enumerate(meta):
        m_ = {"index": i}; m_.update(m); meta[i] = m_
    return sets, meta, times

def save_features(sets, meta, y):
    for m in ("handcrafted", "backbone", "bovw", "ALL"):
        for s, x in sets[m].items():
            np.save(C.FEATURES / f"{m}_{s}.npy", x)
    for s, v in y.items():
        np.save(C.FEATURES / f"labels_{s}.npy", v)
    C.save_json(C.FEATURES / "feature_dictionary.json", {"columns_of": "ALL_*.npy", "features": meta})

def predict_cost(tr, ytr, q, k, metric):
    """Prediction time per image (s) and peak extra memory (MB), standardisation included."""
    gc.collect(); tracemalloc.start()
    with C.Timer() as t:
        s = knn.Standardiser().fit(tr); pred = knn.predict(s(tr), ytr, s(q), k, metric)
    peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    return pred, t.s / len(q), peak

def final_eval(x, y, k, metric, n):
    out = {}
    for s in ("val", "test"):
        pred, sec, mem = predict_cost(x["train"], y["train"], x[s], k, metric)
        out[s] = {"pred": pred, "acc": metrics.accuracy(y[s], pred), "f1": metrics.macro_f1(y[s], pred, n),
                  "sec": sec, "mem": mem}
    return out

def evaluate(sets, y, classes, meta, times):
    n = len(classes)
    t12, t13, t15, chosen, curves = [], [], [], {}, {}
    for name, x in sets.items():
        sc = knn.Standardiser().fit(x["train"]); tr, va = sc(x["train"]), sc(x["val"])
        results = {}
        for metric in METRICS:
            nb = knn.neighbours(tr, va, max(KS), metric)
            for k in KS:
                results[(k, metric)] = metrics.accuracy(y["val"], knn.vote(y["train"][nb[:, :k]]))
                t13.append({"feature_set": name, "K": k, "distance": metric, "VAL_acc": results[(k, metric)]})
            curves.setdefault(name, {})[metric] = [results[(k, metric)] for k in KS]
        k, metric = max(results, key=results.get)
        chosen[name] = (k, metric)
        one, tuned = final_eval(x, y, 1, "euclidean", n), final_eval(x, y, k, metric, n)
        row = {"feature_set": name, "features": tr.shape[1], "K": k, "distance": metric}
        for tag, r in (("1NN", one), ("KNN", tuned)):
            for s in ("val", "test"):
                row[f"{tag}_{s.upper()}_acc"], row[f"{tag}_{s.upper()}_F1"] = r[s]["acc"], r[s]["f1"]
        t12.append(row)
        plots.confusion(metrics.confusion(y["test"], tuned["test"]["pred"], n), classes,
                        f"confusion_knn_{name}", f"{name}: K={k}, {metric} (TEST)")
        if name == "handcrafted":
            extraction = sum(times[f] for f in H.FAMILIES)
        elif name == "ALL":
            extraction = sum(times.values())
        else:
            extraction = times[name]
        for kk in (1,) + KS:
            _, sec, mem = predict_cost(x["train"], y["train"], x["test"], kk, metric)
            t15.append({"configuration": f"{name} K={kk}", "extract_s_per_image": extraction,
                        "feature_MB": sum(v.nbytes for v in x.values()) / 1e6, "peak_predict_MB": mem,
                        "selection_s": 0.0, "predict_s_per_image": sec,
                        "TEST_acc": tuned["test"]["acc"] if kk == k else np.nan})
    for r in t13:
        r["chosen"] = (r["K"], r["distance"]) == chosen[r["feature_set"]]
        r["TEST_acc_once"] = next(t["KNN_TEST_acc"] for t in t12 if t["feature_set"] == r["feature_set"]) if r["chosen"] else np.nan

    k, metric = chosen["ALL"]
    t14, x = [], sets["ALL"]
    methods = [m["method"].split("/")[0] for m in meta]
    for kf in MRMR_KS:
        gc.collect(); tracemalloc.start()
        with C.Timer() as t:
            cols = selection.select(x["train"], y["train"], kf)
        mem = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
        sub = {s: v[:, cols] for s, v in x.items()}
        r = final_eval(sub, y, k, metric, n)
        counts = {m: sum(methods[c] == m for c in cols) for m in ("handcrafted", "backbone", "bovw")}
        t14.append({"k": kf, "selected": len(cols), "K": k, "distance": metric, "VAL_acc": r["val"]["acc"],
                    "TEST_acc": r["test"]["acc"], "selection_s": t.s, **{f"from_{a}": b for a, b in counts.items()}})
        C.save_json(C.RESULTS / f"mrmr_k{kf}_features.json", [meta[c] for c in cols])
        t15.append({"configuration": f"mRMR k={kf}", "extract_s_per_image": sum(times.values()),
                    "feature_MB": sum(v.nbytes for v in sub.values()) / 1e6, "peak_predict_MB": max(mem, r["test"]["mem"]),
                    "selection_s": t.s, "predict_s_per_image": r["test"]["sec"], "TEST_acc": r["test"]["acc"]})

    table(t12, "table_1_2_feature_sets"); table(t13, "table_1_3_knn_grid"); table(t14, "table_1_4_mrmr")
    table(t15, "table_1_5_cost")
    for metric in METRICS:
        plots.lines({f: (KS, v[metric]) for f, v in curves.items()}, f"val_vs_K_{metric}", "K", f"VAL accuracy ({metric})")
    plots.lines({"mRMR on ALL": (MRMR_KS, [r["VAL_acc"] for r in t14])}, "val_vs_k_mrmr", "number of features k", "VAL accuracy")
    C.save_json(C.RESULTS / "m1_chosen.json", {"knn": chosen, "mrmr": selection.description()})

def run():
    C.ensure_dirs(); C.seed_all()
    split, classes = data.load()
    y = {s: data.labels(v) for s, v in split.items()}
    C.save_json(C.RESULTS / "data.json", {"classes": classes, "sizes": {s: len(v) for s, v in split.items()},
                                          "seed": C.SEED, "hardware": C.hardware(), "smoke": C.SMOKE})
    cfg = preprocessing_study(split, y)
    p = descriptor_parameters(split, y, cfg)
    C.save_json(C.RESULTS / "m1_settings.json", {"preprocessing": cfg.as_dict(), "descriptors": p.as_dict(),
                                                 "backbone": backbone.NAME})
    sets, meta, times = build_features(split, y, cfg, p)
    save_features(sets, meta, y)
    C.save_json(C.RESULTS / "extraction_times.json", times)
    plots.descriptor_examples(split["train"], classes, cfg)
    plots.visualisations(split["train"], cfg)
    evaluate(sets, y, classes, meta, times)
