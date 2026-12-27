"""Send ONE photo through every file of the project and record each file's input and output.

    python scripts/trace_image.py my_pet.jpg            -> journey/CSE480_journey.html

Steps that need the dataset, saved features or trained models are run when those exist
(your Colab/Drive folder has them). Otherwise they are marked "needs Colab"; nothing is made up.
It only reads the project; it writes nothing except the journey folder.
"""
import base64, io, json, subprocess, sys, traceback, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from petvision import config as C, data, preprocess, knn, metrics, selection, plots
from petvision.features import colour, lbp, glcm, hog, handcrafted as H

photo = Path(sys.argv[1]).resolve()
OUT = C.OUT / "journey"; OUT.mkdir(parents=True, exist_ok=True)
T = {}

def uri(rgb, q=85):
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1] if rgb.ndim == 3 else rgb), [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()
def img(a, cap, w=420):
    return {"img": uri(a), "cap": cap, "w": w}
def text(s):
    return {"text": s}
def fig_item(fig, cap):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=90, bbox_inches="tight"); plt.close(fig)
    return {"img": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), "cap": cap, "w": 680}
def bar(values, cap):
    fig, ax = plt.subplots(figsize=(8, 2.4)); ax.bar(range(len(values)), values, width=.9)
    return fig_item(fig, cap)
def big(a, side=384):
    return cv2.resize(a, (side, side), interpolation=cv2.INTER_NEAREST)
def nums(v, n=8):
    return "[" + ", ".join(f"{x:.3f}" for x in np.ravel(v)[:n]) + (", ...]" if np.size(v) > n else "]")

class Needs(Exception):
    pass
def need(cond, what):
    if not cond:
        raise Needs(what)

step_no = [0]
def step(path, fn):
    """fn() returns (inputs, outputs, note). Missing data becomes 'needs Colab', never a fake value."""
    step_no[0] += 1
    d = {"step": step_no[0], "status": "ran", "in": [], "out": [], "note": ""}
    try:
        r = fn()
        d["in"], d["out"] = r[0], r[1]
        d["note"] = r[2] if len(r) > 2 else ""
        if len(r) > 3:
            d["status"] = r[3]
    except Needs as e:
        d["status"], d["note"] = "needs", f"Not run here: it needs {e}. Run this script in Colab to fill it in."
    except Exception as e:
        d["status"], d["note"] = "needs", f"Could not run: {type(e).__name__}: {e}"
        traceback.print_exc()
    T[path] = d
    print(f"{d['step']:2d} {d['status']:5s} {path}")

# ------------------------------------------------------------------ what is available
settings = C.load_json(C.RESULTS / "m1_settings.json")
if settings:
    cfg = preprocess.Config(**settings["preprocessing"])
    P = H.Params(**{k: tuple(v) if isinstance(v, list) else v for k, v in settings["descriptors"].items()})
    source = "settings chosen by your Milestone 1 run"
else:   # the values your Milestone 1 run chose
    cfg = preprocess.Config(size=128, contrast="equalise")
    P = H.Params(rgb_bins=16, hue_bins=18, lbp_radius=2, lbp_grid=4, glcm_distances=(1, 3),
                 glcm_levels=32, hog_cells=4, hog_bins=9)
    source = "the settings your Milestone 1 run chose"
have_splits = all((C.SPLITS / f"{s}.txt").exists() for s in ("train", "val", "test"))
have_data = C.SMOKE or (C.DATA / "oxford-iiit-pet").exists() or "google.colab" in sys.modules or Path("/content/drive").exists()
split = classes = None
if have_data:
    try:
        split, classes = data.load()
    except Exception:
        traceback.print_exc()
info = C.load_json(C.RESULTS / "data.json")
classes = classes or (info or {}).get("classes")

full = data.read_rgb(str(photo))
h, w = full.shape[:2]
view = cv2.resize(full, (420, round(420 * h / w)), interpolation=cv2.INTER_AREA)
small = data.read_rgb(str(photo), cfg.size)
done = {}

def f_run_m1():
    return [text("Command:  python scripts/run_m1.py")], [text("Calls m1.run(), which starts every Milestone 1 experiment.")], \
        "This file does not touch the photo itself. It is the start button.", "none"
def f_m1():
    return [text("The whole dataset (TRAIN, VAL, TEST)")], [text("Calls, in order: preprocessing study, descriptor settings, "
        "build features, save features, evaluate.\nFor your one photo, the steps that follow show what it does to each picture.\n"
        f"Settings used here ({source}):\n{cfg.as_dict()}\n{P.as_dict()}")], "The manager: it runs experiments on the whole dataset, not on one photo.", "none"
def f_config():
    C.seed_all()
    return [text("Environment variables PET_DATA, PET_OUT, PET_SMOKE")], \
        [text(f"seed = {C.SEED}\nproject folder = {C.ROOT}\nresults folder = {C.RESULTS}\nhardware = {C.hardware()}")], \
        "Sets up folders and the random seed before anything else runs."
def f_data():
    out = [img(view, f"read_rgb(path): {w}x{h} pixels, 3 colour channels (red, green, blue)"),
           img(big(small), f"read_rgb(path, {cfg.size}): resized to {cfg.size}x{cfg.size} (shown enlarged)", 384),
           text(f"Top-left pixel (R, G, B) = {small[0, 0].tolist()}\nArray shape = {small.shape}, type = {small.dtype}")]
    if split:
        out.append(text("Dataset split sizes: " + ", ".join(f"{k} = {len(v)}" for k, v in split.items())))
    return [text(f"File path: {photo.name}")], out, "Loads the photo as a grid of numbers."
def f_pre():
    done["pre"] = preprocess.apply(small, cfg)
    g0, g1 = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.cvtColor(done["pre"], cv2.COLOR_RGB2GRAY)
    done["grey"] = g1
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.4))
    for a, g, t in ((ax[0], g0, "brightness before"), (ax[1], g1, "brightness after")):
        a.bar(range(256), preprocess.histogram256(g), width=1); a.set_title(t)
    extra = [img(big(fn(small), 192), f"for comparison: {n}", 192) for n, fn in
             (("mean filter", preprocess.mean_filter), ("median filter", preprocess.median_filter))]
    return [img(big(small), "resized photo", 320)], [img(big(done["pre"]), f"after preprocessing ({cfg.tag()})", 320),
            fig_item(fig, "How many pixels have each brightness level")] + extra, "Only the chosen steps are applied; the two filters are shown just to compare."
def f_colour():
    v = colour.colour_features(done["pre"], P.rgb_bins, P.hue_bins); done["colour"] = v
    names = colour.colour_names(P.rgb_bins, P.hue_bins)
    return [img(big(done["pre"]), "preprocessed photo", 256)], [bar(v[24:24 + 3 * P.rgb_bins], "red, green and blue histograms side by side"),
        bar(v[24 + 3 * P.rgb_bins:], "hue (colour tone) histogram"),
        text(f"{len(v)} numbers. First few:\n" + "\n".join(f"{n} = {x:.3f}" for n, x in zip(names[:8], v[:8])))]
def f_lbp():
    g = done["grey"]; m, n = lbp.lbp_map(g, P.lbp_radius, P.lbp_points)
    v = lbp.lbp_features(g, P.lbp_radius, P.lbp_points, P.lbp_grid); done["lbp"] = v
    return [img(big(g), "grey photo", 256)], [img(big((m * 255 // (n - 1)).astype(np.uint8)), "texture code of every pixel (shown as brightness)", 320),
        bar(v[:n], f"how often each of the {n} texture codes appears"),
        text(f"{len(v)} numbers = {n} codes x (1 whole image + {P.lbp_grid}x{P.lbp_grid} cells)")]
def f_glcm():
    g = done["grey"]; v = glcm.glcm_features(g, P.glcm_distances, levels=P.glcm_levels); done["glcm"] = v
    q = (g.astype(np.int64) * P.glcm_levels) // 256
    m = glcm.glcm(q, 0, 1, P.glcm_levels)
    fig, ax = plt.subplots(figsize=(3.6, 3.2)); ax.imshow(np.log1p(m * 1000)); ax.set_xlabel("grey level of right neighbour"); ax.set_ylabel("grey level of pixel")
    names = glcm.glcm_names(P.glcm_distances)
    return [img(big(g), "grey photo", 256)], [fig_item(fig, "which grey levels sit next to each other (distance 1, horizontal)"),
        text(f"{len(v)} numbers. First direction:\n" + "\n".join(f"{n} = {x:.3f}" for n, x in zip(names[:5], v[:5])))]
def f_hog():
    g = done["grey"]; cell = cfg.size // P.hog_cells
    hist = hog.cell_histograms(g, cell, P.hog_bins)
    canvas = (big(g) * 0.35).astype(np.uint8); canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    s = 384 // P.hog_cells
    for y in range(hist.shape[0]):
        for x in range(hist.shape[1]):
            c = np.array([x * s + s // 2, y * s + s // 2])
            for b, m in enumerate(hist[y, x] / (hist[y, x].max() + 1e-9)):
                a = np.deg2rad((b + .5) * 180 / P.hog_bins + 90)     # edge direction is at right angles to the gradient
                d = np.array([np.cos(a), np.sin(a)]) * m * s * .45
                cv2.line(canvas, tuple((c - d).astype(int).tolist()), tuple((c + d).astype(int).tolist()), (255, 210, 60), 1, cv2.LINE_AA)
    v = hog.hog_features(g, cell, 2, P.hog_bins); pooled = hog.pooled_hog_features(g, cell, 2, P.hog_bins)
    done["hog"], done["hogpool"] = v, pooled
    return [img(big(g), "grey photo", 256)], [img(canvas, "edge directions in each cell (longer line = stronger edge)", 384),
        text(f"hog_features: {len(v)} numbers {nums(v)}\npooled_hog_features: {len(pooled)} numbers {nums(pooled)}")]
def f_hand():
    feats, times = H.extract_one(str(photo), cfg, P); done["hand"] = np.concatenate([feats[f] for f in H.FAMILIES])
    return [text("Outputs of colour, lbp, glcm and hog")], [text("\n".join(f"{f:8s} {len(feats[f]):5d} numbers   {times[f] * 1000:7.1f} ms" for f in H.FAMILIES)
        + f"\n\nJoined together: {len(done['hand'])} numbers {nums(done['hand'])}")]
def f_backbone():
    from petvision.features import backbone
    try:
        vec, sec = backbone.extract([(str(photo), "", 0)])
    except Exception as e:
        raise Needs(f"the pretrained network download ({type(e).__name__})")
    done["backbone"] = vec[0]
    return [img(cv2.resize(full, (224, 224), interpolation=cv2.INTER_AREA), "photo resized to 224x224", 224)], \
        [bar(vec[0], f"{len(vec[0])} numbers produced by the network"), text(nums(vec[0]))]
def f_bovw():
    from petvision.features import bovw
    g = cv2.cvtColor(data.read_rgb(str(photo), 224), cv2.COLOR_RGB2GRAY)
    kp = cv2.SIFT_create().detect(g, None)
    drawn = cv2.drawKeypoints(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), kp, None, color=(60, 230, 90), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    d = bovw.descriptors(str(photo))
    out = [img(big(drawn, 448), f"{len(kp)} interesting points found by SIFT (Scale-Invariant Feature Transform)", 448),
           text(f"Each point is described by 128 numbers: table of shape {d.shape}")]
    if not (split and (C.FEATURES / "bovw_train.npy").exists()):
        return [img(g, "grey photo, 224x224", 224)], out, "First half ran here. Counting 'visual words' needs the TRAIN pictures (run in Colab).", "needs"
    k = np.load(C.FEATURES / "bovw_train.npy", mmap_mode="r").shape[1]
    print("   building the visual vocabulary from TRAIN pictures (a few minutes)...")
    vocab = bovw.build_vocabulary(bovw.extract_descriptors(split["train"])[0], k)
    done["bovw"] = bovw.encode([d], vocab, vocab.n_clusters)[0]
    out.append(bar(done["bovw"], f"share of this photo's points that match each of the {k} visual words"))
    return [img(g, "grey photo, 224x224", 224)], out, "The vocabulary is rebuilt from TRAIN with the same seed."
def f_sel():
    meta = C.load_json(C.RESULTS / "mrmr_k100_features.json")
    need(meta and "backbone" in done and "bovw" in done, "your saved mRMR choice and the backbone and visual-word numbers")
    allv = np.concatenate([done["hand"], done["backbone"], done["bovw"]])
    cols = [m["index"] for m in meta]
    return [text(f"All features of this photo joined: {len(allv)} numbers")], \
        [bar(allv[cols], f"the {len(cols)} numbers mRMR (minimum Redundancy Maximum Relevance) kept"),
         text("First ten kept:\n" + "\n".join(f"{m['name']:22s} = {allv[m['index']]:.3f}" for m in meta[:10]))]
def f_knn():
    chosen = C.load_json(C.RESULTS / "m1_chosen.json")
    ftr = C.FEATURES / "backbone_train.npy"
    need(chosen and ftr.exists() and split and "backbone" in done, "your saved TRAIN features, the dataset and the backbone numbers")
    k, metric = chosen["knn"]["backbone"]
    tr, ytr = np.load(ftr), np.load(C.FEATURES / "labels_train.npy")
    s = knn.Standardiser().fit(tr); a, q = s(tr), s(done["backbone"][None])
    nb = knn.neighbours(a, q, k, metric)[0]; dist = knn.distances(q, a[nb], metric)[0]
    pred = int(knn.vote(ytr[nb][None])[0]); done["knn"] = (pred, ytr[nb])
    shots = [img(data.read_rgb(split["train"][i][0], 192), f"neighbour {j + 1}: {classes[ytr[i]]}, distance {d:.3f}", 192)
             for j, (i, d) in enumerate(zip(nb, dist))]
    return [text(f"This photo's {tr.shape[1]} backbone numbers and {len(tr)} TRAIN pictures\nK = {k}, distance = {metric}")], \
        shots + [text(f"VOTE RESULT: {classes[pred]}")]
def f_metrics():
    need("knn" in done, "the K-NN prediction")
    pred, neigh = done["knn"]
    share = float((neigh == pred).mean())
    return [text(f"Predicted breed: {classes[pred]}\nBreeds of the neighbours: {[classes[i] for i in neigh]}")], \
        [text(f"metrics.accuracy(neighbours, prediction) = {metrics.accuracy(neigh, np.full(len(neigh), pred)):.2f}\n"
              f"That means {share:.0%} of the neighbours agree. Real accuracy needs many pictures with known breeds.")]
def f_plots():
    plots.C.FIGURES = OUT          # keep the demo figure out of results/
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    for a, im, t in zip(ax, (small, done["pre"], done["grey"]), ("resized", "preprocessed", "grey")):
        a.imshow(im, **({} if im.ndim == 3 else {"cmap": "gray"})); a.set_title(t); a.axis("off")
    plots.save(fig, "journey_example")
    png = "data:image/png;base64," + base64.b64encode((OUT / "journey_example.png").read_bytes()).decode()
    return [text("Numbers and pictures from the other files")], [{"img": png, "cap": "a figure drawn and saved by plots.save", "w": 680}]
def f_run_m2():
    return [text("Command:  python scripts/run_m2.py classify semantic instance")], \
        [text("Calls run() in classify.py, segment.py and instance.py.")], "The start button for Milestone 2.", "none"
def f_common():
    from petvision.deep import common as K
    x = K.cached((str(photo), "", 0), 224); y = K.to_model(x)
    return [img(x.permute(1, 2, 0).numpy(), "photo decoded and resized to 224x224", 224)], \
        [text(f"Tensor (the network's number grid): shape {tuple(y.shape)} = colours x height x width\n"
              f"values before: 0 to 255; after normalising: {y.min():.2f} to {y.max():.2f}")]
def f_classify():
    import torch
    from petvision.deep import classify as cl, common as K
    need(classes, "the breed names")
    cks = sorted(p for p in C.CACHE.glob("*.pt") if p.name.startswith(("compare_", "search_")))
    need(cks, "your trained classifiers in the cache folder")
    x = K.to_model(K.cached((str(photo), "", 0), 224))[None]
    out = []
    for ck in cks:
        tag, name = ck.stem.split("_", 1)
        m = cl.build(name, len(classes), pretrained=False)
        m.load_state_dict(torch.load(ck, map_location="cpu")["state"]); m.eval()
        with torch.inference_mode():
            p = m(x).softmax(1)[0]
        top = p.topk(min(3, len(classes)))
        out.append(text(f"{name} ({'after search' if tag == 'search' else 'compare run'})\n" +
                        "\n".join(f"  {classes[i]:28s} {v:6.1%}" for v, i in zip(top.values.tolist(), top.indices.tolist()))))
    return [img(data.read_rgb(str(photo), 224), "224x224 input", 224)], out
def f_segment():
    import torch
    from petvision.deep import segment, common as K
    ck = C.CACHE / "unet.pt"; need(ck.exists(), "your trained U-Net (cache/unet.pt)")
    m = segment.build(False); m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
    im = data.read_rgb(str(photo), 256)
    with torch.inference_mode():
        p = m(K.to_model(torch.from_numpy(im.copy()).permute(2, 0, 1))[None]).argmax(1)[0].numpy()
    colours = np.array([(60, 200, 90), (60, 60, 60), (250, 200, 40)], np.uint8)[p]
    return [img(im, "256x256 input", 256)], [img(colours, "green = pet, grey = background, yellow = border", 320),
        img((im * .55 + colours * .45).astype(np.uint8), "laid over the photo", 320),
        text(f"Share of pixels: pet {(p == 0).mean():.0%}, background {(p == 1).mean():.0%}, border {(p == 2).mean():.0%}")]
def f_instance():
    import torch
    from petvision.deep import instance
    cks = sorted(C.CACHE.glob("maskrcnn_*.pt")); need(cks, "your trained Mask R-CNN in the cache folder")
    runs = [(C.load_json(C.RESULTS / "trials" / f"{c.stem}.json") or {}).get("val_mask_AP", 0) for c in cks]
    ck = cks[int(np.argmax(runs))]
    m = instance.build(False); m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
    im = data.read_rgb(str(photo), 256).copy()
    with torch.inference_mode():
        o = m([torch.from_numpy(im).permute(2, 0, 1).float() / 255])[0]
    over, found = im.copy(), []
    for box, score, mask in zip(o["boxes"], o["scores"], o["masks"]):
        if score > 0.5:
            sel = mask[0].numpy() > 0.5
            over[sel] = (over[sel] * .5 + np.array((230, 60, 140)) * .5).astype(np.uint8)
            x0, y0, x1, y1 = [int(v) for v in box]; cv2.rectangle(over, (x0, y0), (x1, y1), (255, 255, 0), 2)
            found.append(f"pet, confidence {score:.1%}, box {[x0, y0, x1, y1]}, {int(sel.sum())} mask pixels")
    return [img(data.read_rgb(str(photo), 256), "256x256 input", 256)], [img(over, "box and outline", 384),
        text("\n".join(found) or "No pet found above 50% confidence.")]
def f_report():
    tables = sorted(p.name for p in C.RESULTS.glob("table_*.csv"))
    need(tables, "the saved result tables")
    return [text("results/ tables and figures, plus report/notes.md\n" + "\n".join(tables))], \
        [text("The two milestone report files.")], "It works on saved results, not on your photo.", "none"
def f_conftest():
    return [text("Run by pytest before the tests")], [text(f"Adds {ROOT / 'src'} to Python's search path.")], "Does not use the photo.", "none"
def f_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=ROOT, capture_output=True, text=True)
    return [text("Small random test pictures (not your photo)")], [text(r.stdout.strip()[-900:])], "Checks the calculations are correct.", "ran" if r.returncode == 0 else "needs"
def marker(where):
    return lambda: ([], [], f"Nothing goes in or out. It only tells Python that {where} is a package that can be imported.", "none")

S, F = "src/petvision/", "src/petvision/features/"
for path, fn in [("scripts/run_m1.py", f_run_m1), (S + "__init__.py", marker("petvision")), (S + "config.py", f_config),
    (S + "m1.py", f_m1), (S + "data.py", f_data), (S + "preprocess.py", f_pre), (F + "__init__.py", marker("features")),
    (F + "colour.py", f_colour), (F + "lbp.py", f_lbp), (F + "glcm.py", f_glcm), (F + "hog.py", f_hog), (F + "handcrafted.py", f_hand),
    (F + "backbone.py", f_backbone), (F + "bovw.py", f_bovw), (S + "selection.py", f_sel), (S + "knn.py", f_knn),
    (S + "metrics.py", f_metrics), (S + "plots.py", f_plots), ("scripts/run_m2.py", f_run_m2), (S + "deep/__init__.py", marker("deep")),
    (S + "deep/common.py", f_common), (S + "deep/classify.py", f_classify), (S + "deep/segment.py", f_segment),
    (S + "deep/instance.py", f_instance), ("scripts/make_report.py", f_report), ("tests/conftest.py", f_conftest), ("tests/test_core.py", f_tests)]:
    step(path, fn)

fmt = HtmlFormatter(nowrap=True)
DESC = {"scripts/run_m1.py": ["run_m1.py", "Starts Milestone 1"], "src/petvision/m1.py": ["m1.py", "The M1 manager: tries preprocessing and settings, builds features, runs every experiment below"], "src/petvision/features/colour.py": ["colour.py", "Colour averages and histograms"], "src/petvision/features/lbp.py": ["lbp.py", "LBP (Local Binary Pattern): fine texture"], "src/petvision/features/glcm.py": ["glcm.py", "GLCM (Grey-Level Co-occurrence Matrix): texture"], "src/petvision/features/hog.py": ["hog.py", "HOG (Histogram of Oriented Gradients): edge shape"], "src/petvision/data.py": ["data.py", "Loads pictures, fixes the TRAIN / VAL / TEST split"], "src/petvision/preprocess.py": ["preprocess.py", "Filters, contrast and brightness fixes"], "src/petvision/features/handcrafted.py": ["handcrafted.py", "Runs the four descriptors and times them"], "src/petvision/selection.py": ["selection.py", "mRMR: keeps useful, non-repeating features"], "src/petvision/knn.py": ["knn.py", "Votes among the K most similar TRAIN pictures"], "src/petvision/metrics.py": ["metrics.py", "Scores: accuracy, F1, overlap"], "src/petvision/features/backbone.py": ["backbone.py", "Features from a ready pretrained network"], "src/petvision/features/bovw.py": ["bovw.py", "Bag of Visual Words: counts local patterns"], "scripts/run_m2.py": ["run_m2.py", "Starts Milestone 2"], "src/petvision/deep/classify.py": ["classify.py", "Trains 3 breed classifiers, then searches settings"], "src/petvision/deep/segment.py": ["segment.py", "U-Net: labels every pixel"], "src/petvision/deep/instance.py": ["instance.py", "Mask R-CNN: finds and outlines each pet"], "src/petvision/deep/common.py": ["common.py", "Loading and timing tools for the networks"], "src/petvision/config.py": ["config.py", "Folders, random seed, timer, saving"], "src/petvision/plots.py": ["plots.py", "Draws the figures"], "src/petvision/__init__.py": ["petvision/__init__.py", "Marks the folder as a package"], "src/petvision/features/__init__.py": ["features/__init__.py", "Marks the folder as a package (empty)"], "src/petvision/deep/__init__.py": ["deep/__init__.py", "Marks the folder as a package (empty)"], "scripts/make_report.py": ["make_report.py", "Builds the two report files"], "tests/conftest.py": ["conftest.py", "Lets tests find the code"], "tests/test_core.py": ["test_core.py", "Tests parts of the code"]}
code = {}
for p, (name, desc) in DESC.items():
    t = (ROOT / p).read_text(encoding="utf-8")
    code[p] = {"name": name, "desc": desc, "lines": len(t.splitlines()), "raw": t,
               "html": highlight(t, PythonLexer(stripnl=False), fmt) if t.strip() else ""}
page = zlib.decompress(base64.b64decode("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")).decode()
safe = lambda o: json.dumps(o).replace("</", "<\\/")
page = page.replace("__CODE__", safe(code)).replace("__TRACE__", safe({"photo": uri(view), "files": T}))
dest = OUT / "CSE480_journey.html"; dest.write_text(page, encoding="utf-8")
print("\nSaved", dest)
