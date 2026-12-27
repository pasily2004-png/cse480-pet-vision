"""Build report/milestone1.pdf and report/milestone2.pdf from the saved results.

Numbers, tables and figures come only from results/. Your own interpretation goes in report/notes.md.
"""
import re, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd, timm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Image, Spacer, PageBreak, KeepTogether
from reportlab.lib.utils import ImageReader
from xml.sax.saxutils import escape
from petvision import config as C, plots

S = getSampleStyleSheet()
W = landscape(A4)[0] - 72
NOTES_FILE = C.ROOT / "report" / "notes.md"
NOTES = {}
if NOTES_FILE.exists():
    for block in re.split(r"^## ", NOTES_FILE.read_text(), flags=re.M)[1:]:
        key, _, body = block.partition("\n"); NOTES[key.strip()] = body.strip()
MISSING = []

def P(t, style="BodyText"): return Paragraph(t, S[style])
def H(t, lvl=1): return P(t, f"Heading{lvl}")

def note(key):
    if NOTES.get(key):
        return P(escape(NOTES[key]).replace("\n\n", "<br/><br/>"))
    MISSING.append(key)
    return P(f'<font color="red">[TEAM TO WRITE: add section "## {key}" in report/notes.md]</font>')

def csv(name): return pd.read_csv(C.RESULTS / f"{name}.csv")

def tab(df, cols=None, chunk=10):
    """Wide tables are split, repeating the first column."""
    df = df[cols] if cols else df
    out, rest = [], list(df.columns[1:])
    while rest:
        part = [df.columns[0]] + rest[:chunk - 1]; rest = rest[chunk - 1:]
        fmt = lambda v: "-" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) else str(v))
        cell = S["BodyText"].clone("c", fontSize=6.5, leading=8)
        data = [[Paragraph(escape(c.replace("_", " ")), cell) for c in part]]
        data += [[Paragraph(escape(fmt(v)), cell) for v in r] for r in df[part].itertuples(index=False)]
        first = 140
        t = Table(data, colWidths=[first] + [min(80, (W - first) / max(1, len(part) - 1))] * (len(part) - 1), repeatRows=1)
        t.setStyle([("GRID", (0, 0), (-1, -1), .3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f2")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP")])
        out += [t, Spacer(1, 8)]
    return out

def fig(name, h=420):
    p = C.FIGURES / f"{name}.png"
    if not p.exists():
        return []
    iw, ih = ImageReader(str(p)).getSize(); k = min(W / iw, min(h, 400) / ih)
    return [KeepTogether([Image(str(p), iw * k, ih * k), P(f"<i>Figure: {name.replace('_', ' ')}</i>")])]

def params(m): return sum(p.numel() for p in m.parameters())

def data_section():
    d = C.load_json(C.RESULTS / "data.json"); n = d["sizes"]
    return d, [H("2. Data and splits"), P(
        f"Oxford-IIIT Pet, {len(d['classes'])} classes. TRAIN {n['train']}, VAL {n['val']}, TEST {n['test']} images. "
        f"The official trainval set is split 80/20, stratified by breed, with seed {d['seed']}; TEST is the official test set. "
        "The indices are saved in splits/*.txt and reused by every experiment. Scaling, vocabularies, mRMR and "
        "classifiers are fitted on TRAIN only; choices are made on VAL.")]

def build(name, story):
    if C.SMOKE:
        story.insert(0, P('<font color="red" size="16">SMOKE TEST ON SYNTHETIC DATA. THESE ARE NOT RESULTS.</font>'))
    out = C.OUT / "report" / f"{name}.pdf"; out.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(out), pagesize=landscape(A4), leftMargin=36, rightMargin=36).build(story)
    print("wrote", out)

def milestone1():
    d, data_sec = data_section()
    st = C.load_json(C.RESULTS / "m1_settings.json"); ch = C.load_json(C.RESULTS / "m1_chosen.json")
    t11, t12, t13, t14, t15 = (csv(n) for n in ("table_1_1_preprocessing", "table_1_2_feature_sets",
                                                "table_1_3_knn_grid", "table_1_4_mrmr", "table_1_5_cost"))
    best = t12.sort_values("KNN_VAL_acc", ascending=False, kind="stable").iloc[0]
    base = t11.iloc[0]; top = t11.sort_values("VAL_acc_1NN", ascending=False, kind="stable").iloc[0]
    story = [H("CSE480 Machine Vision - Milestone 1", 1), H("1. Summary"),
             P(f"Best feature set by VAL: <b>{best.feature_set}</b> (K={best.K}, {best.distance}), "
               f"VAL accuracy {best.KNN_VAL_acc:.4f}, TEST accuracy {best.KNN_TEST_acc:.4f}, "
               f"TEST macro-F1 {best.KNN_TEST_F1:.4f}."),
             *tab(t12, ["feature_set", "features", "KNN_VAL_acc", "KNN_TEST_acc", "KNN_TEST_F1"]),
             note("m1-summary"), PageBreak(), *data_sec, H("3. Methods"),
             P(f"Chosen preprocessing: {st['preprocessing']}. Order: filter, contrast (on HSV value), normalisation."),
             P(f"Chosen descriptor settings: {st['descriptors']}. Colour, LBP, GLCM and HOG are implemented in "
               "src/petvision/features. Colour statistics are mean, standard deviation, skewness and excess kurtosis."),
             P(f"Backbone: {st['backbone']}, frozen, one class-token vector per image. BoVW: OpenCV SIFT on 224x224, "
               "mini-batch k-means on at most 200 TRAIN descriptors per image, L1-normalised histogram."),
             P("Feature dictionary (features/feature_dictionary.json) schema: columns_of (string) and features (list of "
               "objects with index, name, method, computed, preprocessing, resolution)."),
             P(f"Selection: {ch['mrmr']}. Classifiers: NumPy 1-NN and K-NN, TRAIN standardisation, ties broken by the "
               "nearest tied neighbour. 1-NN and K-NN preprocessing and descriptor settings were chosen with 1-NN VAL accuracy."),
             note("m1-methods")]
    bb = timm.create_model(st["backbone"], pretrained=False, num_classes=0)
    plots.block_diagram([("input 3x224x224", "io"), ("16x16 patch embedding -> 196 tokens of 384", "frozen"),
                         ("+ class token and position embeddings -> 197x384", "frozen"),
                         ("12 transformer encoder blocks (6 heads)", "frozen"), ("LayerNorm", "frozen"),
                         ("output: class token, 384 values (no head)", "io")],
                        "arch_backbone", f"DeiT-S, {params(bb):,} parameters")
    story += [H("4. Network architecture"), P(f"DeiT-S: input 3x224x224, output 384. {params(bb):,} parameters, all "
              "ImageNet-pretrained and frozen; none fine-tuned or new; classification head removed."),
              *fig("arch_backbone", 380), H("5. Protocol"),
              P(f"Seed {d['seed']}. Hardware: {d['hardware']}. TEST is evaluated once for each chosen setting "
                "(1-NN and the chosen K-NN per feature set, and each mRMR k as required by Table 1.4)."),
              H("6. Results"), H("Table 1.1 Preprocessing", 2), *tab(t11),
              P(f"Baseline VAL accuracy {base.VAL_acc_1NN:.4f}; highest row: {top.change} at {top.VAL_acc_1NN:.4f} "
                f"({100 * (top.VAL_acc_1NN - base.VAL_acc_1NN):+.2f} points)."), note("1.1"),
              *fig("preprocessing_1nn", 300), *fig("preprocessing_examples_1"), *fig("preprocessing_examples_2"),
              *fig("preprocessing_examples_3"),
              H("Descriptor and vocabulary settings", 2), *tab(csv("table_1_1b_descriptor_settings")),
              *tab(csv("table_1_1c_vocabulary")), note("1.1b"), *fig("descriptor_examples"), *fig("visualisations"),
              H("Table 1.2 Feature sets", 2), *tab(t12, chunk=9), note("1.2")]
    for f in t12.feature_set:
        story += fig(f"confusion_knn_{f}", 440)
    story += [H("Table 1.3 K-NN grid", 2), *tab(t13), note("1.3"), *fig("val_vs_K_euclidean", 300),
              *fig("val_vs_K_cosine", 300), H("Table 1.4 mRMR", 2), *tab(t14)]
    for k in t14.k:
        names = [f["name"] for f in C.load_json(C.RESULTS / f"mrmr_k{k}_features.json")]
        story.append(P(f"<b>k={k}, in selection order:</b> {', '.join(names)}"))
    story += [note("1.4"), *fig("val_vs_k_mrmr", 300), H("Table 1.5 Cost", 2), *tab(t15), note("1.5"),
              H("7. Discussion"), note("m1-discussion"), H("8. Individual contributions"), note("m1-contributions")]
    build("milestone1", story)

def cost_figure():
    """Every configuration of both milestones, compared on VAL (TEST is reserved for final results)."""
    import matplotlib.pyplot as plt
    t12, t13, t14 = csv("table_1_2_feature_sets"), csv("table_1_3_knn_grid"), csv("table_1_4_mrmr")
    val = {f"{r.feature_set} K={r.K}": r.VAL_acc for r in t13.itertuples()
           if r.distance == t12.set_index("feature_set").distance[r.feature_set]}
    val.update({f"{f} K=1": v for f, v in zip(t12.feature_set, t12["1NN_VAL_acc"])})
    val.update({f"mRMR k={k}": v for k, v in zip(t14.k, t14.VAL_acc)})
    pts = [("K-NN", c, e + q, val[c]) for c, e, q in zip(*(csv("table_1_5_cost")[n] for n in
           ("configuration", "extract_s_per_image", "predict_s_per_image")))]
    best = csv("table_2_4_search").model.iloc[0]
    for f in sorted((C.RESULTS / "trials").glob("*.json")):
        r = C.load_json(f)
        if f.name.startswith(("compare_", "search_")):
            stage = f.name.split("_")[0]
            fin = C.load_json(C.RESULTS / f"final_compare_{r['model']}.json")
            pts.append((r["model"], f"{stage} {f.stem}", fin["infer_s"], r["val_acc"]))
    fig_, ax = plt.subplots(1, 3, figsize=(14, 4.5), gridspec_kw={"width_ratios": [3, 1, 1]})
    for g in dict.fromkeys(p[0] for p in pts):
        sel = [p for p in pts if p[0] == g]
        ax[0].scatter([p[2] for p in sel], [p[3] for p in sel], label=g, s=18, alpha=.7)
    ax[0].set_xscale("log"); ax[0].set_xlabel("inference seconds per image"); ax[0].set_ylabel("VAL accuracy")
    ax[0].set_title(f"Classification, every configuration (search model: {best})"); ax[0].legend(fontsize=7)
    for a_, table_, col, title in ((ax[1], "table_2_2_semantic", "VAL_mIoU", "U-Net settings"),
                                   (ax[2], "table_2_3_instance", "VAL_mask_AP", "Mask R-CNN settings")):
        t = csv(table_)
        a_.scatter(t.train_s, t[col]); a_.set_xlabel("training seconds"); a_.set_ylabel(col); a_.set_title(title)
        for r in t.itertuples():
            a_.annotate(f"lr={r.lr}", (r.train_s, getattr(r, col)), fontsize=7)
    plots.save(fig_, "accuracy_vs_cost")
    pd.DataFrame(pts, columns=["group", "configuration", "infer_s_per_image", "VAL_acc"]).to_csv(
        C.RESULTS / "accuracy_vs_cost.csv", index=False)

def milestone2():
    d, data_sec = data_section()
    t21, t22, t23, t24 = (csv(n) for n in ("table_2_1_classifiers", "table_2_2_semantic",
                                           "table_2_3_instance", "table_2_4_search"))
    u = C.load_json(C.RESULTS / "final_unet.json"); m = C.load_json(C.RESULTS / "final_maskrcnn.json")
    tuned = t24[t24.chosen].iloc[0]
    cost_figure()
    train_h = (t21.get("train_s_all_trials", pd.Series()).sum() + t22.train_s.sum() + t23.train_s.sum() + t24.train_s.sum()) / 3600
    story = [H("CSE480 Machine Vision - Milestone 2", 1), H("1. Summary"),
             P(f"Tuned {tuned.model}: TEST accuracy {tuned.TEST_acc_once:.4f}, macro-F1 {tuned.TEST_F1_once:.4f}. "
               f"U-Net TEST mIoU {u['TEST']['mIoU']:.4f}. Mask R-CNN TEST mask AP {m['TEST']['mask_AP']:.4f} "
               f"(AP50 {m['TEST']['mask_AP50']:.4f}). Pet IoU on TEST: Mask R-CNN {m['pet_IoU_maskrcnn']:.4f}, "
               f"U-Net {m['pet_IoU_unet']:.4f}."), *tab(t21, ["model", "VAL_acc", "TEST_acc", "TEST_F1"]),
             note("m2-summary"), PageBreak(), *data_sec, H("3. Methods"),
             P("Classifiers: AdamW, cross-entropy, cosine schedule, at most 15 epochs, early stopping on VAL accuracy "
               "(patience 4), augmentation level 2 (random resized crop, flip, colour jitter), the same 5 trials each. "
               "The best one on VAL gets a 30-trial random search."),
             P("Semantic: U-Net, ResNet-34 encoder, pixel cross-entropy at 256x256. Instance: COCO Mask R-CNN, SGD, "
               "multi-task loss. The instance mask is the trimap pet class; border pixels are not merged, so both "
               "models share one pet definition. IoU comparison uses detections with score above 0.5."),
             note("m2-methods"), H("4. Network architectures")]
    for n in ("resnet50", "swin_tiny", "convnext_tiny", "unet", "maskrcnn"):
        story += fig(f"arch_{n}", 420)
    story += [P(f"U-Net: input 3x256x256, output 3x256x256, {u['params']:,} parameters. Mask R-CNN: input 3x256x256, "
                f"output boxes, scores and masks, {m['params']:,} parameters."),
              H("5. Protocol"), P(f"Seed {d['seed']}. Hardware: {d['hardware']}. Recorded training time over all trials: "
                                  f"{train_h:.2f} hours. TEST is evaluated once per chosen model."),
              H("6. Results"), H("Table 2.1 Classifiers", 2), *tab(t21, chunk=9), note("2.1")]
    for n in ("resnet50", "swin_tiny", "convnext_tiny"):
        story += fig(f"curve_loss_{n}", 250) + fig(f"curve_acc_{n}", 250) + fig(f"confusion_compare_{n}", 440)
    story += [H("Table 2.2 Semantic segmentation", 2), *tab(t22, chunk=9), note("2.2"), *fig("curve_loss_unet", 260),
              *fig("curve_miou_unet", 260), *fig("predictions_semantic"),
              H("Table 2.3 Instance segmentation", 2), *tab(t23, chunk=9), note("2.3"), *fig("curve_loss_maskrcnn", 260),
              *fig("curve_ap_maskrcnn", 260), *fig("predictions_instance_vs_semantic"),
              H("Table 2.4 Hyper-parameter search", 2), *tab(t24, chunk=10), note("2.4"),
              *fig("search_hyperparameters"), *fig("curve_loss_tuned", 260)]
    for p in sorted(C.FIGURES.glob("confusion_search_*.png")):
        story += fig(p.stem, 440)
    story += [H("Accuracy versus cost", 2), *fig("accuracy_vs_cost"), note("accuracy-cost"),
              H("7. Discussion and limitations"), P("The pretrained classifiers start from ImageNet weights, and "
              "ImageNet contains many cat and dog breeds, so their accuracy overstates what would be expected for "
              "categories unseen in pretraining."), note("m2-discussion"),
              H("8. Individual contributions"), note("m2-contributions")]
    build("milestone2", story)

if __name__ == "__main__":
    if (C.RESULTS / "table_1_5_cost.csv").exists():
        milestone1()
    if all((C.RESULTS / f"table_2_{n}.csv").exists() for n in ("1_classifiers", "2_semantic", "3_instance", "4_search")):
        milestone2()
    if MISSING:
        print("Still to write in report/notes.md:", ", ".join(MISSING))
