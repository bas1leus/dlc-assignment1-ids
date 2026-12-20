"""Build the self-contained Colab notebook (mirrors the reference 39-cell structure)."""
import nbformat as nbf
from pathlib import Path

SRC = Path(r'C:\Users\ExpertBook\Documents\Проект по умолчанию\A1_mlp_ids\src')

# --- read module sources, strip notebook-hostile path lines from data.py ---
data_src = (SRC / "data.py").read_text(encoding="utf-8")
for line in ["ROOT = Path(__file__).resolve().parents[1]\n",
             'RAW = ROOT / "data" / "raw"\n',
             'RES = ROOT / "results"\n']:
    data_src = data_src.replace(line, "")
data_src = data_src.replace('def load_cicids(data_dir: Path | None = None, benign_frac: float = 1.0, seed: int = 42)',
                            'def load_cicids(data_dir: Path, benign_frac: float = 1.0, seed: int = 42)')
data_src = data_src.replace('    raw = RAW if data_dir is None else Path(data_dir)',
                            '    raw = Path(data_dir)')

split_src = (SRC / "split.py").read_text(encoding="utf-8")
models_src = (SRC / "models.py").read_text(encoding="utf-8")
metrics_src = (SRC / "metrics.py").read_text(encoding="utf-8")

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t))
def code(t): cells.append(nbf.v4.new_code_cell(t))

md("""# Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017: PyTorch MLP vs classical baselines

**Course:** Deep Learning in Cybersecurity (AITU, 2026–2027) · **Student:** Arystan

Task: binary flow classification, **BENIGN (0) vs ATTACK (1)**; the original attack type is kept for
per-class analysis. Primary metric: **PR-AUC** (attacks are the minority class).

Structure: Part A (cleaning, leakage audit, group-aware split) → Part B (Logistic Regression,
HistGradientBoosting) → Part C (residual MLP, imbalance loss, early stopping, threshold) →
Part D (3 seeds, regime shift, error analysis).

*GenAI disclosure: parts of this code were drafted with an AI assistant and then reviewed, run and
verified. See README.*""")

code("""# ---------- dependencies + download CIC-IDS2017 (HuggingFace mirror, Parquet) ----------
import sys, subprocess
def need(mod):
    try: __import__(mod)
    except ImportError: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", mod])
for m in ["pandas","numpy","scikit-learn","torch","pyarrow","matplotlib","seaborn"]:
    need(m)

import urllib.request
from pathlib import Path
DATA_DIR = Path("cic_ids2017"); DATA_DIR.mkdir(exist_ok=True)
BASE = "https://huggingface.co/datasets/Ariasyah/cic-ids-2017/resolve/main/machine_learning"
FILES = ["Monday-WorkingHours.pcap_ISCX.csv.parquet","Tuesday-WorkingHours.pcap_ISCX.csv.parquet",
 "Wednesday-workingHours.pcap_ISCX.csv.parquet","Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet",
 "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.parquet","Friday-WorkingHours-Morning.pcap_ISCX.csv.parquet",
 "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet","Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet"]
for name in FILES:
    dest = DATA_DIR / name
    if not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(f"{BASE}/{name}", dest)
print("data ready:", len(list(DATA_DIR.glob('*.parquet'))), "files")""")

code("""# ---------- imports + config ----------
import os, time, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 120)
OUT = Path("results"); OUT.mkdir(exist_ok=True)

BLOCK_ROWS = 2000
SHIFT_CAPTURE = "Friday-WorkingHours-Afternoon-DDos"
SEEDS = [42, 1024, 2026]
MAX_FPR = 0.01
FAST = os.environ.get("FAST", "0") == "1"
TUNE_EPOCHS = 3 if FAST else 6
FINAL_EPOCHS = 4 if FAST else 25
print(f"torch {torch.__version__} | GPU {torch.cuda.is_available()}")""")

# module cells
code("# ---------- module: data ----------\n" + data_src)
code("# ---------- module: split ----------\n" + split_src)
code("# ---------- module: models ----------\n" + models_src)
code("# ---------- module: metrics ----------\n" + metrics_src)

md("## Part A.1 — Raw data audit\nShape, class counts, NaN / ±Inf, constant and near-constant columns, duplicates and *conflicting* duplicates.")

code("""raw = load_cicids(DATA_DIR)
q = quality_report(raw)
print("shape:", q["shape"])
print(f"NaN: {q['nan_total']} | +Inf: {q['posinf_total']} | -Inf: {q['neginf_total']}")
print("duplicates:", q["duplicate_rows"], "| conflicting-label rows:", q["conflicting_label_rows"])
print("constant:", q["constant_cols"])
print("near-constant (>=99.9% one value):", q["near_constant_cols"])
display(pd.DataFrame({"NaN": q["nan_by_col"], "Inf": q["inf_by_col"]}).fillna(0).astype(int))
display(q["negative_by_col"].rename("negative values (suspicious for counters)").to_frame())
cc = q["class_counts"].to_frame("rows"); cc["%"] = (cc.rows / cc.rows.sum() * 100).round(4)
display(cc)
display(pd.crosstab(raw["label"], raw["capture"]))
fig, ax = plt.subplots(figsize=(8, 4))
q["class_counts"].plot.barh(ax=ax, logx=True); ax.set_xlabel("rows (log scale)"); ax.set_title("Class counts (raw)")
plt.tight_layout(); plt.savefig(OUT / "class_counts.png", dpi=120); plt.show()""")

code("""df, clean_log = clean(raw)
print(clean_log)
del raw""")

md("## Part A.2 — Why a random row split leaks\nCIC-IDS2017 attacks arrive in bursts of near-identical flows; a random split puts near-twins in train and test. We split on contiguous *session blocks* instead.")

code("""df = add_blocks(df, BLOCK_ROWS)
shift_df = df[df.capture == SHIFT_CAPTURE].copy()   # regime-shift slice, never used for fit/tune/threshold
main = df[df.capture != SHIFT_CAPTURE].copy()
main["split"] = group_split(main, seed=42)
print("rows per split:", main.split.value_counts().to_dict(), "| shift slice:", len(shift_df))
print("blocks per split:", main.groupby("split")["block"].nunique().to_dict())""")

code("""# why not a strict chronological split? it drops whole attack types from val/test
chrono = chronological_split(main)
ct = pd.crosstab(main["label"], chrono).reindex(columns=["train","val","test"]).fillna(0)
display(ct[(ct == 0).any(axis=1)])
print("=> chronological cuts drop whole attack types from val/test, so we keep the stratified block split.")""")

md("### Zero-overlap proof and class-distribution shift")

code("""num_feats = feature_columns(main)
proof = overlap_proof(main, num_feats); display(proof)
assert proof["shared_group_keys"].sum() == 0 and proof["shared_exact_rows"].sum() == 0
proof.to_csv(OUT / "overlap_proof.csv", index=False)
shift_tab = class_shift_table(main); display(shift_tab)
shift_tab.to_csv(OUT / "split_class_distribution.csv")""")

md("### Leakage audit of features (decided on TRAIN only)")

code("""tr = main[main.split == "train"]
audit = leakage_audit(tr, num_feats, tr["y"].to_numpy())
display(audit.sort_values("single_feature_AUC", ascending=False))
audit.to_csv(OUT / "feature_audit.csv", index=False)
FEATS = audit.loc[audit.decision.str.startswith("keep"), "feature"].tolist()
FLAGGED = audit.loc[audit.decision == "keep (flagged)", "feature"].tolist()
print(f"kept {len(FEATS)}/{len(num_feats)} features; flagged shortcut candidates: {FLAGGED}")
display(high_correlation_pairs(tr.sample(min(len(tr), 200_000), random_state=0), FEATS).head(15))""")

code("""# leakage demo: random row split vs block-group split, same model & features
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
Xall = main[FEATS].to_numpy(np.float32); yall = main["y"].to_numpy()
i_tr, i_te = train_test_split(np.arange(len(main)), test_size=0.15, random_state=0, stratify=yall)
quick = lambda: HistGradientBoostingClassifier(max_iter=100, random_state=0)
ap_random = average_precision_score(yall[i_te], quick().fit(Xall[i_tr], yall[i_tr]).predict_proba(Xall[i_te])[:, 1])
gtr, gte = (main.split == "train").to_numpy(), (main.split == "test").to_numpy()
ap_group = average_precision_score(yall[gte], quick().fit(Xall[gtr], yall[gtr]).predict_proba(Xall[gte])[:, 1])
print(f"test PR-AUC  random-row split: {ap_random:.4f}  |  block-group split: {ap_group:.4f}")
del Xall""")

md("### Train-only preprocessing\nmedian imputation → signed log1p → RobustScaler, fitted on **Train only**.")

code("""pre = make_preprocessor("robust")
X, Y, LAB = {}, {}, {}
for s in ["train", "val", "test"]:
    part = main[main.split == s]; LAB[s] = part["label"]; Y[s] = part["y"].to_numpy()
X["train"] = pre.fit_transform(main.loc[main.split == "train", FEATS])
for s in ["val", "test"]:
    X[s] = pre.transform(main.loc[main.split == s, FEATS])
X["shift"] = pre.transform(shift_df[FEATS]); Y["shift"] = shift_df["y"].to_numpy(); LAB["shift"] = shift_df["label"]
print({k: v.shape for k, v in X.items()}, "| attack share:", {k: round(float(v.mean()), 4) for k, v in Y.items()})""")

md("## Part B — Classical baselines (tuned on Validation PR-AUC)")

code("""Cs = (0.1, 1.0) if FAST else (0.001, 0.01, 0.1, 1.0, 10.0)
lr_params, lr_grid = tune_logreg(X["train"], Y["train"], X["val"], Y["val"], Cs=Cs)
display(pd.DataFrame(lr_grid)); print("best LR:", lr_params)
grid = HGB_GRID[:2] if FAST else HGB_GRID
hgb_params, hgb_grid = tune_hgb(X["train"], Y["train"], X["val"], Y["val"], grid=grid)
display(pd.DataFrame(hgb_grid)); print("best HGB:", hgb_params)
pd.DataFrame(lr_grid).to_csv(OUT / "tuning_logreg.csv", index=False)
pd.DataFrame(hgb_grid).to_csv(OUT / "tuning_hgb.csv", index=False)""")

md("""## Part C — PyTorch MLP
**Architecture** (`FlowMLP`): `Linear(d→128)+GELU` → 2× pre-norm residual blocks
`[LayerNorm → Linear(128→256) → GELU → Dropout → Linear(256→128) → Dropout] + skip` → `LayerNorm → Linear(128→1)`.

**Justified choices:** *pre-LayerNorm residual* (normalises per sample, independent of the rare-attack
count in a batch; skips keep gradients healthy), *cosine-annealed AdamW*, *imbalance* via
`weighted_bce` with sqrt-damped `pos_weight` **or** focal loss — chosen on validation. *Early stopping*
on validation PR-AUC with checkpoint restoration.""")

code("""base = dict(max_epochs=TUNE_EPOCHS, patience=2 if FAST else 3, batch_size=4096)
search = [dict(lr=lr, weight_decay=wd, loss=loss) for lr in (1e-3, 3e-3) for wd in (1e-4, 1e-2) for loss in ("weighted_bce","focal")]
if FAST: search = search[:2]
tune_rows, best = [], None
for p in search:
    _, hist, t = train_mlp(X["train"], Y["train"], X["val"], Y["val"], dict(seed=42, **base, **p), verbose=False)
    ap = max(h["val_PR-AUC"] for h in hist)
    tune_rows.append({**p, "val_PR-AUC": round(ap, 6), "epochs": len(hist), "train_s": round(t, 1)})
    if best is None or ap > best[0]: best = (ap, p, hist)
mlp_params = best[1]
display(pd.DataFrame(tune_rows).sort_values("val_PR-AUC", ascending=False)); print("best MLP:", mlp_params)
pd.DataFrame(tune_rows).to_csv(OUT / "tuning_mlp.csv", index=False)""")

code("""h = pd.DataFrame(best[2])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
h.plot(x="epoch", y=["train_loss","val_loss"], ax=ax[0], marker="o"); ax[0].set_title("Learning curves (tuning run)")
h.plot(x="epoch", y="val_PR-AUC", ax=ax[1], marker="o", color="C2"); ax[1].set_title("Validation PR-AUC (early-stopping signal)")
plt.tight_layout(); plt.savefig(OUT / "mlp_learning_curves.png", dpi=120); plt.show()""")

md("### Operating threshold (Validation only)\nFor every model: among thresholds with validation FPR ≤ 1%, take the highest F1 (fallback: highest F1).")

code("""final = dict(max_epochs=FINAL_EPOCHS, patience=2 if FAST else 5, batch_size=4096)
mlp42, hist42, _ = train_mlp(X["train"], Y["train"], X["val"], Y["val"], dict(seed=42, **final, **mlp_params), verbose=False)
p_val = predict_mlp(mlp42, X["val"])
thr42, sweep = pick_threshold(Y["val"], p_val, MAX_FPR)
fig, ax = plt.subplots(figsize=(6, 3.6))
for c in ["precision","recall","fpr"]: ax.plot(sweep.threshold, sweep[c], label=c)
ax.axvline(0.5, c="grey", ls=":", label="naive 0.5"); ax.axvline(thr42, c="k", ls="--", label=f"chosen {thr42:.3f}")
ax.set_xlabel("threshold"); ax.legend(); ax.set_title("Validation threshold sweep (MLP, seed 42)")
plt.tight_layout(); plt.savefig(OUT / "threshold_sweep.png", dpi=120); plt.show()
print("val metrics @0.5 :", {k: round(v,4) for k,v in binary_metrics(Y["val"], p_val, 0.5).items() if isinstance(v, float)})
print(f"val metrics @{thr42:.3f}:", {k: round(v,4) for k,v in binary_metrics(Y["val"], p_val, thr42).items() if isinstance(v, float)})

# final-run learning curves (seed 42)
hf = pd.DataFrame(hist42)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
hf.plot(x="epoch", y=["train_loss","val_loss"], ax=ax[0], marker="o"); ax[0].set_title("Final MLP (seed 42): loss")
hf.plot(x="epoch", y="val_PR-AUC", ax=ax[1], marker="o", color="C2"); ax[1].set_title("Final MLP: validation PR-AUC")
be = int(hf.loc[hf["val_PR-AUC"].idxmax(), "epoch"]); [a.axvline(be, ls="--", c="grey") for a in ax]
plt.tight_layout(); plt.savefig(OUT / "mlp_learning_curves_final.png", dpi=120); plt.show()
print("restored checkpoint from epoch", be)""")

md("## Part D.1 — Multi-seed benchmark on the held-out Test set")

code("""def fit_predict(name, seed):
    if name == "LogReg":
        m = make_logreg(lr_params, seed); t0=time.perf_counter(); m.fit(X["train"], Y["train"]); tt=time.perf_counter()-t0
        pred = lambda A: m.predict_proba(A)[:, 1]; params = np.nan
    elif name == "HGB":
        m = make_hgb(hgb_params, seed); t0=time.perf_counter(); m.fit(X["train"], Y["train"]); tt=time.perf_counter()-t0
        pred = lambda A: m.predict_proba(A)[:, 1]; params = np.nan
    else:
        m, _, tt = train_mlp(X["train"], Y["train"], X["val"], Y["val"], dict(seed=seed, **final, **mlp_params), verbose=False)
        pred = lambda A: predict_mlp(m, A); params = n_params(m)
    return m, pred, tt, params

runs, store = [], {}
for seed in SEEDS:
    for name in ["LogReg","HGB","MLP"]:
        m, pred, tt, params = fit_predict(name, seed)
        P = {s: pred(X[s]) for s in ["val","test","shift"]}
        thr, _ = pick_threshold(Y["val"], P["val"], MAX_FPR)
        res = binary_metrics(Y["test"], P["test"], thr)
        runs.append({"model": name, "seed": seed, **{k: res[k] for k in ["PR-AUC","Precision","Recall","Macro F1","Weighted F1","FPR"]},
                     "Threshold": thr, "Train time (s)": round(tt,1), "Infer ms/1k": round(inference_ms_per_1000(pred, X["test"]),1), "Params": params})
        store[(name, seed)] = dict(model=m, pred=pred, P=P, thr=thr)
runs = pd.DataFrame(runs); runs.to_csv(OUT / "runs_per_seed.csv", index=False)
table = mean_std_table(runs); display(table); table.to_csv(OUT / "benchmark_mean_std.csv")
print(table.to_markdown())""")

md("## Part D.2 — Regime-shift stress test\n1. unseen `Friday-Afternoon-DDos` capture; 2. rate/timing features rescaled (×0.5, ×2) + 5% multiplicative noise.")

code("""rate_cols = [c for c in FEATS if any(k in c for k in ("/s","IAT","Duration","Active","Idle"))]
rng = np.random.default_rng(0)
test_raw = main.loc[main.split == "test", FEATS]
def perturbed(factor):
    Z = test_raw.copy(); Z[rate_cols] = Z[rate_cols] * factor
    Z = Z * rng.lognormal(0, 0.05, size=Z.shape)
    return pre.transform(Z).astype(np.float32)
X_pert = {f"rate x{f}": perturbed(f) for f in (0.5, 2.0)}

rows = []
for (name, seed), st in store.items():
    base_m = binary_metrics(Y["test"], st["P"]["test"], st["thr"])
    for slice_name, Xs, ys in [("clean test", None, Y["test"]), ("unseen DDoS", "shift", Y["shift"])] + [(k, v, Y["test"]) for k, v in X_pert.items()]:
        p = st["P"]["test"] if Xs is None else (st["P"]["shift"] if isinstance(Xs, str) else st["pred"](Xs))
        r = binary_metrics(ys, p, st["thr"])
        rows.append({"model": name, "seed": seed, "slice": slice_name, "PR-AUC": r["PR-AUC"], "Recall": r["Recall"], "FPR": r["FPR"], "Macro F1": r["Macro F1"], "dPR-AUC": r["PR-AUC"] - base_m["PR-AUC"]})
shift_res = pd.DataFrame(rows)
shift_tbl = shift_res.groupby(["slice","model"])[["PR-AUC","Recall","FPR","Macro F1","dPR-AUC"]].agg(["mean","std"]).round(4)
display(shift_tbl); shift_tbl.to_csv(OUT / "shift_results.csv")""")

md("## Part D.3 — Error analysis (seed 42 models)")

code("""fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, name in zip(axes, ["LogReg","HGB","MLP"]):
    st = store[(name, 42)]
    cm = confusion_matrix(Y["test"], (st["P"]["test"] >= st["thr"]).astype(int), labels=[0,1])
    ConfusionMatrixDisplay(cm, display_labels=["BENIGN","ATTACK"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"{name} (thr={st['thr']:.3f})")
plt.tight_layout(); plt.savefig(OUT / "confusion_matrices.png", dpi=120); plt.show()

per_class = pd.concat({n: per_attack_recall(LAB["test"], store[(n,42)]["P"]["test"], store[(n,42)]["thr"]) for n in ["LogReg","HGB","MLP"]}, axis=1)
per_class["support"] = LAB["test"].value_counts()
display(per_class.sort_values("support")); per_class.to_csv(OUT / "per_class_detection.csv")""")

code("""# helper: how an error case looks vs the TRAIN distribution (scaled space)
Xtr_df = pd.DataFrame(X["train"], columns=FEATS)
ben_med = Xtr_df[Y["train"] == 0].median(); att_med = Xtr_df[Y["train"] == 1].median()
def profile(rows_idx, top=8):
    Z = pd.DataFrame(X["test"][rows_idx], columns=FEATS).median()
    d = pd.DataFrame({"case": Z, "benign_median": ben_med, "attack_median": att_med})
    d["dist_to_benign"] = (d.case - d.benign_median).abs(); d["dist_to_attack"] = (d.case - d.attack_median).abs()
    return d.sort_values("dist_to_benign", ascending=False).head(top).round(3)

pm, ph = store[("MLP", 42)], store[("HGB", 42)]
pred_m = pm["P"]["test"] >= pm["thr"]; pred_h = ph["P"]["test"] >= ph["thr"]
lab = LAB["test"].to_numpy()""")

md("### Case 1 — Rare / low-support attacks missed as BENIGN")

code("""support = pd.Series(lab).value_counts()
rare = [c for c in support.index if c != "BENIGN" and support[c] < 0.01 * (Y["test"] == 1).sum()]
for c in rare:
    idx = np.where((lab == c) & ~pred_m)[0]
    print(f"{c}: support {support[c]}, MLP missed {len(idx)}, HGB missed {int(((lab == c) & ~pred_h).sum())}")
    if len(idx): display(profile(idx))""")

md("### Case 2 — Benign flows that cause false alarms (highest-scoring benign flows)")

code("""fp_idx = np.where((Y["test"] == 0) & pred_m)[0]
top_fp = fp_idx[np.argsort(-pm["P"]["test"][fp_idx])][:200]
print(f"MLP false positives: {len(fp_idx)}  (HGB: {int(((Y['test'] == 0) & pred_h).sum())}); profiling top {len(top_fp)}")
if len(top_fp): display(profile(top_fp))""")

md("### Case 3 — MLP and HGB disagree")

code("""dis = pd.DataFrame({"label": lab, "mlp": pred_m, "hgb": pred_h})
dis = dis[dis.mlp != dis.hgb]
dis["who_right"] = np.where(dis.mlp == (dis.label != "BENIGN"), "MLP right", "HGB right")
display(pd.crosstab(dis.label, dis.who_right))
for who in ["MLP right", "HGB right"]:
    idx = dis.index[dis.who_right == who].to_numpy()[:300]
    if len(idx): print(who); display(profile(idx))""")

md("### Optional ablation — drop flagged shortcut features")

code("""if FLAGGED:
    keep_idx = [i for i, f in enumerate(FEATS) if f not in FLAGGED]
    m = make_hgb(hgb_params, 42).fit(X["train"][:, keep_idx], Y["train"])
    print("HGB test PR-AUC without flagged features:", round(average_precision_score(Y["test"], m.predict_proba(X["test"][:, keep_idx])[:, 1]), 4))
else:
    print("no flagged features")""")

code("""json.dump({"lr_params": lr_params, "hgb_params": hgb_params, "mlp_params": mlp_params,
            "features": FEATS, "flagged": FLAGGED, "clean_log": clean_log,
            "config": dict(BLOCK_ROWS=BLOCK_ROWS, SHIFT_CAPTURE=SHIFT_CAPTURE, SEEDS=SEEDS, MAX_FPR=MAX_FPR, FAST=FAST)},
           open(OUT / "run_config.json", "w"), indent=2, default=str)
print("saved everything to", OUT.resolve())""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}

out = Path(r'C:\Users\ExpertBook\Documents\Проект по умолчанию\A1_mlp_ids\Assignment1.ipynb')
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote", out, "| cells:", len(cells))
