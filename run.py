"""End-to-end Assignment 1 pipeline (block-split, log1p, residual MLP, focal/weighted BCE).

Usage:
    python run.py              # full run
    FAST=1 python run.py       # small grids/epochs for a smoke test
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import src.data as D
import src.metrics as M
import src.models as MD
import src.split as S

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# ----------------- config (everything that changes results) -----------------
FAST = os.environ.get("FAST", "0") == "1"
BLOCK_ROWS = 2000
SHIFT_CAPTURE = D.SHIFT_CAPTURE
SEEDS = [42, 1024, 2026]
MAX_FPR = 0.01
TUNE_EPOCHS = 3 if FAST else 6
FINAL_EPOCHS = 4 if FAST else 25


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    # ---------- Part A.1: raw audit ----------
    log("loading data")
    raw = D.load_cicids()
    q = D.quality_report(raw)
    print("shape:", q["shape"], "| NaN:", q["nan_total"], "| +Inf:", q["posinf_total"],
          "| -Inf:", q["neginf_total"])
    print("duplicates:", q["duplicate_rows"], "| conflicting:", q["conflicting_label_rows"])
    print("constant:", q["constant_cols"])
    print("near-constant:", q["near_constant_cols"])
    q["class_counts"].to_csv(OUT / "class_counts.csv")

    # ---------- clean ----------
    df, clean_log = D.clean(raw)
    print("clean:", clean_log)
    del raw

    # ---------- Part A.2: blocks + split ----------
    df = S.add_blocks(df, BLOCK_ROWS)
    shift_df = df[df.capture == SHIFT_CAPTURE].copy()          # regime-shift slice
    main = df[df.capture != SHIFT_CAPTURE].copy()
    main["split"] = S.group_split(main, seed=42)
    print("rows per split:", main.split.value_counts().to_dict(), "| shift:", len(shift_df))
    print("blocks per split:", main.groupby("split")["block"].nunique().to_dict())

    num_feats = D.feature_columns(main)
    proof = S.overlap_proof(main, num_feats)
    print(proof.to_string())
    assert proof["shared_group_keys"].sum() == 0 and proof["shared_exact_rows"].sum() == 0
    proof.to_csv(OUT / "overlap_proof.csv", index=False)

    shift_tab = S.class_shift_table(main)
    shift_tab.to_csv(OUT / "split_class_distribution.csv")

    # ---------- feature leakage audit (on TRAIN only) ----------
    tr = main[main.split == "train"]
    audit = D.leakage_audit(tr, num_feats, tr["y"].to_numpy())
    audit.to_csv(OUT / "feature_audit.csv", index=False)
    FEATS = audit.loc[audit.decision.str.startswith("keep"), "feature"].tolist()
    FLAGGED = audit.loc[audit.decision == "keep (flagged)", "feature"].tolist()
    print(f"kept {len(FEATS)}/{len(num_feats)} features; flagged: {FLAGGED}")

    # ---------- train-only preprocessing (median -> signed log1p -> RobustScaler) ----------
    pre = S.make_preprocessor("robust")
    X, Y, LAB = {}, {}, {}
    for s in ["train", "val", "test"]:
        part = main[main.split == s]
        LAB[s] = part["label"]
        Y[s] = part["y"].to_numpy()
    X["train"] = pre.fit_transform(main.loc[main.split == "train", FEATS])
    for s in ["val", "test"]:
        X[s] = pre.transform(main.loc[main.split == s, FEATS])
    X["shift"] = pre.transform(shift_df[FEATS])
    Y["shift"] = shift_df["y"].to_numpy()
    LAB["shift"] = shift_df["label"]
    print({k: v.shape for k, v in X.items()}, "| attack share:",
          {k: round(float(v.mean()), 4) for k, v in Y.items()})

    # ---------- Part B: baselines ----------
    log("tuning LogReg")
    lr_params, lr_grid = MD.tune_logreg(X["train"], Y["train"], X["val"], Y["val"],
                                        Cs=(0.1, 1.0) if FAST else (0.001, 0.01, 0.1, 1.0, 10.0))
    print("best LR:", lr_params)
    log("tuning HGB")
    grid = MD.HGB_GRID[:2] if FAST else MD.HGB_GRID
    hgb_params, hgb_grid = MD.tune_hgb(X["train"], Y["train"], X["val"], Y["val"], grid=grid)
    print("best HGB:", hgb_params)
    pd.DataFrame(lr_grid).to_csv(OUT / "tuning_logreg.csv", index=False)
    pd.DataFrame(hgb_grid).to_csv(OUT / "tuning_hgb.csv", index=False)

    # ---------- Part C: MLP tuning ----------
    log("tuning MLP")
    base = dict(max_epochs=TUNE_EPOCHS, patience=2 if FAST else 3, batch_size=4096)
    search = [dict(lr=lr, weight_decay=wd, loss=loss)
              for lr in (1e-3, 3e-3) for wd in (1e-4, 1e-2) for loss in ("weighted_bce", "focal")]
    if FAST:
        search = search[:2]
    tune_rows, best = [], None
    for p in search:
        cfg = dict(seed=42, **base, **p)
        _, hist, t = MD.train_mlp(X["train"], Y["train"], X["val"], Y["val"], cfg, verbose=False)
        ap = max(h["val_PR-AUC"] for h in hist)
        tune_rows.append({**p, "val_PR-AUC": round(ap, 6), "epochs": len(hist), "train_s": round(t, 1)})
        log("MLP tune", tune_rows[-1])
        if best is None or ap > best[0]:
            best = (ap, p)
    mlp_params = best[1]
    print("best MLP:", mlp_params)
    pd.DataFrame(tune_rows).sort_values("val_PR-AUC", ascending=False).to_csv(OUT / "tuning_mlp.csv", index=False)

    # ---------- Part D.1: multi-seed benchmark ----------
    final = dict(max_epochs=FINAL_EPOCHS, patience=2 if FAST else 5, batch_size=4096)
    runs, store = [], {}
    for seed in SEEDS:
        for name in ["LogReg", "HGB", "MLP"]:
            if name == "LogReg":
                m = MD.make_logreg(lr_params, seed)
                t0 = time.perf_counter(); m.fit(X["train"], Y["train"]); tt = time.perf_counter() - t0
                pred = lambda A, m=m: m.predict_proba(A)[:, 1]
                params = np.nan
            elif name == "HGB":
                m = MD.make_hgb(hgb_params, seed)
                t0 = time.perf_counter(); m.fit(X["train"], Y["train"]); tt = time.perf_counter() - t0
                pred = lambda A, m=m: m.predict_proba(A)[:, 1]
                params = np.nan
            else:
                cfg = dict(seed=seed, **final, **mlp_params)
                m, _, tt = MD.train_mlp(X["train"], Y["train"], X["val"], Y["val"], cfg, verbose=False)
                pred = lambda A, m=m: MD.predict_mlp(m, A)
                params = MD.n_params(m)
            P = {s: pred(X[s]) for s in ["val", "test", "shift"]}
            thr, _ = M.pick_threshold(Y["val"], P["val"], MAX_FPR)
            res = M.binary_metrics(Y["test"], P["test"], thr)
            runs.append({"model": name, "seed": seed,
                         **{k: res[k] for k in ["PR-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR"]},
                         "Threshold": thr, "Train time (s)": round(tt, 1),
                         "Infer ms/1k": round(M.inference_ms_per_1000(pred, X["test"]), 1),
                         "Params": params})
            store[(name, seed)] = dict(model=m, pred=pred, P=P, thr=thr)
            log(f"{name:6s} seed {seed}: test PR-AUC {res['PR-AUC']:.4f}  F1m {res['Macro F1']:.4f}  FPR {res['FPR']:.4f}")
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "runs_per_seed.csv", index=False)
    table = M.mean_std_table(runs)
    table.to_csv(OUT / "benchmark_mean_std.csv")
    print("\n=== BENCHMARK (mean ± std) ===")
    print(table.to_string())

    # ---------- Part D.2: regime shift ----------
    rate_cols = [c for c in FEATS if any(k in c for k in ("/s", "IAT", "Duration", "Active", "Idle"))]
    rng = np.random.default_rng(0)
    test_raw = main.loc[main.split == "test", FEATS]

    def perturbed(factor):
        Z = test_raw.copy()
        Z[rate_cols] = Z[rate_cols] * factor
        Z = Z * rng.lognormal(0, 0.05, size=Z.shape)
        return pre.transform(Z).astype(np.float32)

    X_pert = {f"rate x{f}": perturbed(f) for f in (0.5, 2.0)}
    rows = []
    for (name, seed), st in store.items():
        base_m = M.binary_metrics(Y["test"], st["P"]["test"], st["thr"])
        for slice_name, Xs, ys in [("clean test", None, Y["test"]), ("unseen DDoS", "shift", Y["shift"])] + \
                                  [(k, v, Y["test"]) for k, v in X_pert.items()]:
            p = st["P"]["test"] if Xs is None else (st["P"]["shift"] if isinstance(Xs, str) else st["pred"](Xs))
            r = M.binary_metrics(ys, p, st["thr"])
            rows.append({"model": name, "seed": seed, "slice": slice_name, "PR-AUC": r["PR-AUC"],
                         "Recall": r["Recall"], "FPR": r["FPR"], "Macro F1": r["Macro F1"],
                         "dPR-AUC": r["PR-AUC"] - base_m["PR-AUC"]})
    shift_res = pd.DataFrame(rows)
    shift_tbl = shift_res.groupby(["slice", "model"])[["PR-AUC", "Recall", "FPR", "Macro F1", "dPR-AUC"]] \
                         .agg(["mean", "std"]).round(4)
    shift_tbl.to_csv(OUT / "shift_results.csv")
    print("\n=== SHIFT ===")
    print(shift_tbl.to_string())

    # ---------- Part D.3: error analysis ----------
    pm, ph = store[("MLP", 42)], store[("HGB", 42)]
    pred_m = pm["P"]["test"] >= pm["thr"]
    pred_h = ph["P"]["test"] >= ph["thr"]
    lab = LAB["test"].to_numpy()
    per_class = pd.concat({n: M.per_attack_recall(LAB["test"], store[(n, 42)]["P"]["test"], store[(n, 42)]["thr"])
                           for n in ["LogReg", "HGB", "MLP"]}, axis=1)
    per_class["support"] = LAB["test"].value_counts()
    per_class.to_csv(OUT / "per_class_detection.csv")
    print("\n=== PER-ATTACK RECALL ===")
    print(per_class.sort_values("support").to_string())

    fn = int(((Y["test"] == 1) & ~pred_m).sum())
    fp = int(((Y["test"] == 0) & pred_m).sum())
    dis = int((pred_m != pred_h).sum())
    print(f"\nMLP FN={fn}  FP={fp}  | MLP-vs-HGB disagreements={dis}")

    json.dump({"lr_params": lr_params, "hgb_params": hgb_params, "mlp_params": mlp_params,
               "features": FEATS, "flagged": FLAGGED, "clean_log": clean_log,
               "config": dict(BLOCK_ROWS=BLOCK_ROWS, SHIFT_CAPTURE=SHIFT_CAPTURE, SEEDS=SEEDS,
                              MAX_FPR=MAX_FPR, FAST=FAST)},
              open(OUT / "run_config.json", "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()
