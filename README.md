# Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017 (PyTorch MLP vs classical baselines)

**Course:** Deep Learning in Cybersecurity (AITU, 2026–2027) · **Student:** Arystan

Binary flow classification: **BENIGN (0) vs ATTACK (1)** on CIC-IDS2017, comparing a PyTorch
residual MLP against Logistic Regression and HistGradientBoosting on identical, leakage-free
splits. Primary metric: **PR-AUC**.

## Files

```
Assignment1.ipynb        # executed notebook (Parts A–D, all figures/tables) — run on Colab
REPORT.md                # the report (Parts A–D, all numbers from the notebook)
src/
  data.py                # load, quality audit, cleaning, feature leakage audit
  split.py               # session blocks, group split, overlap proof, preprocessing (log1p)
  models.py              # residual MLP, focal/weighted-BCE loss, LogReg/HGB tuners
  metrics.py             # FPR-constrained threshold, binary metrics, timing
run.py                   # local pipeline (FAST=1 for a smoke test)
build_notebook.py        # builds Assignment1.ipynb from the src modules
scripts/download_data.py # downloads CIC-IDS2017 (HuggingFace mirror, Parquet)
results/                 # tables (CSV) and figures (PNG) used in the report
```

## Run

```bash
pip install -r requirements.txt
python scripts/download_data.py      # -> data/raw/*.parquet
FAST=1 python run.py                 # smoke test (small grids)
python run.py                        # full run
```

Or open `Assignment1.ipynb` in Colab (Runtime → GPU → Run all); it downloads the data itself.

## Method highlights

- **Leak-free group split**: contiguous *session blocks* (2,000 flows), `GroupShuffleSplit`;
  zero block overlap between train/val/test (proved).
- **Train-only preprocessing**: median imputation → signed log1p → RobustScaler.
- **Imbalance**: `weighted_bce` (sqrt-damped `pos_weight`) vs focal loss, chosen on validation.
- **Threshold**: among validation thresholds with FPR ≤ 1%, take the highest F1.
- **Regime shift**: held-out `Friday-DDoS` capture + rescaled/noisy features.
- **Multi-seed**: 3 seeds (42, 1024, 2026), mean ± std.

## Dataset

CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB):
https://www.unb.ca/cic/datasets/ids-2017.html — downloaded as Parquet from a public mirror.

## GenAI disclosure

Parts of the code were drafted with an AI assistant and then reviewed, run and verified.
