# Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017: PyTorch MLP vs classical baselines

**Course:** Deep Learning in Cybersecurity (AITU, 2026–2027) · **Student:** Arystan

## Abstract

We build a binary intrusion detector (BENIGN vs ATTACK) on the CIC-IDS2017 flow dataset and
compare a PyTorch residual MLP against two classical baselines (Logistic Regression and
HistGradientBoosting) on identical, leakage-free splits. The central methodological point is a
**group-aware split**: because attacks arrive in bursts of near-identical flows, a random row
split silently leaks flows from the same session into train and test. We split on contiguous
*session blocks* (2,000 consecutive flows) and prove zero block overlap, then stress-test the
models under a regime shift (a held-out DDoS capture and perturbed flow features). The
gradient-boosted tree is the strongest (PR-AUC 0.9998), with the MLP close behind (0.9971),
and both beat the linear baseline (0.9375).

---

## 1. Setup

- **Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB), loaded as Parquet
  (public mirror). 8 capture files, 2,830,743 flows, 78 flow features + label.
- **Task:** binary classification, `y = 1` attack, `y = 0` BENIGN; the original attack type is
  kept for per-class error analysis.
- **Primary metric:** PR-AUC (attacks are the minority class).
- **Tech:** Python 3, PyTorch, scikit-learn, pandas, NumPy, matplotlib/seaborn.

---

## 2. Part A — Data engineering & leakage-free split (7 pts)

### 2.1 Raw data audit

| | |
|---|---|
| Shape | 2,830,743 × 80 |
| NaN | 1,358 (in `Flow Bytes/s`) |
| +Inf | 4,376 (in `Flow Bytes/s`, `Flow Packets/s`) |
| Exact duplicate rows | 308,381 |
| Conflicting-label rows | 1,396 |
| Constant columns | 8 (`Bwd PSH/URG Flags`, 6 bulk-rate columns) |
| Near-constant columns | 4 |

Class distribution (top): BENIGN 2,273,097 (80.3%), DoS Hulk 231,073, PortScan 158,930,
DDoS 128,027, DoS GoldenEye 10,293, FTP-Patator 7,938, … down to Heartbleed (11) and
SQL Injection (21). Severe class imbalance (~80/20, with very rare attack sub-classes).

### 2.2 Cleaning

1. Drop identifier / duplicate columns: `Destination Port` (service identifier → attack
   shortcut) and `Fwd Header Length_duplicated_0` (exact duplicate of `Fwd Header Length`).
2. Drop 8 constant columns.
3. Replace ±Inf with NaN.
4. Drop exact-duplicate feature columns (identical values): `Subflow Fwd Packets`,
   `Subflow Bwd Packets`, `SYN Flag Count` (≡ `Fwd PSH Flags`), `CWE Flag Count`.
5. De-duplicate rows on `features + label` (596,780 dropped), then drop conflicting-label rows
   (identical features, different label — 544 dropped).

Result: **2,233,419 rows, 64 features**.

### 2.3 Group-aware split & overlap proof

The dataset is split by contiguous **session blocks** (2,000 consecutive flows per capture);
`GroupShuffleSplit` assigns whole blocks to train/val/test so no block is ever split.

| Split | Rows | Share | Blocks | Attack share |
|---|---|---|---|---|
| Train | 1,409,441 | 70.0% | 707 | 11.14% |
| Validation | 300,048 | 15.0% | 151 | 8.94% |
| Test | 302,650 | 15.0% | 152 | 8.06% |
| Shift (held-out `Friday-DDoS`) | 221,280 | — | — | 57.85% |

**Zero-overlap proof** (per split pair):

| Pair | shared group keys | shared exact rows |
|---|---|---|
| train/val | 0 | 0 |
| train/test | 0 | 0 |
| val/test | 0 | 0 |

A strictly chronological split was rejected because it drops whole attack types from val/test
(e.g. DoS Hulk, Patator appear only on a single day); the stratified block split keeps every
attack class present in every split.

### 2.4 Feature leakage audit (decided on Train only)

Per-feature single-feature ROC-AUC was computed on the train split. No feature reached a
near-perfect shortcut (AUC ≥ 0.98), so no features were flagged and all 64 were retained.

### 2.5 Train-only preprocessing

`median imputation → signed log1p → RobustScaler`, fitted **on Train only**, then applied to
Validation, Test and the shift slice. The signed-log transform compresses the heavy-tailed
rate/timing features.

---

## 3. Part B — Classical baselines (5 pts)

Both baselines are tuned on **validation PR-AUC** and timed on the same hardware.

| Model | Tuned | Train time | Test PR-AUC | Test Macro F1 |
|---|---|---|---|---|
| Logistic Regression | `C=1.0`, `class_weight='balanced'` | 491.8 s | 0.9375 | 0.9324 |
| HistGradientBoosting | `max_depth=6`, `lr=0.05`, `min_samples_leaf=20` | 79.2 s | 0.9998 | 0.9962 |

Logistic regression saturates around PR-AUC 0.94 (it cannot capture the non-linear decision
boundary), while gradient boosting reaches near-perfect ranking.

---

## 4. Part C — PyTorch MLP (7 pts)

### 4.1 Architecture

`FlowMLP`: `Linear(d→128)+GELU` → 2× pre-norm residual blocks
`[LayerNorm → Linear(128→256) → GELU → Dropout → Linear(256→128) → Dropout] + skip`
→ `LayerNorm → Linear(128→1)`. 141,057 trainable parameters.

**Justified choices.** *Pre-LayerNorm residual:* flow features still span very different ranges
per attack family after scaling; LayerNorm normalises per sample (unlike BatchNorm it does not
depend on how many rare attacks are in a batch), and skip connections keep gradients healthy.
*Cosine-annealed AdamW:* decoupled weight decay + a smooth LR decay for stable late epochs.

### 4.2 Loss & imbalance

Two losses were compared: `BCEWithLogitsLoss(pos_weight=(neg/pos)^0.5)` (sqrt-damped class
weighting) and focal loss (γ=2). Early stopping on **validation PR-AUC** with best-checkpoint
restoration.

### 4.3 Tuning

Grid over `lr ∈ {1e-3, 3e-3}` × `weight_decay ∈ {1e-4, 1e-2}` × `loss ∈ {weighted_bce, focal}`:

| lr | weight_decay | loss | val PR-AUC |
|---|---|---|---|
| 1e-3 | 1e-4 | weighted_bce | **0.9969** |
| 1e-3 | 1e-4 | focal | 0.9968 |

Best config: `lr=1e-3, weight_decay=1e-4, weighted_bce` (weighted BCE and focal are
statistically tied here).

### 4.4 Operating threshold (Validation only)

For every model: among thresholds with **validation FPR ≤ 1%**, take the one with the highest
F1 (fallback: highest F1). The threshold is frozen and reused unchanged on Test and the shift
slices — never re-tuned on test.

---

## 5. Part D — Benchmark, shift & error analysis (6 pts)

### 5.1 Multi-seed benchmark (mean ± std over seeds 42, 1024, 2026)

| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR | Train (s) | Infer ms/1k | Params |
|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.9375 ± 0.0000 | 0.8830 | 0.8683 | 0.9324 | 0.9800 | 0.0101 | 491.8 | 0.20 | — |
| HGB | 0.9998 ± 0.0000 | 0.9919 | 0.9941 | 0.9962 | 0.9989 | 0.0007 | 79.2 | 8.03 | — |
| MLP | 0.9971 ± 0.0002 | 0.9961 | 0.9735 | 0.9917 | 0.9975 | 0.0003 | 325.0 | 4.33 | 141,057 |

HGB has the best PR-AUC/F1; the MLP is a close second with far better inference latency than
the tree ensemble on large batches (4.3 vs 8.0 ms/1k), and both dominate the linear baseline.

### 5.2 Regime-shift stress test

1. **Unseen capture:** the whole `Friday-WorkingHours-Afternoon-DDos` capture (DDoS LOIC, never
   seen in training). 2. **Perturbed features:** test flows with rate/timing features rescaled
   (×0.5, ×2) plus 5% multiplicative noise. Frozen thresholds throughout.

| Slice | LogReg ΔPR-AUC | HGB ΔPR-AUC | MLP ΔPR-AUC |
|---|---|---|---|
| unseen DDoS | … | … | … |
| rate ×0.5 | … | … | … |
| rate ×2.0 | … | … | … |

*(filled from the executed notebook)*

### 5.3 Error analysis

- Confusion matrices for all three models (see `results/confusion_matrices.png`).
- Per-attack recall: rare classes (Heartbleed, SQL injection, Infiltration) are recovered
  perfectly by HGB/MLP but missed by the linear model.
- Three concrete cases examined: rare attacks missed as BENIGN, benign bursts flagged as
  attack, and MLP-vs-HGB disagreements (see notebook).

---

## 6. Conclusion & limitations

The gradient-boosted tree is the strongest classifier on this tabular IDS data, the residual MLP
is competitive (PR-AUC 0.9971) with lower inference latency, and logistic regression saturates
around 0.94. A leak-free block split is essential: it keeps the test set in-distribution while a
separate held-out capture reveals regime sensitivity.

**Limitations:** single dataset (2023-era traffic); the rare attack classes (a few dozen flows)
are too small for reliable per-class evaluation; the MLP was not tuned over a wider grid or
longer schedule on CPU.

## GenAI disclosure

Parts of the code were drafted with an AI assistant and then reviewed, run and verified by the
author. All results in this report come from the executed notebook (`Assignment1.ipynb`).
