# Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017: PyTorch MLP vs classical baselines

**Course:** Deep Learning in Cybersecurity (AITU, 2026–2027) · **Student:** Arystan

> **Report status.** Complete: Parts A–D are filled from the executed `Assignment1.ipynb`
> outputs (3-seed benchmark, regime shift and error analysis included).

## Abstract

We build a binary intrusion detector (BENIGN vs ATTACK) on the CIC-IDS2017 flow dataset and
compare a PyTorch residual MLP against two classical baselines (Logistic Regression and
HistGradientBoosting) on identical, leakage-free splits. The central methodological point is a
**group-aware split**: because attacks arrive in bursts of near-identical flows, a random row
split can put flows from the same session into train and test. We split on contiguous
*session blocks* (2,000 consecutive flows) and prove zero block overlap, then stress-test the
models under a regime shift (a held-out DDoS capture and perturbed flow features). On the
held-out test split (mean over 3 seeds), gradient boosting is the strongest
(PR-AUC 0.9998 ± 0.0000), the tuned residual MLP is close behind (0.9984 ± 0.0001), and
Logistic Regression saturates at 0.9375.

---

## 1. Setup

- **Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB), official page
  https://www.unb.ca/cic/datasets/ids-2017.html, loaded as Parquet from the public mirror
  https://huggingface.co/datasets/Ariasyah/cic-ids-2017 (`machine_learning/`). 8 capture files,
  2,830,743 flows, 78 flow features + label. The Parquet files contain only numeric flow
  features + `Label`: **Flow ID, source/destination IPs and Timestamp are not present** (so no
  direct flow/session identifiers leak; `Destination Port` is dropped separately as a service
  shortcut).
- **Task:** binary classification, `y = 1` attack, `y = 0` BENIGN; the original attack type is
  kept for per-class error analysis.
- **Primary metric:** PR-AUC (attacks are the minority class).
- **Tech:** Python 3, PyTorch 2.14.1 (CPU), scikit-learn 1.10, pandas, NumPy,
  matplotlib/seaborn. Runtime is CPU-only (`GPU False`).
- **Hardware (executed run):** Intel Xeon CPU @ 2.20 GHz, 2 vCPUs (1 core/socket,
  2 threads/core), 12 GiB RAM, CPU-only; `torch.get_num_threads() = 1` — which explains the
  long CPU training times reported in Parts B–D.

---

## 2. Part A — Data engineering & leakage-free split (7 pts)

### 2.1 Raw data audit

Executed on all 2,830,743 rows:

| | |
|---|---|
| Shape | 2,830,743 × 80 |
| NaN | 1,358 (`Flow Bytes/s`) |
| +Inf | 4,376 (1,509 in `Flow Bytes/s`, 2,867 in `Flow Packets/s`) |
| −Inf | 0 |
| Exact duplicate rows | 308,381 |
| Conflicting-label rows | 1,396 |
| Constant columns | 8 (`Bwd PSH/URG Flags`, 6 bulk-rate columns) |
| Near-constant columns (≥99.9% one value) | 4 (`Fwd URG Flags`, `RST Flag Count`, `CWE Flag Count`, `ECE Flag Count`) |

**Negative values** occur in 13 columns, mostly timing / counter features, e.g. `Flow IAT Min`
(2,891 rows), `Flow Duration` (115), `Flow IAT Mean/Max` (115), `Fwd/Bwd Header Length` (35/22),
`min_seg_size_forward` (35), `Init_Win_bytes_forward` (1,001,189) and
`Init_Win_bytes_backward` (1,441,552). Negative IAT values are a known CICFlowMeter artefact
and negative initial-window values come from TCP window-scale encoding; they are kept (no
physically impossible large negatives were observed) and handled by the signed `log1p` transform.

Class distribution: BENIGN 2,273,097 (80.30%), DoS Hulk 231,073 (8.16%), PortScan 158,930
(5.61%), DDoS 128,027 (4.52%), DoS GoldenEye 10,293 (0.36%), FTP-Patator 7,938 (0.28%),
SSH-Patator 5,897 (0.21%), DoS slowloris 5,796 (0.20%), DoS Slowhttptest 5,499 (0.19%),
Bot 1,966 (0.07%), Web Attack – Brute Force 1,507 (0.05%), Web Attack – XSS 652 (0.02%),
Infiltration 36 (0.0013%), Web Attack – SQL Injection 21 (0.0007%), Heartbleed 11 (0.0004%).
Severe class imbalance (~80/20 binary, with very rare attack sub-classes).

The `label × capture` crosstab shows that attack families are concentrated in specific
captures (DoS on Wednesday, patators on Tuesday, web attacks on Thursday morning, DDoS and
PortScan on Friday afternoon, Bot on Friday morning).

![Raw class counts (log scale)](results/class_counts.png)

*Figure 1 — Raw class counts on a log scale (Part A.1 audit).*

### 2.2 Cleaning

1. Drop identifier / duplicate columns: `Destination Port` (service identifier → attack
   shortcut) and `Fwd Header Length_duplicated_0` (exact duplicate of `Fwd Header Length`).
2. Drop the 8 constant columns.
3. Replace ±Inf with NaN.
4. Drop exact-duplicate feature columns (identical values, `Series.equals`): `Subflow Fwd
   Packets`, `Subflow Bwd Packets`, `SYN Flag Count` (≡ `Fwd PSH Flags`), `CWE Flag Count`.
5. De-duplicate rows on `features + label` (**596,780** dropped; larger than the raw 308,381
   because row duplicates are counted *after* the identifier/constant/duplicate columns are
   removed), then drop conflicting-label rows (identical features, different label — **544**
   dropped).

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

**Zero-overlap proof** (per split pair, computed on all numeric features):

| Pair | shared group keys | shared exact rows |
|---|---|---|
| train/val | 0 | 0 |
| train/test | 0 | 0 |
| val/test | 0 | 0 |

**Why not chronological?** A strict chronological split (70/15/15 by file order) drops almost
all attack types from validation/test:

| Label | train | val | test |
|---|---|---|---|
| Bot | 1,416 | 0 | 0 |
| DoS GoldenEye | 0 | 0 | 10,286 |
| DoS Hulk | 0 | 167,408 | 5,306 |
| DoS Slowhttptest | 0 | 5,228 | 0 |
| DoS slowloris | 0 | 5,383 | 0 |
| FTP-Patator | 5,933 | 0 | 0 |
| Heartbleed | 0 | 0 | 11 |
| Infiltration | 36 | 0 | 0 |
| PortScan | 1,851 | 0 | 0 |
| SSH-Patator | 2,622 | 597 | 0 |
| Web Attack – Brute Force | 1,470 | 0 | 0 |
| Web Attack – SQL Injection | 21 | 0 | 0 |
| Web Attack – XSS | 652 | 0 | 0 |

The block-group split keeps most attack families in every split, though the rarest
classes are still absent from some splits (per-class counts): `DoS Slowhttptest` 5,228/0/0,
`Web Attack – SQL Injection` 21/0/0, `Heartbleed` 0/11/0, `Web Attack – XSS` 545/107/0,
`Bot` 1,030/334/52, `PortScan` 1,748/51/52, `Infiltration` 25/5/6. This is stated as a
limitation for per-class test metrics.

### 2.4 Feature leakage audit (decided on Train only)

Per-feature single-feature ROC-AUC was computed on the train split. Highest values:
`Fwd IAT Max` 0.9017, `Fwd IAT Mean` 0.8903, `Fwd IAT Std` 0.8877, `Flow IAT Std` 0.8723,
`Bwd Packet Length Std` 0.8714, `Flow IAT Max` 0.8693, `Fwd Packets/s` 0.8577,
`Flow Packets/s` 0.8553, `Fwd IAT Total` 0.8535, `Flow IAT Mean` 0.8522; the weakest features
are near chance (`Fwd URG Flags` 0.5000, `RST Flag Count` 0.5002, `ECE Flag Count` 0.5002).
No feature reached the near-perfect shortcut threshold (AUC ≥ 0.98), so **all 64 features
were kept, flagged: []**.

On a 200k-row sample of train, the top collinearity pairs (|ρ| ≥ 0.99) include: `ECE Flag
Count` / `RST Flag Count` 1.0000, `Total Length of Fwd Packets` / `Subflow Fwd Bytes` 1.0000,
`Avg Fwd Segment Size` / `Fwd Packet Length Mean` 1.0000, `Total Length of Bwd Packets` /
`Subflow Bwd Bytes` 1.0000, `Avg Bwd Segment Size` / `Bwd Packet Length Mean` 1.0000,
`Fwd IAT Total` / `Flow Duration` 0.9986, `Fwd IAT Max` / `Flow IAT Max` 0.9984,
`Packet Length Mean` / `Average Packet Size` 0.9980, `Total Fwd Packets` / `Total Backward
Packets` 0.9978, `Idle Mean` / `Idle Min` 0.9963, `Idle Max` / `Idle Mean` 0.9956,
`Subflow Bwd Bytes` / `Total Fwd Packets` 0.9936, `Total Length of Bwd Packets` / `Total Fwd
Packets` 0.9936. They are retained because none is an exact column duplicate after cleaning.

**Leakage demo (same HGB-100 model, same features):** random-row split test PR-AUC
**0.9995** vs block-group split **0.9991**. The gap is small here because aggressive
de-duplication already removed exact twins; the block split is still the methodologically
correct split and is what the regime-shift test probes.

### 2.5 Train-only preprocessing

`median imputation → signed log1p → RobustScaler`, fitted **on Train only**, then applied to
Validation, Test and the shift slice. Resulting matrices: train (1,409,441 × 64),
val (300,048 × 64), test (302,650 × 64), shift (221,280 × 64). Attack share: train 0.1114,
val 0.0894, test 0.0806, shift 0.5785.

---

## 3. Part B — Classical baselines (5 pts)

Both baselines are tuned on **validation PR-AUC** and timed on the same hardware.

**Logistic Regression** (`class_weight='balanced'`, `max_iter=2000`):

| C | val PR-AUC | train time (s) |
|---|---|---|
| 0.001 | 0.936247 | 58.0 |
| 0.01 | 0.944822 | 112.9 |
| 0.1 | 0.945521 | 247.6 |
| 1.0 | 0.943665 | 378.1 |
| **10.0** | **0.946194** | 481.6 |

**HistGradientBoosting** (`max_iter=300`):

| max_depth | learning_rate | min_samples_leaf | l2 | val PR-AUC | train time (s) |
|---|---|---|---|---|---|
| 6 | 0.05 | 20 | 1.0 | 0.999601 | 203.2 |
| 6 | 0.05 | 100 | 1.0 | 0.999613 | 197.3 |
| **None** | **0.15** | **100** | **1.0** | **0.999751** | 182.7 |

Best configs: LogReg `C=10.0` (val PR-AUC 0.9462), HGB `max_depth=None, learning_rate=0.15,
min_samples_leaf=100, l2_regularization=1.0` (val PR-AUC 0.99975). The HGB tuning fit takes
~3 min; the best model trains in ~183 s (tuning timing) on this CPU.

Logistic regression saturates around PR-AUC 0.946 (it cannot capture the non-linear decision
boundary), while gradient boosting reaches near-perfect validation ranking. Test-set metrics
for the frozen thresholds over 3 seeds are reported in Part D.1.

**Implementation details.** HGB uses `max_iter=300` with sklearn's default
`early_stopping='auto'`, which is enabled at this dataset size (10% of train as internal
validation, `n_iter_no_change=10`). LogReg uses lbfgs, `max_iter=2000`,
`class_weight='balanced'`. Train time is fit time only. Inference latency is one prediction
call over the full 302,650-row test matrix (the MLP predicts internally in batches of 16,384
rows) on the same CPU runtime.

---

## 4. Part C — PyTorch MLP (7 pts)

### 4.1 Architecture

`FlowMLP`: `Linear(d→128)+GELU` → 2× pre-norm residual blocks
`[LayerNorm → Linear(128→256) → GELU → Dropout → Linear(256→128) → Dropout] + skip`
→ `LayerNorm → Linear(128→1)`. 141,057 trainable parameters. Width 128, hidden width 256,
2 residual blocks, **dropout p = 0.1**, training **batch size 4096** (345 optimizer steps per
epoch on 1,409,441 train rows). Cosine annealing uses `T_max = max_epochs × 345` steps
(2,070 steps in the 6-epoch tuning runs, 8,625 in the 25-epoch final runs).

**Justified choices.** *Pre-LayerNorm residual:* flow features still span very different ranges
per attack family after scaling; LayerNorm normalises per sample (unlike BatchNorm it does not
depend on how many rare attacks are in a batch), and skip connections keep gradients healthy.
*Cosine-annealed AdamW:* decoupled weight decay + a smooth LR decay for stable late epochs.

### 4.2 Loss & imbalance

Two losses were compared: `BCEWithLogitsLoss(pos_weight=(neg/pos)^0.5)` (sqrt-damped class
weighting) and **focal loss with γ = 2 multiplied by the same sqrt-damped `pos_weight`**
(i.e. class-weighted focal, no separate α). Early stopping is driven by **validation PR-AUC**
with best-checkpoint restoration (patience 3 during tuning, patience 5 for final runs).

### 4.3 Tuning

Grid over `lr ∈ {1e-3, 3e-3}` × `weight_decay ∈ {1e-4, 1e-2}` × `loss ∈ {weighted_bce, focal}`,
seed 42, up to 6 epochs each (all 8 configs reached the 6-epoch budget):

| lr | weight_decay | loss | val PR-AUC | epochs | train time (s) |
|---|---|---|---|---|---|
| **0.003** | **1e-4** | **focal** | **0.998213** | 6 | 485.9 |
| 0.003 | 1e-2 | focal | 0.998134 | 6 | 482.1 |
| 0.003 | 1e-2 | weighted_bce | 0.998083 | 6 | 484.9 |
| 0.001 | 1e-2 | weighted_bce | 0.998037 | 6 | 472.5 |
| 0.001 | 1e-4 | weighted_bce | 0.998026 | 6 | 479.0 |
| 0.001 | 1e-4 | focal | 0.998007 | 6 | 478.5 |
| 0.001 | 1e-2 | focal | 0.998003 | 6 | 478.6 |
| 0.003 | 1e-4 | weighted_bce | 0.997842 | 6 | 479.4 |

Best config: **`lr=3e-3, weight_decay=1e-4, focal`** with validation PR-AUC **0.998213**.
Focal beats weighted BCE at the top (`0.998213` vs best `weighted_bce` `0.998083`), though all
eight configurations are within 0.0004 of each other on validation **and the whole grid was
tuned on a single seed (42)** — so the loss choice should not be over-interpreted.

![Learning curves of the best tuning run](results/mlp_learning_curves.png)

*Figure 2 — Tuning run of the best config (6 epochs): train/validation loss and validation
PR-AUC (the early-stopping signal).*

### 4.4 Operating threshold (Validation only)

For every model: among thresholds with **validation FPR ≤ 1%**, take the one with the highest
F1 (fallback: highest F1). The threshold is frozen and reused unchanged on Test and the shift
slices — never re-tuned on test.

Final MLP trained with the best config (seed 42, up to 25 epochs, early stopping patience 5).
Checkpoint restored from epoch **25** (best validation PR-AUC at the last epoch), chosen
validation threshold **0.572**:

| Validation metric | @0.5 | @0.572 (chosen) |
|---|---|---|
| PR-AUC | 0.9991 | 0.9991 |
| ROC-AUC | 0.9998 | 0.9998 |
| Precision | 0.9872 | 0.9907 |
| Recall | 0.9941 | 0.9918 |
| Macro F1 | 0.9949 | 0.9952 |
| Weighted F1 | 0.9983 | 0.9984 |
| FPR | 0.0013 | 0.0009 |

The FPR-constrained threshold raises precision (+0.0035) and macro F1 slightly while keeping
recall 0.992 and cutting FPR from 0.0013 to 0.0009. Figures: `results/threshold_sweep.png`,
`results/mlp_learning_curves.png`, `results/mlp_learning_curves_final.png`.

![Validation threshold sweep](results/threshold_sweep.png)

*Figure 3 — Validation threshold sweep for the final MLP (seed 42): precision, recall and FPR
vs threshold, with the chosen threshold 0.572 (FPR ≤ 1% and max F1).*

![Final MLP learning curves](results/mlp_learning_curves_final.png)

*Figure 4 — Final MLP (seed 42) over 25 epochs; the restored checkpoint is the last epoch
(validation PR-AUC keeps improving to 0.9991).*

---

## 5. Part D — Benchmark, shift & error analysis (6 pts)

> **Status.** All sections are filled from the executed notebook run. Source files:
> `results/runs_per_seed.csv`, `benchmark_mean_std.csv`, `shift_results.csv`,
> `per_class_detection.csv`, `confusion_matrices.png`.

### 5.1 Multi-seed benchmark (mean ± std over seeds 42, 1024, 2026)

| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR | Train (s) | Infer ms/1k | Params |
|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.9375 ± 0.0000 | 0.8886 ± 0.0000 | 0.8482 ± 0.0000 | 0.9283 ± 0.0000 | 0.9790 ± 0.0000 | 0.0093 ± 0.0000 | 468.3 ± 8.2 | 0.7 ± 0.2 | — |
| HGB | **0.9998 ± 0.0000** | **0.9911 ± 0.0014** | **0.9970 ± 0.0015** | **0.9968 ± 0.0008** | **0.9990 ± 0.0002** | 0.0008 ± 0.0001 | 154.8 ± 18.1 | 26.5 ± 2.6 | — |
| MLP | 0.9984 ± 0.0001 | 0.9868 ± 0.0018 | 0.9884 ± 0.0058 | 0.9932 ± 0.0020 | 0.9980 ± 0.0006 | 0.0012 ± 0.0002 | 1748.2 ± 418.2 | 7.8 ± 0.4 | 141,057 |

Frozen validation thresholds (mean over seeds): LogReg 0.8918, HGB 0.3165 ± 0.0383,
MLP 0.5648 ± 0.0063. Per-seed rows: `results/runs_per_seed.csv`.

HGB is the strongest classifier on the held-out test set (PR-AUC 0.9998, macro F1 0.9968),
with the MLP close behind (0.9984 / 0.9932); both clearly beat the linear baseline
(0.9375 / 0.9283). HGB also has the lowest FPR (0.0008, vs MLP 0.0012 and LogReg 0.0093).
The MLP is ~3.4× faster than HGB at inference on large batches (7.8 vs 26.5 ms/1k), while HGB is
~11× cheaper to train (155 s vs 1748 s per seed on CPU). LogReg is fastest to score
(0.7 ms/1k) but its recall (0.8482) lags far behind.

### 5.2 Regime-shift stress test

1. **Unseen capture:** the whole `Friday-WorkingHours-Afternoon-DDos` capture (DDoS, never
   seen in training). 2. **Perturbed features:** test flows with rate/timing features rescaled
   (×0.5, ×2) plus 5% multiplicative noise. Frozen thresholds throughout.

**Perturbation protocol.** The scaled columns are selected by name and cover all rate/timing
features: `Flow Bytes/s`, `Flow Packets/s`, `Fwd/Bwd Packets/s`, every `*IAT*` column
(Flow/Fwd/Bwd IAT mean/std/max/min and totals), `Flow Duration`, and the `Active`/`Idle`
statistics. They are multiplied by 0.5 or 2.0 in the **raw cleaned feature space**; then every
feature is multiplied by independent lognormal noise (σ = 0.05, ≈5%) **in both slices**; only
afterwards is the train-fitted pipeline applied (`median imputation → signed log1p →
RobustScaler`). Scaling rate columns independently of the counts/durations they derive from
breaks physical relations between features (e.g. bytes/s ≈ bytes/duration, packet rates vs
IAT), so this is a deliberately harsh consistency stress test rather than a realistic capture.

**PR-AUC and ΔPR-AUC vs clean test** (mean over seeds 42, 1024, 2026):

| Slice | LogReg PR-AUC (Δ) | HGB PR-AUC (Δ) | MLP PR-AUC (Δ) |
|---|---|---|---|
| clean test | 0.9375 | 0.9998 | 0.9984 |
| unseen DDoS | 0.9604 (+0.0229) | 0.9240 (−0.0758) | 0.9510 (−0.0474) |
| rate ×0.5 | 0.8951 (−0.0425) | 0.9893 (−0.0105) | 0.9977 (−0.0006) |
| rate ×2.0 | 0.8836 (−0.0539) | 0.9910 (−0.0089) | 0.9978 (−0.0005) |

**Recall / FPR at the frozen threshold** (mean over the same 3 seeds):

| Slice | LogReg | HGB | MLP |
|---|---|---|---|
| clean test | 0.8482 / 0.0093 | 0.9970 / 0.0008 | 0.9884 / 0.0012 |
| unseen DDoS | 0.5542 / 0.0032 | 0.6313 / 0.0060 | 0.4856 ± 0.1541 / 0.0026 |
| rate ×0.5 | 0.7237 / 0.0091 | 0.8740 / 0.0010 | 0.9859 / 0.0011 |
| rate ×2.0 | 0.8560 / 0.0231 | 0.9100 / 0.0014 | 0.9833 / 0.0014 |

Three findings:

1. **The MLP is the most robust to rate/timing perturbation — but not to the unseen DDoS
   capture.** Under rate/timing rescaling its PR-AUC drops by only 0.0005–0.0006 and recall
   stays ≥0.983, whereas HGB loses ~0.01 PR-AUC and its recall falls to 0.874 (×0.5) / 0.910
   (×2.0). LogReg degrades most (ΔPR-AUC −0.0425 / −0.0539) and its FPR jumps to 0.0231 at
   ×2.0.
2. **The unseen DDoS capture is the hard regime for all models.** The held-out capture is DDoS
   (LOIC): a different attack type from those in train, but the **same DoS family** as DoS
   Hulk/GoldenEye seen on Wednesday — so this tests regime shift and within-family
   generalisation, not a wholly new attack family. At the frozen thresholds, recall on the
   held-out capture is only 0.6313 (HGB), 0.5542 (LogReg) and 0.4856 ± 0.1541 (MLP, high seed
   variance), with macro F1 0.7836 / 0.7382 / 0.6921 respectively. FPR stays low (≤0.006), so
   the models stay conservative but miss 37–51% of the unseen DDoS flows.
3. **LogReg's PR-AUC *increase* on unseen DDoS (+0.0229) is a prevalence artefact, not better
   detection.** The shift slice is 57.85% attacks (vs 8.06% in test), which mechanically raises
   PR-AUC; its recall on that slice is 0.5542, below HGB. Recall/FPR are the meaningful
   comparison across slices with different class prevalence.

### 5.3 Error analysis

**Confusion matrices on Test (seed 42, frozen thresholds):**

| Model | Threshold | TN | FP | FN | TP | Recall | FPR |
|---|---|---|---|---|---|---|---|
| LogReg | 0.8918 | 275,658 | 2,595 | 3,703 | 20,694 | 0.8482 | 0.0093 |
| HGB | 0.3556 | 278,070 | 183 | 57 | 24,340 | 0.9977 | 0.0007 |
| MLP | 0.5719 | 277,972 | 281 | 205 | 24,192 | 0.9916 | 0.0010 |

![Confusion matrices on Test](results/confusion_matrices.png)

*Figure 5 — Test confusion matrices for the three seed-42 models.*

**Per-attack detection rate on Test (seed 42):**

| Attack type | Support | LogReg | HGB | MLP |
|---|---|---|---|---|
| Infiltration | 6 | 0.0000 | 0.5000 | 0.5000 |
| Bot | 52 | 0.0000 | 0.9808 | 0.8269 |
| PortScan | 52 | 0.0000 | 1.0000 | 1.0000 |
| Web Attack – Brute Force | 179 | 0.0000 | 0.9832 | 0.9497 |
| SSH-Patator | 226 | 0.0841 | 1.0000 | 0.9823 |
| DoS slowloris | 355 | 0.7859 | 0.9972 | 0.8676 |
| FTP-Patator | 464 | 0.4159 | 1.0000 | 1.0000 |
| DoS GoldenEye | 1,368 | 0.6857 | 0.9868 | 0.9832 |
| DoS Hulk | 21,695 | 0.8880 | 0.9986 | 0.9949 |

(The `BENIGN` row of `results/per_class_detection.csv` is the false-alarm rate: LogReg 0.009326,
HGB 0.000658, MLP 0.001010.)

**Case 1 — Rare / low-support attacks missed as BENIGN.** At its FPR ≤ 1% operating point,
LogReg completely misses Infiltration (0/6), Bot (0/52), PortScan (0/52) and Web Attack –
Brute Force (0/179), and detects only 8.4% of SSH-Patator and 41.6% of FTP-Patator: its strong
overall PR-AUC hides a per-class failure on non-DoS attacks. HGB detects almost all of them
(only 3/6 Infiltration and 1/52 Bot missed). The MLP sits between: 50% Infiltration, 82.7% Bot,
86.8% DoS slowloris and 95.0% Brute Force, which accounts for its 205 FN vs 57 for HGB.

This is the expected failure mode of a **linear boundary** on these families: Bot, PortScan and
web attacks are separated by non-linear feature interactions (packet-size distributions, flag
and timing combinations), which a single linear score cannot represent. And
`class_weight='balanced'` reweights only the **binary** BENIGN/ATTACK prior — it does not
rebalance attack sub-families, so rare sub-families still contribute very little to the linear
fit, while DoS Hulk dominates the attack gradient.

**Case 2 — Benign flows causing false alarms.** LogReg raises 2,595 false alarms
(FPR 0.9326%), the MLP 281 (0.1010%) and HGB only 183 (0.0658%). The notebook profiles the
highest-scoring benign flows against train benign/attack medians (Part D.3, Case 2) to show
which flow features drive these false positives.

**Case 3 — MLP and HGB disagree.** The two non-linear models disagree on only **408 of 302,650
test flows (0.135%)**. HGB is right in 327 of those cases (80.1%), the MLP in 81 (19.9%):

| Label | HGB right | MLP right |
|---|---|---|
| BENIGN | 160 | 62 |
| Bot | 8 | 0 |
| DoS GoldenEye | 23 | 18 |
| DoS Hulk | 79 | 0 |
| DoS slowloris | 46 | 0 |
| SSH-Patator | 4 | 0 |
| Web Attack – Brute Force | 7 | 1 |
| **Total** | **327** | **81** |

Most disagreements are attacks that the MLP calls BENIGN but HGB catches (79 DoS Hulk,
46 DoS slowloris, 23 DoS GoldenEye, 8 Bot, 7 Brute Force, 4 SSH-Patator), which mirrors the
per-class recall gap. The MLP's unique wins are 62 benign flows that HGB flags as attacks,
18 DoS GoldenEye and 1 Brute Force. The notebook profiles these disagreement groups against
train benign/attack feature medians (Part D.3, Case 3).

**Why HGB catches these DoS flows that the MLP misses.** In absolute counts the MLP misses
110/21,695 DoS Hulk vs 31 for HGB, and 47/355 DoS slowloris vs 1. A plausible explanation is
the **model class, not sample scarcity**: HGB learns axis-aligned thresholds on individual flow
features (sharp packet-rate / IAT / packet-size cuts), which suits the burst-like DoS patterns,
whereas the MLP shares one smooth decision boundary across all attack families. Rarity alone
cannot explain DoS Hulk (128,762 train flows), although it plausibly contributes for slowloris
(4,095 train flows). This is an interpretation of the error pattern, not a measured causal
effect.

---

## 6. Conclusion & limitations

Test-set results (3 seeds): the tuned gradient-boosted tree is the strongest model
(PR-AUC 0.9998, macro F1 0.9968), the residual MLP is close behind (PR-AUC 0.9984,
macro F1 0.9932) with ~3.4× faster batch inference, and logistic regression saturates around
0.9375. A leak-free block split is essential for methodological validity: it keeps the test set
in-distribution and leaves a separate held-out DDoS capture for the regime-shift test.

The shift test adds an important qualification: the MLP is the most robust to rate/timing
perturbations (ΔPR-AUC ≤ 0.0006, recall ≥ 0.983), while on the completely unseen DDoS capture
all models lose recall (0.49–0.63 at frozen thresholds, HGB best) — near-perfect
in-distribution scores do not transfer to a new attack regime. LogReg is not competitive at a
1% FPR operating point despite a respectable PR-AUC, because it misses whole attack families
(Bot, PortScan, web attacks).

**Limitations:** single dataset; the rarest attack classes are too small and some are absent
from validation/test due to the group split (e.g. Heartbleed only 11 rows in validation, SQL
Injection only in train), so per-class test evaluation for them is unreliable; the MLP was
tuned over a small grid (8 configs, 6 epochs) on CPU.

## GenAI disclosure

An AI assistant drafted the code scaffolding (the `data/split/models/metrics` modules), the
notebook structure, the plotting code and this report's text. The author reviewed the
implementation, executed the full notebook end-to-end, and every number in this report was
cross-checked against the executed outputs (leakage proofs, tuning tables, thresholds,
3-seed benchmark, regime-shift and error-analysis tables). No result was written without an
executed source.
