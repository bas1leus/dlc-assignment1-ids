"""Data loading, quality audit, cleaning and per-feature leakage audit for CIC-IDS2017.

Each source file is treated as a distinct *capture* (the group used for the shift slice
and for session-block splitting). Binary label: y = 1 -> attack, 0 -> BENIGN.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"

# Identifier / duplicate fields dropped BEFORE modelling.
ID_COLUMNS = [
    "Destination Port",                # service identifier (attack -> port shortcut)
    "Fwd Header Length_duplicated_0",  # exact duplicate of 'Fwd Header Length'
]

# Whole capture held out for the Part D.2 regime-shift test (never seen in train/val/test).
SHIFT_CAPTURE = "Friday-WorkingHours-Afternoon-DDos"


def _capture_of(filename: str) -> str:
    return filename.replace(".pcap_ISCX.csv.parquet", "")


def _fix_label(s: str) -> str:
    return s.replace("\ufffd", "-").strip()


def load_cicids(data_dir: Path | None = None, benign_frac: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Load all captures, tag each row with its capture name; optionally subsample BENIGN."""
    raw = RAW if data_dir is None else Path(data_dir)
    frames = []
    for f in sorted(raw.glob("*.parquet")):
        df = pd.read_parquet(f)
        df = df.rename(columns={"Label": "label"})
        df["capture"] = _capture_of(f.name)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["label"] = data["label"].map(_fix_label)
    if benign_frac < 1.0:
        rng = np.random.default_rng(seed)
        ben = data[data["label"] == "BENIGN"]
        att = data[data["label"] != "BENIGN"]
        ben = ben.sample(frac=benign_frac, random_state=seed)
        data = pd.concat([ben, att], ignore_index=True)
    return data


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.select_dtypes(include="number").columns if c != "y"]


def quality_report(raw: pd.DataFrame) -> dict:
    """Exhaustive raw-data audit: shape, NaN/Inf, duplicates, constants, class counts."""
    num = [c for c in raw.select_dtypes(include="number").columns]
    feat = [c for c in num if c not in ("y",)]
    nan_by_col = raw[feat].isna().sum()
    inf_by_col = (raw[feat] == np.inf).sum() + (raw[feat] == -np.inf).sum()
    dup = raw.duplicated(subset=feat + ["label"])

    # conflicting duplicates: identical feature vector but different label
    deduped = raw.drop_duplicates(subset=feat + ["label"])
    conflicting = int(deduped.duplicated(subset=feat, keep=False).sum())

    constant_cols = [c for c in feat if raw[c].nunique(dropna=True) <= 1]
    near_constant_cols = [c for c in feat if c not in constant_cols
                          and raw[c].value_counts(normalize=True).iloc[0] >= 0.999]

    negative_by_col = (raw[feat] < 0).sum()
    negative_by_col = negative_by_col[negative_by_col > 0]

    return {
        "shape": raw.shape,
        "nan_total": int(nan_by_col.sum()),
        "posinf_total": int(((raw[feat] == np.inf)).sum().sum()),
        "neginf_total": int(((raw[feat] == -np.inf)).sum().sum()),
        "duplicate_rows": int(dup.sum()),
        "conflicting_label_rows": conflicting,
        "constant_cols": constant_cols,
        "near_constant_cols": near_constant_cols,
        "nan_by_col": nan_by_col[nan_by_col > 0],
        "inf_by_col": inf_by_col[inf_by_col > 0],
        "negative_by_col": negative_by_col,
        "class_counts": raw["label"].value_counts(),
        "capture_col": "capture",
    }


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop identifiers, constants, exact-duplicate columns, then de-duplicate rows.

    Order matters: columns are dropped FIRST, so that row de-duplication happens in the
    final feature space (otherwise dropping a disambiguating column creates phantom twins).
    Inf -> NaN before any correlation / duplicate check.
    """
    df = raw.copy()
    n_in = len(df)

    # 1. drop identifier / duplicate columns
    dropped_id = [c for c in ID_COLUMNS if c in df.columns]
    df = df.drop(columns=dropped_id)

    # 2. drop constant columns
    num = [c for c in df.select_dtypes(include="number").columns]
    constant = [c for c in num if df[c].nunique(dropna=True) <= 1]
    df = df.drop(columns=constant)

    # 3. Inf -> NaN (before correlation / duplicate checks)
    num = [c for c in df.select_dtypes(include="number").columns]
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    # 4. drop exact-duplicate feature columns (identical values, NaN == NaN)
    num = [c for c in df.select_dtypes(include="number").columns]
    drop_dup, seen = [], set()
    for i, c in enumerate(num):
        if c in seen:
            continue
        for other in num[i + 1:]:
            if other in seen:
                continue
            if df[c].equals(df[other]):
                drop_dup.append(other)
                seen.add(other)
    df = df.drop(columns=drop_dup)

    # 5. de-duplicate rows (features + label)
    num = [c for c in df.select_dtypes(include="number").columns]
    n_dup = int(df.duplicated(subset=num + ["label"]).sum())
    df = df.drop_duplicates(subset=num + ["label"]).reset_index(drop=True)

    # 6. conflicting-label rows: identical features, different label -> drop both
    conf_mask = df.duplicated(subset=num, keep=False)
    n_conf = int(conf_mask.sum())
    df = df[~conf_mask].reset_index(drop=True)

    df["y"] = (df["label"] != "BENIGN").astype(np.int8)

    log = {"rows_in": n_in, "rows_out": len(df),
           "dropped_duplicates": n_dup, "dropped_conflicting": n_conf,
           "dropped_id_columns": dropped_id,
           "dropped_constant_columns": constant,
           "dropped_exact_duplicate_columns": drop_dup}
    return df, log


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All numeric feature columns (excluding label/capture/block/y)."""
    return [c for c in df.select_dtypes(include="number").columns
            if c not in ("y",)]


def leakage_audit(train_df: pd.DataFrame, feats: list[str], y: np.ndarray) -> pd.DataFrame:
    """Per-feature leakage audit: single-feature ROC-AUC -> decision keep / keep (flagged) / drop."""
    rows = []
    for c in feats:
        x = train_df[c].fillna(0).to_numpy()
        if np.nanmax(x) == np.nanmin(x):
            rows.append({"feature": c, "single_feature_AUC": 0.0, "decision": "drop", "reason": "constant"})
            continue
        try:
            auc = roc_auc_score(y, x)
            if auc < 0.5:
                auc = roc_auc_score(y, -x)
        except ValueError:
            auc = 0.5
        if auc >= 0.98:
            decision, reason = "keep (flagged)", "near-perfect single-feature shortcut"
        else:
            decision, reason = "keep", ""
        rows.append({"feature": c, "single_feature_AUC": round(float(auc), 4),
                     "decision": decision, "reason": reason})
    return pd.DataFrame(rows).sort_values("single_feature_AUC", ascending=False)


def high_correlation_pairs(df: pd.DataFrame, feats: list[str], threshold: float = 0.99, top: int = 25) -> pd.DataFrame:
    """Top highly-correlated feature pairs (for the leakage audit)."""
    c = df[feats].corr().abs()
    pairs = []
    cols = feats
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = c.iloc[i, j]
            if rho >= threshold:
                pairs.append({"a": cols[i], "b": cols[j], "rho": round(float(rho), 6)})
    return pd.DataFrame(pairs).sort_values("rho", ascending=False).head(top)
