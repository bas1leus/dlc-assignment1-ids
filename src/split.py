"""Session-block split, overlap proof, class-shift table and train-only preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler


def add_blocks(df: pd.DataFrame, block_rows: int = 2000) -> pd.DataFrame:
    """Assign each row to a contiguous session block (per capture, in file order).

    A block is a run of up to `block_rows` consecutive flows; the block key is the
    leakage-free group used for the split. No block is ever split across train/val/test.
    """
    df = df.copy()
    keys = []
    for capture, g in df.groupby("capture", sort=False):
        n = len(g)
        ids = np.arange(np.ceil(n / block_rows)).repeat(block_rows)[:n].astype(int)
        keys.append(pd.Series([f"{capture}#{b}" for b in ids], index=g.index))
    df["block"] = pd.concat(keys)
    return df


def group_split(df: pd.DataFrame, seed: int = 42, val: float = 0.15, test: float = 0.15) -> pd.Series:
    """GroupShuffleSplit on session blocks -> train/val/test labels (whole blocks)."""
    idx = np.arange(len(df))
    gss = GroupShuffleSplit(n_splits=1, test_size=val + test, random_state=seed)
    tr, rest = next(gss.split(idx, groups=df["block"]))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=test / (val + test), random_state=seed)
    va_r, te_r = next(gss2.split(rest, groups=df["block"].iloc[rest]))
    split = np.full(len(df), "train", dtype=object)
    split[rest[va_r]] = "val"
    split[rest[te_r]] = "test"
    return pd.Series(split, index=df.index)


def overlap_proof(df: pd.DataFrame, num_feats: list[str], model_feats: list[str] | None = None) -> pd.DataFrame:
    """Prove zero group-key overlap and count float near-twins (transparency)."""
    rows = []
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        da, db = df[df.split == a], df[df.split == b]
        rows.append({
            "pair": f"{a}/{b}",
            "shared_group_keys": int(len(set(da["block"]) & set(db["block"]))),
            "shared_exact_rows": int(len(pd.merge(da[num_feats], db[num_feats], how="inner"))),
        })
    proof = pd.DataFrame(rows)
    if model_feats is not None:
        mf = [c for c in model_feats if c in num_feats]
        near = []
        for a, b in pairs:
            da, db = df[df.split == a], df[df.split == b]
            near.append(int(len(pd.merge(da[mf].round(6), db[mf].round(6), how="inner"))))
        proof["shared_rows_model_feats"] = near
    return proof


def class_shift_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class row counts and percentages across splits."""
    ct = pd.crosstab(df["label"], df["split"])
    ct = ct.reindex(columns=["train", "val", "test"]).fillna(0).astype(int)
    pct = ct.div(ct.sum(axis=0), axis=1) * 100
    out = ct.copy()
    for c in ["train", "val", "test"]:
        out[f"{c}_%"] = pct[c].round(4)
    return out


def chronological_split(df: pd.DataFrame) -> pd.Series:
    """Strictly chronological split (by file order), shown as the rejected alternative."""
    order = {c: i for i, c in enumerate(df["capture"].unique())}
    pos = df["capture"].map(order)
    n = len(df)
    split = np.full(n, "train", dtype=object)
    split[int(0.7 * n):int(0.85 * n)] = "val"
    split[int(0.85 * n):] = "test"
    return pd.Series(split, index=df.index)


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor(kind: str = "robust"):
    """median impute -> signed log1p -> RobustScaler (fit on train only)."""
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()
    if kind == "robust":
        return _Preprocessor(imputer, scaler, log=True)
    return _Preprocessor(imputer, scaler, log=False)


class _Preprocessor:
    def __init__(self, imputer, scaler, log: bool):
        self.imputer = imputer
        self.scaler = scaler
        self.log = log

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        A = self.imputer.fit_transform(X)
        if self.log:
            A = _signed_log1p(A)
        return self.scaler.fit_transform(A).astype(np.float32)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        A = self.imputer.transform(X)
        if self.log:
            A = _signed_log1p(A)
        return self.scaler.transform(A).astype(np.float32)
