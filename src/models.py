"""Residual MLP (pre-LayerNorm), class-imbalance losses, and baseline tuners."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- MLP
class ResidualBlock(nn.Module):
    def __init__(self, width: int, hidden: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, width), nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))  # pre-norm residual + skip


class FlowMLP(nn.Module):
    def __init__(self, in_dim: int, width: int = 128, hidden: int = 256,
                 n_blocks: int = 2, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, width), nn.GELU())
        self.blocks = nn.ModuleList([ResidualBlock(width, hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(1)


class FocalBCE(nn.Module):
    """Focal loss on top of BCE-with-logits (focuses on hard / minority examples)."""
    def __init__(self, gamma: float = 2.0, pos_weight: float | None = None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = (1 - p_t) ** self.gamma * bce
        if self.pos_weight is not None:
            loss = loss * (self.pos_weight * targets + (1 - targets))
        return loss.mean()


def make_loss(name: str, pos_weight: float):
    """weighted_bce (sqrt-damped pos_weight) or focal."""
    if name == "focal":
        return FocalBCE(gamma=2.0, pos_weight=pos_weight)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))


@torch.no_grad()
def predict_mlp(model, X, batch=16384):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))))
    return torch.cat(out).numpy()


def train_mlp(Xtr, ytr, Xva, yva, cfg: dict, verbose=True):
    """Residual MLP with cosine-annealed AdamW; early stopping on validation PR-AUC."""
    seed = cfg["seed"]
    set_seed(seed)
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    pos_weight = (n_neg / max(n_pos, 1)) ** 0.5  # sqrt damping
    loss_name = cfg.get("loss", "weighted_bce")

    model = FlowMLP(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = make_loss(loss_name, pos_weight)

    epochs = cfg["max_epochs"]
    batch = cfg["batch_size"]
    spe = max(1, int(np.ceil(len(Xtr) / batch)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * spe)

    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr.astype(np.float32))
    Xva_t = torch.from_numpy(Xva)

    g = torch.Generator().manual_seed(seed)
    best_ap, bad, best_state = -1.0, 0, None
    hist = []
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            tr_loss = float(loss_fn(model(Xt), yt))
            va_loss = float(loss_fn(model(Xva_t), torch.from_numpy(yva.astype(np.float32))))
        ap = float(average_precision_score(yva, predict_mlp(model, Xva)))
        hist.append({"epoch": ep + 1, "train_loss": tr_loss, "val_loss": va_loss, "val_PR-AUC": ap})
        if verbose:
            print(f"    epoch {ep+1:02d}: val PR-AUC={ap:.4f} val_loss={va_loss:.4f}")
        if ap > best_ap:
            best_ap, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                if verbose:
                    print(f"    early stop at epoch {ep+1}")
                break

    model.load_state_dict(best_state)
    return model, hist, time.time() - t0


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- baselines
def tune_logreg(Xtr, ytr, Xva, yva, Cs=(0.001, 0.01, 0.1, 1.0, 10.0)):
    grid, best = [], None
    for c in Cs:
        t0 = time.time()
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=0).fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        grid.append({"C": c, "val_PR-AUC": round(ap, 6), "train_s": round(time.time() - t0, 2)})
        if best is None or ap > best[1]:
            best = ({"C": c}, ap)
    return best[0], grid


HGB_GRID = [
    {"max_depth": 6, "learning_rate": 0.05, "min_samples_leaf": 20, "l2_regularization": 1.0},
    {"max_depth": 6, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 1.0},
    {"max_depth": None, "learning_rate": 0.15, "min_samples_leaf": 100, "l2_regularization": 1.0},
]


def tune_hgb(Xtr, ytr, Xva, yva, grid=None):
    grid = grid or HGB_GRID
    rows, best = [], None
    for p in grid:
        t0 = time.time()
        m = HistGradientBoostingClassifier(**p, max_iter=300, random_state=0).fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        rows.append({**p, "val_PR-AUC": round(ap, 6), "train_s": round(time.time() - t0, 2)})
        if best is None or ap > best[1]:
            best = (p, ap)
    return best[0], rows


def make_logreg(params, seed=0):
    return LogisticRegression(C=params["C"], class_weight="balanced", max_iter=2000, random_state=seed)


def make_hgb(params, seed=0):
    return HistGradientBoostingClassifier(**params, max_iter=300, random_state=seed)
