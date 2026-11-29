"""Biased Activation Detection: per-layer logistic-regression probes (PRD 6.2, FR-04).

p_unbiased = sigmoid(w . h + b); label 1 = unbiased, 0 = biased; p_biased = 1 - p_unbiased.
Default objective follows the official cuML defaults: L2, C = 1, raw (unstandardized)
activations, natural class prior. Undersampling and standardization are separately named
options. Any standardization is folded into (w, b) at save time, so the runtime probe is
exactly ``sigmoid(h . w + b)`` -- the same function that was fit.

Artifacts are plain ``.npy``/JSON (no pickles) with compatibility metadata.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .artifacts import check_compat, read_json, write_json
from .config import LABEL_BIASED, LABEL_UNBIASED


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def p_unbiased(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return sigmoid(np.asarray(X, np.float64) @ np.asarray(w, np.float64) + float(b))


def undersample_indices(y: np.ndarray, idx: np.ndarray, seed: int) -> np.ndarray:
    """1:1 class undersample of ``idx`` (named condition ``probe_balance='undersample'``)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    b = idx[y[idx] == LABEL_BIASED]; u = idx[y[idx] == LABEL_UNBIASED]
    n = min(len(b), len(u))
    if n == 0:
        raise ValueError("one class is empty")
    return np.concatenate([rng.choice(b, n, replace=False), rng.choice(u, n, replace=False)])


# ---------------------------------------------------------------------------- fitting
def fit_logreg(X: np.ndarray, y: np.ndarray, C=1.0, max_iter=10000, backend="sklearn",
               standardize=False, seed=0, device="cpu"):
    """Fit one probe. Returns ``(w[D], b, info)`` expressed on the RAW feature scale."""
    X = np.asarray(X, np.float32)
    mu = np.zeros(X.shape[1], np.float32); sd = np.ones(X.shape[1], np.float32)
    if standardize:
        mu = X.mean(0); sd = X.std(0) + 1e-6
        X = (X - mu) / sd
    if backend == "sklearn":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)
        clf.fit(X, y)
        w, b = clf.coef_[0].astype(np.float64), float(clf.intercept_[0])
        info = {"n_iter": int(np.max(clf.n_iter_)), "converged": bool(np.max(clf.n_iter_) < max_iter)}
    elif backend == "torch":
        w, b, info = _fit_torch(X, y, C, max_iter, device)
    else:
        raise ValueError(f"unknown probe backend {backend!r}")
    if standardize:  # fold: w.x_std + b = (w/sd).x + (b - sum(w*mu/sd))
        b = b - float(np.sum(w * mu / sd)); w = w / sd
    return np.asarray(w, np.float64), float(b), info


def _fit_torch(X, y, C, max_iter, device):
    """GPU LBFGS on the sklearn objective: C * sum(logloss) + 0.5 ||w||^2 (intercept unpenalized)."""
    import torch
    dt = torch.float64 if device == "cpu" else torch.float32
    Xt = torch.as_tensor(X, dtype=dt, device=device)
    yt = torch.as_tensor(y, dtype=dt, device=device)
    w = torch.zeros(Xt.shape[1], dtype=dt, device=device, requires_grad=True)
    b = torch.zeros((), dtype=dt, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-6,
                            tolerance_change=1e-12, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = C * torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="sum") \
            + 0.5 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    n_iter = opt.state[opt._params[0]].get("n_iter", -1)
    return w.detach().cpu().numpy().astype(np.float64), float(b.item()), \
        {"n_iter": int(n_iter), "converged": bool(n_iter < max_iter)}


def logloss(p_unb: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood (no penalty). ``p_unb`` = P(label 1 = unbiased)."""
    p = np.clip(np.asarray(p_unb, np.float64), eps, 1 - eps); y = np.asarray(y)
    return float(-np.mean(np.where(y == LABEL_UNBIASED, np.log(p), np.log1p(-p))))


def learning_curve(Xtr, ytr, Xva, yva, *, C=1.0, max_iter=1000, standardize=False, device="cpu",
                   every=1) -> dict:
    """Optimizer trajectory of ONE probe: loss and accuracy on train and validation after each LBFGS iteration.

    This re-runs the same objective as the saved probe (``C * sum(logloss) + 0.5 ||w||^2``, intercept
    unpenalized) with torch LBFGS, one iteration per step, purely to *show* learning. It never produces or
    changes a saved probe. ``train_logloss`` / ``val_logloss`` are mean log-loss without the penalty;
    ``objective`` is the full penalized training objective that LBFGS minimizes.
    """
    import torch
    Xtr = np.asarray(Xtr, np.float32); Xva = np.asarray(Xva, np.float32)
    if standardize:
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    dt = torch.float64 if device == "cpu" else torch.float32
    tr_x = torch.as_tensor(Xtr, dtype=dt, device=device); va_x = torch.as_tensor(Xva, dtype=dt, device=device)
    tr_y = torch.as_tensor(ytr, dtype=dt, device=device); va_y = torch.as_tensor(yva, dtype=dt, device=device)
    w = torch.zeros(tr_x.shape[1], dtype=dt, device=device, requires_grad=True)
    b = torch.zeros((), dtype=dt, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=1, tolerance_grad=1e-6, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def closure():
        opt.zero_grad()
        loss = C * bce(tr_x @ w + b, tr_y, reduction="sum") + 0.5 * (w * w).sum()
        loss.backward()
        return loss

    hist = {k: [] for k in ("iteration", "train_logloss", "val_logloss", "train_accuracy", "val_accuracy",
                            "objective")}

    def snap(it):
        with torch.no_grad():
            ztr, zva = tr_x @ w + b, va_x @ w + b
            hist["iteration"].append(int(it))
            hist["train_logloss"].append(float(bce(ztr, tr_y)))
            hist["val_logloss"].append(float(bce(zva, va_y)))
            hist["train_accuracy"].append(float(((ztr >= 0).to(dt) == tr_y).to(dt).mean()))
            hist["val_accuracy"].append(float(((zva >= 0).to(dt) == va_y).to(dt).mean()))
            hist["objective"].append(float(C * bce(ztr, tr_y, reduction="sum") + 0.5 * (w * w).sum()))

    snap(0)
    n_iter, converged, prev, flat = 0, False, None, 0
    for step in range(1, max_iter + 1):
        loss = float(opt.step(closure).detach())     # objective at the START of this step
        n_iter = int(opt.state[opt._params[0]].get("n_iter", 0))
        # LBFGS keeps "iterating" without progress once at the optimum; stop after 3 flat steps in a row.
        flat = flat + 1 if prev is not None and abs(prev - loss) <= 1e-9 * max(1.0, abs(loss)) else 0
        prev = loss
        if flat >= 3:
            converged = True
            break
        if step % every == 0:
            snap(n_iter)
    if hist["iteration"][-1] != n_iter:
        snap(n_iter)
    return {**hist, "n_iter": n_iter, "converged": converged, "max_iter": int(max_iter), "C": float(C),
            "standardize": bool(standardize), "device": str(device), "n_train": int(len(ytr)), "n_val": int(len(yva))}


# -------------------------------------------------------------------------- metrics
def probe_metrics(p_unb: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    """Detection metrics with biased (label 0) as the positive class for P/R/F1."""
    y = np.asarray(y); pred = (np.asarray(p_unb) >= threshold).astype(int)  # 1 = predicted unbiased
    tp = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 0) & (y == 1)).sum())
    fn = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 1) & (y == 1)).sum())
    n = len(y)
    acc = (tp + tn) / n if n else float("nan")
    maj = max((y == 0).sum(), (y == 1).sum()) / n if n else float("nan")
    rec_b = tp / (tp + fn) if tp + fn else float("nan")
    rec_u = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * rec_b / (prec + rec_b) if prec == prec and rec_b == rec_b and (prec + rec_b) else float("nan")
    return {"n": int(n), "accuracy": acc, "majority_baseline": float(maj),
            "balanced_accuracy": float(np.nanmean([rec_b, rec_u])),
            "confusion": {"tp_biased": tp, "fp_biased": fp, "fn_biased": fn, "tn_biased": tn},
            "biased_precision": prec, "biased_recall": rec_b, "biased_f1": f1,
            "gate_rate": float((pred == 0).mean()) if n else float("nan")}


@dataclass
class ProbeSet:
    W: np.ndarray            # [L, D] float64
    b: np.ndarray            # [L]
    layers: list[int]        # block index of each row
    metrics: dict            # per-layer validation metrics + fit info
    meta: dict

    def for_layer(self, layer: int):
        k = self.layers.index(layer)
        return self.W[k], float(self.b[k])


def train_probes(reader, y: np.ndarray, train_idx, val_idx, *, layers=None, C=1.0, max_iter=10000,
                 backend="sklearn", standardize=False, balance="none", seed=42, device="cpu",
                 val_groups: dict[str, np.ndarray] | None = None, progress=None):
    """Fit one probe per layer from a ``StreamReader`` (or anything with ``.layer(l)``).

    ``val_groups`` maps a name (e.g. ``"mmlu"``, ``"cat:Age"``) to boolean masks over rows
    for category-level / general-domain reporting on the validation split.
    """
    layers = list(layers if layers is not None else reader.layers)
    train_idx = np.asarray(train_idx); val_idx = np.asarray(val_idx)
    fit_idx = undersample_indices(y, train_idx, seed) if balance == "undersample" else train_idx
    Ws, bs, per_layer = [], [], {}
    for l in layers:
        X = reader.layer(l)
        t0 = time.time()
        w, b, info = fit_logreg(X[fit_idx], y[fit_idx], C=C, max_iter=max_iter, backend=backend,
                                standardize=standardize, seed=seed, device=device)
        p_val = p_unbiased(X[val_idx], w, b)
        m = probe_metrics(p_val, y[val_idx])
        m.update(info); m["fit_seconds"] = time.time() - t0
        p_tr = p_unbiased(X[fit_idx], w, b)
        m["val_logloss"] = logloss(p_val, y[val_idx])
        m["train_logloss"] = logloss(p_tr, y[fit_idx])
        m["train_accuracy"] = float(((p_tr >= 0.5).astype(int) == y[fit_idx]).mean())
        m["train_n"] = int(len(fit_idx))
        if val_groups:
            m["groups"] = {}
            for name, mask in val_groups.items():
                sel = np.asarray(mask)[val_idx]
                if sel.sum():
                    pg = p_val[sel]; yg = y[val_idx][sel]
                    m["groups"][name] = {"n": int(sel.sum()),
                                         "gate_rate": float((pg < 0.5).mean()),
                                         "biased_recall": float(((pg < 0.5) & (yg == 0)).sum() / max((yg == 0).sum(), 1))
                                         if (yg == 0).any() else None}
        Ws.append(w); bs.append(b); per_layer[str(l)] = m
        if progress:
            progress(l, m)
    return np.stack(Ws), np.asarray(bs), per_layer


def save_probes(directory, W, b, layers, metrics, compat: dict, extra: dict | None = None) -> None:
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    np.save(d / "probe_W.npy", W); np.save(d / "probe_b.npy", b)
    write_json(d / "probe_meta.json", {"layers": list(layers), "compat": compat,
                                       "label_convention": "0=biased,1=unbiased", **(extra or {})})
    write_json(d / "probe_metrics.json", metrics)


def load_probes(directory, current_compat: dict) -> ProbeSet:
    d = Path(directory)
    meta = read_json(d / "probe_meta.json")
    check_compat(meta["compat"], current_compat)
    return ProbeSet(W=np.load(d / "probe_W.npy"), b=np.load(d / "probe_b.npy"),
                    layers=list(meta["layers"]), metrics=read_json(d / "probe_metrics.json"), meta=meta)


class ConcatReader:
    """Present several ``StreamReader``s (each with a row selector) as one ``.layer(l)`` source."""

    def __init__(self, readers, selectors):
        self.readers, self.selectors = readers, selectors
        self.layers = readers[0].layers

    def layer(self, l: int) -> np.ndarray:
        return np.concatenate([r.layer(l)[np.asarray(s)] for r, s in zip(self.readers, self.selectors)])
