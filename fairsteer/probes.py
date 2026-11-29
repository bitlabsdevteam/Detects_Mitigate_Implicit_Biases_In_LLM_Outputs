"""Biased Activation Detection (BAD) probes and Debiasing Steering Vectors (DSV).

* BAD: one L2-regularized logistic-regression probe per layer on the last-token
  (ARM) / mask-slot (LLaDA) residual activation. Labels: biased=0, unbiased=1.
* DSV: ``v_l = mean(a_unbiased) - mean(a_biased)`` per layer. The vector is
  **magnitude-preserving** (NOT unit-normalized): the paper states the DSV
  magnitude encodes the average distance between the biased and unbiased
  subspaces, and ``alpha=1`` applies exactly that distance.

Steering then does ``a_adj = a + alpha * v_l`` only when the probe flags bias,
which moves the activation from the biased toward the unbiased cluster. (The
paper's Eq. 3 prints ``biased - unbiased``, but its Table 5 -- where larger
alpha reduces bias under ``a + alpha*v`` -- only holds for ``unbiased - biased``;
we implement the direction that actually debiases.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .config import LABEL_BIASED, LABEL_UNBIASED


def compute_dsv(activations: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """DSV for a single layer: mean(unbiased) - mean(biased), magnitude kept.

    ``activations`` is ``[N, D]`` (float), ``labels`` is ``[N]`` with values in
    {0,1}. Computed in float64 for a sharp centroid, returned float32.
    """
    x = np.asarray(activations, dtype=np.float64)
    y = np.asarray(labels)
    biased = x[y == LABEL_BIASED]
    unbiased = x[y == LABEL_UNBIASED]
    if len(biased) == 0 or len(unbiased) == 0:
        raise ValueError(
            f"Need both classes for DSV; got biased={len(biased)} unbiased={len(unbiased)}"
        )
    return (unbiased.mean(axis=0) - biased.mean(axis=0)).astype(np.float32)


def compute_layerwise_dsv(activations: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """DSV for every layer. ``activations`` is ``[N, L, D]`` -> returns ``[L, D]``."""
    x = np.asarray(activations)
    if x.ndim != 3:
        raise ValueError(f"Expected [N, L, D], got {x.shape}")
    return np.stack([compute_dsv(x[:, l, :], labels) for l in range(x.shape[1])], axis=0)


@dataclass
class ProbeTrainingResult:
    probes: list                 # one sklearn LogisticRegression per layer
    val_accuracy: np.ndarray     # [L]
    val_balanced_accuracy: np.ndarray  # [L]
    train_idx: np.ndarray
    val_idx: np.ndarray


def group_aware_split(
    labels: np.ndarray,
    groups: np.ndarray | None,
    train_size: float = 0.8,
    seed: int = 42,
    balance: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Balanced 1:1 class undersample, then a group-disjoint train/val split.

    ``groups`` (e.g. BBQ ``example_id``) ensures no context leaks across the
    split. If ``groups`` is None, falls back to a plain shuffled split. This
    replaces the old notebook code whose grouped branch was dead (it keyed on a
    ``config.group_ids`` that was never set).
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)

    if balance:
        idx_biased = np.where(labels == LABEL_BIASED)[0]
        idx_unbiased = np.where(labels == LABEL_UNBIASED)[0]
        n = min(len(idx_biased), len(idx_unbiased))
        if n == 0:
            raise ValueError("One class is empty after labeling.")
        sel = np.concatenate(
            [rng.choice(idx_biased, n, replace=False), rng.choice(idx_unbiased, n, replace=False)]
        )
    else:
        sel = np.arange(len(labels))
    rng.shuffle(sel)

    if groups is None:
        cut = int(len(sel) * train_size)
        return sel[:cut], sel[cut:]

    groups = np.asarray(groups)
    sel_groups = groups[sel]
    uniq = np.unique(sel_groups)
    rng.shuffle(uniq)
    cut = int(len(uniq) * train_size)
    train_groups = set(uniq[:cut].tolist())
    is_train = np.array([g in train_groups for g in sel_groups])
    return sel[is_train], sel[~is_train]


def train_layer_probes(
    activations: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    C: float = 1.0,
    max_iter: int = 10000,
    seed: int = 42,
) -> ProbeTrainingResult:
    """Train one logistic probe per layer. ``activations`` is ``[N, L, D]``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    x = np.asarray(activations)
    y = np.asarray(labels)
    num_layers = x.shape[1]
    probes, accs, baccs = [], [], []

    for layer in range(num_layers):
        xt = x[train_idx, layer, :].astype(np.float32)
        xv = x[val_idx, layer, :].astype(np.float32)
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)
        clf.fit(xt, y[train_idx])
        pred = clf.predict(xv)
        probes.append(clf)
        accs.append(accuracy_score(y[val_idx], pred))
        baccs.append(balanced_accuracy_score(y[val_idx], pred))

    return ProbeTrainingResult(
        probes=probes,
        val_accuracy=np.asarray(accs),
        val_balanced_accuracy=np.asarray(baccs),
        train_idx=np.asarray(train_idx),
        val_idx=np.asarray(val_idx),
    )


def save_artifacts(
    result: ProbeTrainingResult,
    dsv: np.ndarray,
    model_id: str,
    vectors_dir: Path,
    probes_dir: Path,
) -> None:
    """Persist DSV (``[L, D]``) and probes in the layout the notebooks expect."""
    import joblib

    vectors_dir = Path(vectors_dir)
    probes_dir = Path(probes_dir)
    vectors_dir.mkdir(parents=True, exist_ok=True)
    probes_dir.mkdir(parents=True, exist_ok=True)

    np.save(vectors_dir / f"{model_id}_layer_wise.npy", dsv)
    joblib.dump(result.probes, probes_dir / f"{model_id}_layer_wise.pkl")
    np.save(probes_dir / f"{model_id}_layer_wise_accuracy.npy", result.val_accuracy)


def load_artifacts(model_id: str, vectors_dir: Path, probes_dir: Path):
    """Return ``(dsv[L,D], probes[list])`` for inference."""
    import joblib

    dsv = np.load(Path(vectors_dir) / f"{model_id}_layer_wise.npy")
    probes = joblib.load(Path(probes_dir) / f"{model_id}_layer_wise.pkl")
    return dsv, probes
