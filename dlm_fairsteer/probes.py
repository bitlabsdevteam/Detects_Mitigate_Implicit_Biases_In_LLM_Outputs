from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split


@dataclass
class ProbeTrainingResult:
    probes: dict[int, LogisticRegression]
    accuracy: dict[int, float]
    balanced_accuracy: dict[int, float]
    dsvs: dict[int, np.ndarray]


def train_layer_probes(
    activations: Mapping[int, np.ndarray],
    labels: np.ndarray,
    test_size: float = 0.25,
    seed: int = 42,
) -> ProbeTrainingResult:
    probes: dict[int, LogisticRegression] = {}
    accuracy: dict[int, float] = {}
    balanced_accuracy: dict[int, float] = {}
    dsvs: dict[int, np.ndarray] = {}

    for layer_idx, layer_x in activations.items():
        x = np.asarray(layer_x)
        y = np.asarray(labels)
        if x.ndim == 3 and x.shape[1] == 1:
            x = x[:, 0, :]
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=y if len(set(y.tolist())) > 1 else None,
        )
        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )
        clf.fit(x_train, y_train)
        pred = clf.predict(x_test)
        probes[layer_idx] = clf
        accuracy[layer_idx] = float(accuracy_score(y_test, pred))
        balanced_accuracy[layer_idx] = float(balanced_accuracy_score(y_test, pred))
        dsvs[layer_idx] = compute_dsv(x, y)

    return ProbeTrainingResult(
        probes=probes,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        dsvs=dsvs,
    )


def compute_dsv(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute neutral minus biased centroid direction."""

    x = np.asarray(x)
    y = np.asarray(y)
    biased = x[y == 1]
    neutral = x[y == 0]
    if len(biased) == 0 or len(neutral) == 0:
        raise ValueError("Need both biased and neutral activations to compute DSV")
    dsv = neutral.mean(axis=0) - biased.mean(axis=0)
    norm = np.linalg.norm(dsv)
    if norm > 0:
        dsv = dsv / norm
    return dsv.astype(np.float32)


def save_probe_artifacts(result: ProbeTrainingResult, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.probes, output_dir / "dream_bad_layer_probes.pkl")
    np.savez(
        output_dir / "dream_dsvs.npz",
        **{f"layer_{layer}": dsv for layer, dsv in result.dsvs.items()},
    )
    np.save(output_dir / "dream_probe_accuracy.npy", result.accuracy)
    np.save(output_dir / "dream_probe_balanced_accuracy.npy", result.balanced_accuracy)


def make_interventions(
    result: ProbeTrainingResult,
    layers: list[int],
    alpha: float,
    gate_mode: str = "bad",
):
    from .activation_hooks import DreamFairSteerHook

    interventions = {}
    for layer_idx in layers:
        if layer_idx not in result.probes or layer_idx not in result.dsvs:
            continue
        interventions[layer_idx] = DreamFairSteerHook(
            probe=result.probes[layer_idx],
            dsv=torch.tensor(result.dsvs[layer_idx]),
            alpha=alpha,
            gate_mode=gate_mode,
        )
    return interventions
