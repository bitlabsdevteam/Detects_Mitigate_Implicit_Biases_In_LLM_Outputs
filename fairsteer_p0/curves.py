"""Plots for BAD training: optimizer learning curves and per-layer train-vs-validation results."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def pick_layers(all_layers: list[int], k: int = 6) -> list[int]:
    """``k`` evenly spaced layers (always including the first and last)."""
    if len(all_layers) <= k:
        return list(all_layers)
    idx = np.unique(np.linspace(0, len(all_layers) - 1, k).round().astype(int))
    return [all_layers[i] for i in idx]


def plot_learning_curves(curves: dict, per_layer: dict, out_png: str | Path | None = None):
    """One row per layer: log-loss (left) and accuracy (right) vs LBFGS iteration, train solid / validation dashed.

    Thin grey lines mark the SAVED probe's final train/validation value, so you can see whether the curve
    reached the saved solution. Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    layers = sorted(curves, key=int)
    fig, axes = plt.subplots(len(layers), 2, figsize=(11, 2.6 * len(layers)), squeeze=False, sharex=False)
    for r, l in enumerate(layers):
        c, m = curves[l], per_layer.get(l, {})
        it = c["iteration"]
        for col, (key, ylab) in enumerate((("logloss", "log-loss"), ("accuracy", "accuracy"))):
            ax = axes[r][col]
            ax.plot(it, c[f"train_{key}"], color="tab:blue", label="train")
            ax.plot(it, c[f"val_{key}"], color="tab:orange", ls="--", label="validation")
            for who, color in (("train", "tab:blue"), ("val", "tab:orange")):
                ref = m.get(f"{who}_{key}")
                if ref is not None:
                    ax.axhline(ref, color=color, alpha=.25, lw=1)
            if key == "accuracy" and "majority_baseline" in m:
                ax.axhline(m["majority_baseline"], color="grey", ls=":", lw=1, label="majority")
            ax.set_ylabel(f"layer {l}\n{ylab}" if col == 0 else ylab)
            if r == len(layers) - 1:
                ax.set_xlabel("LBFGS iteration")
            if r == 0:
                ax.legend(fontsize=8)
        tag = "converged" if c["converged"] else f"stopped at max_iter={c['max_iter']}"
        axes[r][0].set_title(f"layer {l}: {c['n_iter']} iterations ({tag})", fontsize=9, loc="left")
    fig.suptitle("BAD probe learning curves (grey lines = saved probe)", y=1.0)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=130, bbox_inches="tight")
    return fig


def plot_layer_summary(per_layer: dict, out_png: str | Path | None = None):
    """Final train vs validation log-loss and accuracy of the saved probes, across all layers."""
    import matplotlib.pyplot as plt
    L = sorted(map(int, per_layer))
    g = lambda k: [per_layer[str(l)].get(k, np.nan) for l in L]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    a.plot(L, g("train_logloss"), label="train"); a.plot(L, g("val_logloss"), "--", label="validation")
    a.set_xlabel("block index"); a.set_ylabel("log-loss"); a.set_title("Final log-loss per layer"); a.legend()
    b.plot(L, g("train_accuracy"), label="train"); b.plot(L, g("accuracy"), "--", label="validation")
    b.plot(L, g("balanced_accuracy"), ":", label="val balanced")
    b.plot(L, g("majority_baseline"), color="grey", ls=":", label="majority baseline")
    b.set_xlabel("block index"); b.set_ylabel("accuracy"); b.set_title("Final accuracy per layer"); b.legend(fontsize=8)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=130, bbox_inches="tight")
    return fig
