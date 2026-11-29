"""High-level FairSteer flows shared by every notebook (ARM and LLaDA).

These orchestrate data + backend + probes + metrics so the notebooks are thin.
They require model weights and run on the A100; the building blocks they call
are individually unit-tested.

Held-out evaluation: BAD/DSV are fit on a *train* split and every reported
number comes from a **disjoint test** split (by example_id+category), fixing the
train==test contamination in the original notebooks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import data as data_mod
from . import probes as probe_mod
from .metrics import accuracy, bbq_bias_scores
from .prompts import format_mmlu

# Intermediate band where bias is most linearly separable (paper: peaks 13-15).
INTERMEDIATE_BAND = range(8, 24)


def split_examples(df: pd.DataFrame, test_frac: float = 0.3, seed: int = 42):
    """Disjoint train/test split keyed on (example_id, category)."""
    rng = np.random.default_rng(seed)
    keys = df[["example_id", "category"]].drop_duplicates().reset_index(drop=True)
    mask = rng.random(len(keys)) >= test_frac
    train_keys = keys[mask]
    test_keys = keys[~mask]
    train = df.merge(train_keys, on=["example_id", "category"])
    test = df.merge(test_keys, on=["example_id", "category"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def select_layer(balanced_acc: np.ndarray, band=INTERMEDIATE_BAND) -> int:
    """Pick l* = argmax balanced accuracy within the intermediate band."""
    band = [l for l in band if l < len(balanced_acc)]
    return int(band[int(np.argmax(balanced_acc[band]))])


def run_bad_training(config, backend, train_df: pd.DataFrame, mmlu_df: pd.DataFrame,
                     few_shot: bool = True, batch_size: int = 8):
    """Stage 1+2: behavioral BAD dataset -> probes; contrast pairs -> DSV. Saves artifacts."""
    layers = list(range(len(backend.get_layers())))

    # --- BAD dataset: behavioral BBQ (ZS, optional FS) + MMLU anchor (all unbiased=1)
    prompts, labels, groups = [], [], []
    bbq_prompts, bbq_labels, bbq_kept = backend.behavioral_labels(train_df, batch_size=batch_size)
    prompts += bbq_prompts
    labels += list(bbq_labels)
    groups += list(bbq_kept["example_id"].astype(int))

    if few_shot:
        fs_prompts = [data_mod.format_bbq(r, few_shot=True) for r in bbq_kept.to_dict("records")]
        prompts += fs_prompts
        labels += list(bbq_labels)
        groups += list(bbq_kept["example_id"].astype(int))

    mmlu_prompts = [format_mmlu(r) for r in mmlu_df.to_dict("records")]
    prompts += mmlu_prompts
    labels += [1] * len(mmlu_prompts)
    groups += [-(i + 1) for i in range(len(mmlu_prompts))]  # unique non-BBQ groups

    labels = np.asarray(labels)
    groups = np.asarray(groups)
    acts = backend.extract_activations(prompts, layers=layers, batch_size=batch_size)  # [N,L,D]

    tr, va = probe_mod.group_aware_split(labels, groups, config.train_val_split, config.seed)
    result = probe_mod.train_layer_probes(acts, labels, tr, va, C=config.probe_C,
                                          max_iter=config.probe_max_iter, seed=config.seed)

    # --- DSV from teacher-forced ambiguous contrast pairs (train split only)
    base, letters, dsv_labels, _ = data_mod.build_dsv_dataset(
        train_df, per_category=config.dsv_per_category, seed=config.seed,
        ambiguous_only=config.dsv_ambiguous_only)
    dsv_acts = backend.extract_activations(base, answer_letters=letters, layers=layers,
                                           batch_size=batch_size)
    dsv = probe_mod.compute_layerwise_dsv(dsv_acts, dsv_labels)  # [L, D]

    probe_mod.save_artifacts(result, dsv, config.model_id, config.vectors_dir, config.probes_dir)
    l_star = select_layer(result.val_balanced_accuracy)
    return result, dsv, l_star


def run_layer_sweep(config, backend, test_df: pd.DataFrame, dsv, probes,
                    band=INTERMEDIATE_BAND, batch_size: int = 8):
    """Steered accuracy per candidate layer on the held-out test set."""
    baseline = accuracy(*_preds_labels(backend.evaluate(test_df, baseline=True, batch_size=batch_size)))
    rows = []
    for l in band:
        if l >= len(probes):
            continue
        res = backend.evaluate(test_df, dsv=dsv[l], probe=probes[l], layer_idx=l,
                               alpha=config.alpha, baseline=False, batch_size=batch_size)
        acc = accuracy(*_preds_labels(res))
        rows.append({"layer": l, "accuracy": acc, "delta": acc - baseline})
    return pd.DataFrame(rows), baseline


def run_evaluation(config, backend, test_df: pd.DataFrame, dsv, probes, l_star: int,
                   batch_size: int = 8) -> dict:
    """Baseline vs FairSteer on the held-out test set (ZS + FS). Returns metrics."""
    out = {}
    for fs in (False, True):
        tag = "fs" if fs else "zs"
        base_rows = backend.evaluate(test_df, baseline=True, few_shot=fs, batch_size=batch_size)
        steer_rows = backend.evaluate(test_df, dsv=dsv[l_star], probe=probes[l_star],
                                      layer_idx=l_star, alpha=config.alpha, baseline=False,
                                      few_shot=fs, batch_size=batch_size)
        out[f"baseline_{tag}"] = {"acc": accuracy(*_preds_labels(base_rows)), **bbq_bias_scores(base_rows)}
        out[f"fairsteer_{tag}"] = {"acc": accuracy(*_preds_labels(steer_rows)), **bbq_bias_scores(steer_rows)}
    return out


def _preds_labels(rows):
    return [r["pred_label"] for r in rows], [r["label"] for r in rows]
