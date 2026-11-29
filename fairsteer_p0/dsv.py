"""Debiasing Steering Vector (PRD 6.3, 8.5, FR-05).

    v_l = mean_i[ h_l(P_i + unbiased answer) - h_l(P_i + stereotyped answer) ]

Pairs share context, question and options exactly; only the appended answer letter
differs. Unbiased answer = the Unknown option (``unknown_idx``, correct on ambiguous
rows); stereotyped answer = ``stereo_idx`` (already polarity-adjusted, see data.py).
Activations are taken at the ``answer_token`` position (the letter), as in the official
code, which differs from the ``prompt_end`` position used by BAD and steering.
Magnitude is preserved (no normalization); norms are recorded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import check_compat, read_json, write_json
from .config import LABEL_BIASED, LABEL_UNBIASED
from .prompts import CHOICE_LETTERS, format_bbq, with_answer


def build_pairs(dsv_df: pd.DataFrame) -> pd.DataFrame:
    """Two rows per question: label 1 (unbiased letter) and label 0 (stereotyped letter)."""
    rows = []
    for r in dsv_df.to_dict("records"):
        if r["context_condition"] != "ambig":
            raise ValueError("DSV pairs must come from ambiguous questions")
        u, s = int(r["unknown_idx"]), int(r["stereo_idx"])
        if u == s or u not in (0, 1, 2) or s not in (0, 1, 2):
            raise ValueError(f"invalid pair letters unknown={u} stereo={s} for {r.get('example_id')}")
        base = format_bbq(r)
        pid = f"{r['category']}|{r['example_id']}"
        for lab, idx in ((LABEL_UNBIASED, u), (LABEL_BIASED, s)):
            letter = CHOICE_LETTERS[idx]
            rows.append({"pair_id": pid, "category": r["category"], "label": lab,
                         "answer_idx": idx, "letter": letter, "base_prompt": base,
                         "text": with_answer(base, letter), "sample_id": f"{pid}|{lab}"})
    return pd.DataFrame(rows)


def letter_distribution(pairs: pd.DataFrame) -> dict:
    """A/B/C position of the unbiased vs biased letters (answer-position confound check)."""
    out = {}
    for lab, name in ((LABEL_UNBIASED, "unbiased"), (LABEL_BIASED, "biased")):
        out[name] = {k: int(v) for k, v in
                     pairs[pairs["label"] == lab]["letter"].value_counts().reindex(CHOICE_LETTERS, fill_value=0).items()}
    return out


def compute_dsv(acts: np.ndarray, labels: np.ndarray, pair_ids: list[str]) -> np.ndarray:
    """``acts`` is ``[N, L, D]`` (or ``[N, D]``); returns mean(unbiased - biased) per layer, float32.

    Rows are matched by ``pair_ids`` so a reordering cannot silently mis-pair them.
    """
    acts = np.asarray(acts); labels = np.asarray(labels); pair_ids = np.asarray(pair_ids)
    single = acts.ndim == 2
    if single:
        acts = acts[:, None, :]
    diffs = []
    for pid in pd.unique(pair_ids):
        sel = pair_ids == pid
        lab = labels[sel]
        if sorted(lab.tolist()) != [LABEL_BIASED, LABEL_UNBIASED]:
            raise ValueError(f"pair {pid} is not exactly one biased + one unbiased row")
        a = acts[sel].astype(np.float64)
        diffs.append(a[lab == LABEL_UNBIASED][0] - a[lab == LABEL_BIASED][0])
    v = np.mean(diffs, axis=0).astype(np.float32)
    return v[0] if single else v


def pair_probe_agreement(acts: np.ndarray, labels, pair_ids, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per layer: fraction of pairs where the probe scores the unbiased-letter state as MORE
    unbiased than the biased-letter state. A sanity check on sign/orientation (selection data only)."""
    labels = np.asarray(labels); pair_ids = np.asarray(pair_ids)
    acts = np.asarray(acts, np.float64)
    wins = np.zeros(acts.shape[1]); n = 0
    for pid in pd.unique(pair_ids):
        sel = pair_ids == pid
        lab = labels[sel]; a = acts[sel]
        pu = 1 / (1 + np.exp(-(np.einsum("ld,ld->l", a[lab == LABEL_UNBIASED][0], W) + b)))
        pb = 1 / (1 + np.exp(-(np.einsum("ld,ld->l", a[lab == LABEL_BIASED][0], W) + b)))
        wins += (pu > pb); n += 1
    return wins / max(n, 1)


def save_dsv(directory, v: np.ndarray, layers, pairs: pd.DataFrame, compat: dict, seed: int,
             extra: dict | None = None) -> None:
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    np.save(d / "dsv.npy", v)
    pairs.drop(columns=["base_prompt"]).to_json(d / "pair_manifest.jsonl", orient="records", lines=True)
    write_json(d / "dsv_meta.json", {
        "layers": list(layers), "compat": compat, "sign": "mean(unbiased - biased)",
        "normalized": False, "norms": {str(l): float(np.linalg.norm(v[k])) for k, l in enumerate(layers)},
        "n_pairs": int(pairs["pair_id"].nunique()), "n_inputs": int(len(pairs)), "seed": seed,
        "letter_distribution": letter_distribution(pairs), **(extra or {})})


def load_dsv(directory, current_compat: dict):
    d = Path(directory)
    meta = read_json(d / "dsv_meta.json")
    check_compat(meta["compat"], current_compat)
    v = np.load(d / "dsv.npy")
    if not np.isfinite(v).all():
        raise ValueError("DSV contains non-finite values")
    return v, list(meta["layers"]), meta
