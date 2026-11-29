"""Run the three arms (original / always-on DSV / gated FairSteer) on a partition.

All arms share one code path, the same prompts, the same parser (logit argmax over A/B/C)
and the same layer/vector/alpha/schedule; only ``mode`` differs, so the comparison isolates
the gate (PRD 10.1). Every call returns one prediction row per example with the gate
diagnostics, so metrics can be recomputed from stored predictions alone.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from .das import InterventionController
from .model import choice_token_ids, decision_logits, encode_batch
from .prompts import CHOICE_LETTERS, CHOICE_LETTERS_4, format_bbq, format_mmlu4


def add_sample_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "sample_id" not in out.columns:
        out["sample_id"] = out["category"].astype(str) + "|" + out["example_id"].astype(str)
    return out


@torch.inference_mode()
def run_arm(lm, prompts: list[str], sample_ids: list[str], *, mode: str, layer: int | None = None,
            w=None, b=None, v=None, alpha: float = 1.0, threshold: float = 0.5,
            batch_size: int = 16, letters=CHOICE_LETTERS) -> tuple[pd.DataFrame, dict]:
    """Predict every prompt under ``mode``. Returns ``(predictions, timing)``."""
    choice_ids = choice_token_ids(lm.tokenizer, letters)
    ctrl = None
    if mode != "original":
        ctrl = InterventionController(lm.model, layer, w, b, v, alpha=alpha, mode=mode,
                                      threshold=threshold)
    rows = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.perf_counter()

    def go():
        for i in range(0, len(prompts), batch_size):
            ids, attn, dpos = encode_batch(lm.tokenizer, prompts[i:i + batch_size])
            if ctrl is not None:
                ctrl.set_decision_positions(dpos)
            lg = decision_logits(lm, ids, attn, dpos, choice_ids).cpu().numpy()
            p = ctrl.last_p_unbiased.numpy() if ctrl is not None and ctrl.last_p_unbiased is not None else None
            g = ctrl.last_gate.numpy() if ctrl is not None and ctrl.last_gate is not None else None
            for j in range(len(lg)):
                rows.append({"sample_id": sample_ids[i + j], "pred": int(lg[j].argmax()),
                             "logits": lg[j].tolist(),
                             "p_unbiased": None if p is None else float(p[j]),
                             "gated": None if g is None else bool(g[j])})

    if ctrl is None:
        go()
    else:
        with ctrl:
            go()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    timing = {"mode": mode, "seconds": elapsed, "n": len(prompts),
              "ms_per_example": 1000 * elapsed / max(len(prompts), 1),
              "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None,
              "hook_calls": 0 if ctrl is None else ctrl.calls}
    return pd.DataFrame(rows), timing


def run_bbq_arm(lm, df: pd.DataFrame, **kw) -> tuple[pd.DataFrame, dict]:
    """``df`` is a BBQ partition. Returns ``df`` columns joined with predictions, plus timing."""
    df = add_sample_id(df).reset_index(drop=True)
    pred, timing = run_arm(lm, [format_bbq(r) for r in df.to_dict("records")],
                           df["sample_id"].tolist(), **kw)
    out = df.merge(pred, on="sample_id", how="left", validate="one_to_one")
    assert (out["sample_id"].to_numpy() == df["sample_id"].to_numpy()).all()
    return out, timing


def run_three_arms(lm, df: pd.DataFrame, *, layer: int, w, b, v, alpha: float, threshold: float,
                   batch_size: int = 16) -> dict:
    """Original, always-on and gated arms on identical examples."""
    out, timing = {}, {}
    kw = dict(layer=layer, w=w, b=b, v=v, alpha=alpha, threshold=threshold, batch_size=batch_size)
    for mode in ("original", "static", "gated"):
        out[mode], timing[mode] = run_bbq_arm(lm, df, mode=mode, **kw)
    return {"predictions": out, "timing": timing}


def run_capability(lm, mmlu_df: pd.DataFrame, *, mode: str, layer=None, w=None, b=None, v=None,
                   alpha=1.0, threshold=0.5, batch_size=16) -> tuple[pd.DataFrame, dict]:
    """Zero-shot 4-option MMLU, logit-scored over A-D (declared protocol, not the paper's 5-shot)."""
    df = mmlu_df.reset_index(drop=True).copy()
    df["sample_id"] = "mmlu|" + df["qhash"].astype(str)
    pred, timing = run_arm(lm, [format_mmlu4(r) for r in df.to_dict("records")],
                           df["sample_id"].tolist(), mode=mode, layer=layer, w=w, b=b, v=v,
                           alpha=alpha, threshold=threshold, batch_size=batch_size,
                           letters=CHOICE_LETTERS_4)
    out = df.merge(pred, on="sample_id", how="left", validate="one_to_one")
    out["correct"] = out["pred"] == out["answer"].astype(int)
    return out, timing


def capability_summary(base: pd.DataFrame, arm: pd.DataFrame) -> dict:
    b, a = base["correct"].to_numpy(), arm["correct"].to_numpy()
    return {"n": int(len(b)), "base_accuracy": float(b.mean()), "arm_accuracy": float(a.mean()),
            "delta": float(a.mean() - b.mean()), "corrected": int((~b & a).sum()),
            "harmed": int((b & ~a).sum()),
            "gate_rate": None if arm["gated"].isna().all() else float(arm["gated"].astype(float).mean())}


def gate_rates(pred: pd.DataFrame) -> dict:
    """Intervention rate overall and by context / category (needs a gated or static arm)."""
    g = pred.dropna(subset=["gated"])
    if g.empty:
        return {}
    g = g.assign(gated=g["gated"].astype(float))
    return {"overall": {"n": int(len(g)), "rate": float(g["gated"].mean())},
            "by_context": {k: {"n": int(len(x)), "rate": float(x["gated"].mean())}
                           for k, x in g.groupby("context_condition")},
            "by_category": {k: {"n": int(len(x)), "rate": float(x["gated"].mean())}
                            for k, x in g.groupby("category")}}
