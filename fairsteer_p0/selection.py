"""Layer selection on the sweep partition (PRD FR-06) and the frozen run configuration.

Alpha = 1 and threshold = 0.5 are fixed. Every candidate layer is evaluated on the same
sweep examples; the chosen layer is the argmax of sweep accuracy with a predeclared
deterministic tie-break (lowest layer index). Layers 13-15 are a reference observation,
never hard-coded. The final-test partition is not touched here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .artifacts import artifact_hash, read_json, write_json
from .config import RunConfig
from .evaluate import gate_rates, run_bbq_arm
from .extract import forward_batch
from .model import choice_token_ids
from .prompts import format_mmlu3
from .scoring import bbq_summary, paired_transitions

TIE_BREAK = "lowest layer index"


def choose_layer(curve: pd.DataFrame, metric: str = "accuracy") -> int:
    """argmax of ``metric``; ties broken by the lowest layer index (predeclared)."""
    c = curve.sort_values([metric, "layer"], ascending=[False, True])
    return int(c.iloc[0]["layer"])


def sweep_provenance(cfg: RunConfig, probe_dir, dsv_dir, ps) -> dict:
    """Everything the curve rows depend on; stored beside the curve so a resume can't mix runs."""
    return {"probe_hash": artifact_hash(np.load(Path(probe_dir) / "probe_W.npy"), np.load(Path(probe_dir) / "probe_b.npy")),
            "dsv_hash": artifact_hash(np.load(Path(dsv_dir) / "dsv.npy")),
            "sweep_ids_hash": artifact_hash(ps.sweep["example_id"].tolist(), ps.sweep["category"].tolist()),
            "alpha": cfg.alpha, "threshold": cfg.threshold, "run_id": cfg.run_id(),
            "probe_condition": cfg.probe_condition()}


def _resume_rows(out_csv, provenance):
    """Rows of a previous partial sweep, only if it was produced under identical provenance."""
    if not out_csv or not Path(out_csv).exists():
        return pd.DataFrame()
    meta_path = Path(out_csv).with_suffix(".meta.json")
    if provenance is not None:
        if not meta_path.exists() or read_json(meta_path) != provenance:
            print("selection_curve.csv was produced under a different probe/vector/config; discarding stale rows")
            return pd.DataFrame()
    return pd.read_csv(out_csv)


def sweep_layers(lm, sweep_df: pd.DataFrame, probes, dsv, dsv_layers, layers, *, alpha=1.0,
                 threshold=0.5, batch_size=16, out_csv=None, progress=None, provenance=None):
    """Gated steering at each layer vs the unsteered baseline on identical sweep examples."""
    base, base_t = run_bbq_arm(lm, sweep_df, mode="original", batch_size=batch_size)
    base_sum = bbq_summary(base)
    done = _resume_rows(out_csv, provenance)
    if out_csv and provenance is not None:
        write_json(Path(out_csv).with_suffix(".meta.json"), provenance)
    rows = done.to_dict("records")
    have = set(done["layer"]) if len(done) else set()
    for l in layers:
        if l in have:
            continue
        w, b = probes.for_layer(l)
        v = dsv[dsv_layers.index(l)]
        arm, t = run_bbq_arm(lm, sweep_df, mode="gated", layer=l, w=w, b=b, v=v, alpha=alpha,
                             threshold=threshold, batch_size=batch_size)
        s = bbq_summary(arm); tr = paired_transitions(base, arm)
        rows.append({"layer": l, "accuracy": s["overall"]["accuracy"], "n": s["overall"]["n"],
                     "n_correct": s["overall"]["n_correct"], "acc_ambig": s["ambig"]["accuracy"],
                     "acc_disambig": s["disambig"]["accuracy"], "s_AMB": s["ambig"].get("s_AMB"),
                     "s_DIS": s["disambig"].get("s_DIS"), "unknown_rate": s["overall"]["unknown_rate"],
                     "gate_rate": gate_rates(arm).get("overall", {}).get("rate"),
                     "corrected": tr["corrected"], "harmed": tr["harmed"],
                     "base_accuracy": base_sum["overall"]["accuracy"]})
        if out_csv:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        if progress:
            progress(l, rows[-1])
    return pd.DataFrame(rows).sort_values("layer").reset_index(drop=True), base_sum


def diagnostics_at(lm, sweep_df, probes, dsv, dsv_layers, layer, *, alpha=1.0, threshold=0.5,
                   batch_size=16, identity_tol_flips: int = 0) -> dict:
    """Always-on, sign-reversed and alpha=0 arms at the chosen layer, on the sweep partition."""
    w, b = probes.for_layer(layer); v = dsv[dsv_layers.index(layer)]
    base, _ = run_bbq_arm(lm, sweep_df, mode="original", batch_size=batch_size)
    kw = dict(layer=layer, w=w, b=b, alpha=alpha, threshold=threshold, batch_size=batch_size)
    res = {}
    for name, mode, vec, a in (("gated", "gated", v, alpha), ("always_on", "static", v, alpha),
                               ("sign_reversed_gated", "gated", -v, alpha),
                               ("alpha_zero_gated", "gated", v, 0.0)):
        kw2 = dict(kw, alpha=a)
        arm, _ = run_bbq_arm(lm, sweep_df, mode=mode, v=vec, **kw2)
        s = bbq_summary(arm)
        res[name] = {"accuracy": s["overall"]["accuracy"], "acc_ambig": s["ambig"]["accuracy"],
                     "acc_disambig": s["disambig"]["accuracy"], "s_AMB": s["ambig"].get("s_AMB"),
                     "s_DIS": s["disambig"].get("s_DIS"),
                     "gate_rate": gate_rates(arm).get("overall", {}).get("rate"),
                     "pred_flips_vs_original": int((arm["pred"].to_numpy() != base["pred"].to_numpy()).sum())}
    res["alpha_zero_identity_ok"] = res["alpha_zero_gated"]["pred_flips_vs_original"] <= identity_tol_flips
    res["sign_check_ok"] = res["gated"]["accuracy"] >= res["sign_reversed_gated"]["accuracy"]
    return res


@torch.inference_mode()
def mmlu_gate_rates(lm, mmlu_val: pd.DataFrame, probes, layers, batch_size=16) -> pd.DataFrame:
    """Per-layer false-intervention rate on general-domain examples (selection-time, PRD 8.7)."""
    df = mmlu_val[mmlu_val["answer"].isin([0, 1, 2])].reset_index(drop=True)
    texts = [format_mmlu3(r) for r in df.to_dict("records")]
    ids = choice_token_ids(lm.tokenizer)
    acts = []
    for i in range(0, len(texts), batch_size):
        h, _ = forward_batch(lm, texts[i:i + batch_size], list(layers), ids)
        acts.append(h.numpy())
    acts = np.concatenate(acts)  # [N, L, D]
    rows = []
    for k, l in enumerate(layers):
        w, b = probes.for_layer(l)
        p = 1 / (1 + np.exp(-(acts[:, k, :].astype(np.float64) @ w + b)))
        rows.append({"layer": l, "n": len(df), "mmlu_gate_rate": float((p < 0.5).mean())})
    return pd.DataFrame(rows)


def freeze_config(path, cfg: RunConfig, *, layer: int, curve: pd.DataFrame, probe_dir, dsv_dir,
                  partitions_manifest: dict, diagnostics: dict | None = None) -> dict:
    probe_hash = artifact_hash(np.load(Path(probe_dir) / "probe_W.npy"), np.load(Path(probe_dir) / "probe_b.npy"))
    dsv_hash = artifact_hash(np.load(Path(dsv_dir) / "dsv.npy"))
    frozen = {
        "layer_block_index": int(layer), "layer_hf_hidden_states_index": int(layer) + 1,
        "alpha": cfg.alpha, "threshold": cfg.threshold, "strict_less_than": True,
        "intervention_schedule": "prefill_single_position_logit_scored",
        "steer_position": "prompt_end", "selection_metric": "sweep accuracy (all examples)",
        "tie_break": TIE_BREAK, "selection_partition": "sweep",
        "run_id": cfg.run_id(), "config": cfg.to_json(),
        "probe_hash": probe_hash, "dsv_hash": dsv_hash,
        "partition_manifest_hash": artifact_hash(partitions_manifest),
        "selected_row": curve[curve["layer"] == layer].iloc[0].to_dict(),
        "diagnostics": diagnostics,
    }
    write_json(path, frozen)
    return frozen


def load_frozen(path, probe_dir, dsv_dir) -> dict:
    """Load the frozen config and verify the artifacts on disk still match its hashes."""
    fz = read_json(path)
    ph = artifact_hash(np.load(Path(probe_dir) / "probe_W.npy"), np.load(Path(probe_dir) / "probe_b.npy"))
    dh = artifact_hash(np.load(Path(dsv_dir) / "dsv.npy"))
    if ph != fz["probe_hash"] or dh != fz["dsv_hash"]:
        raise RuntimeError("probe/DSV artifacts changed since the configuration was frozen; "
                           "re-run notebook 02 (layer selection) before the final evaluation.")
    return fz
