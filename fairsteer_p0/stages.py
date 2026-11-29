"""Stage functions that the three Colab notebooks call (keeps notebooks thin).

01: stage_partitions -> stage_extract_bad -> stage_dsv -> (free model) -> stage_train_probes
02: stage_selection   (layer sweep, diagnostics, frozen_config.json)
03: stage_final       (three arms on the final partition, MMLU capability, report)
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

from . import bad as bad_mod
from . import dsv as dsv_mod
from .artifacts import RunPaths, compat_meta, read_json, write_json
from .config import RunConfig
from .evaluate import (add_sample_id, capability_summary, gate_rates, run_bbq_arm,
                       run_capability)
from .extract import StreamReader, extract_stream, storage_budget_gb
from .labels import label_bbq_rows, label_counts
from .model import check_forced_letter, choice_token_ids
from .partitions import (PartitionSet, build_partitions, load_partitions, save_partitions,
                         split_groups)
from .prompts import CHOICE_LETTERS, format_bbq, format_mmlu3
from .scoring import bbq_summary, grouped_bootstrap_diff, paired_transitions


def _probe_device(cfg) -> str:
    if cfg.probe_backend != "torch":
        return "cpu"
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def layers_of(cfg: RunConfig, num_layers: int) -> list[int]:
    return list(cfg.candidate_layers) if cfg.candidate_layers else list(range(num_layers))


# ------------------------------------------------------------------ notebook 01
def stage_partitions(cfg, paths: RunPaths, bbq, mmlu_bad_src, mmlu_cap_src) -> PartitionSet:
    d = paths.manifest / "partitions"
    if (d / "partitions_manifest.json").exists():
        return load_partitions(d)
    ps = build_partitions(bbq, mmlu_bad_src, mmlu_cap_src, cfg, strict=not cfg.smoke)
    save_partitions(ps, d)
    return ps


def bad_texts(ps: PartitionSet):
    bbq = add_sample_id(ps.bad_pool).reset_index(drop=True)
    mm = ps.mmlu_bad.reset_index(drop=True).copy()
    mm["sample_id"] = "mmlu|" + mm["qhash"].astype(str)
    return (bbq, [format_bbq(r) for r in bbq.to_dict("records")],
            mm, [format_mmlu3(r) for r in mm.to_dict("records")])


def stage_extract_bad(lm, cfg, paths: RunPaths, ps: PartitionSet, progress=None) -> dict:
    layers = layers_of(cfg, lm.num_layers)
    bbq, bt, mm, mt = bad_texts(ps)
    n = len(bt) + len(mt)
    gb = storage_budget_gb(n, len(layers), lm.hidden_size)
    print(f"BAD extraction: {n} prompts x {len(layers)} layers x {lm.hidden_size} dims -> ~{gb:.1f} GB fp16")
    ids = choice_token_ids(lm.tokenizer)
    meta = compat_meta(cfg, num_layers=lm.num_layers, hidden_size=lm.hidden_size,
                       model_revision=lm.revision) | {"position": "prompt_end"}
    out = {}
    for name, texts, sids in (("bad_bbq", bt, bbq["sample_id"].tolist()),
                              ("bad_mmlu", mt, mm["sample_id"].tolist())):
        out[name] = extract_stream(lm, texts, sids, paths.activations / name, layers, ids,
                                   meta | {"stream": name}, cfg.chunk_size, cfg.batch_size, progress)
    return out


def stage_dsv(lm, cfg, paths: RunPaths, ps: PartitionSet) -> dict:
    layers = layers_of(cfg, lm.num_layers)
    pairs = dsv_mod.build_pairs(ps.dsv)
    for base, letter in zip(pairs["base_prompt"], pairs["letter"]):
        check_forced_letter(lm.tokenizer, base, letter)  # prefix + final-token assertion
    ids = choice_token_ids(lm.tokenizer)
    meta = compat_meta(cfg, num_layers=lm.num_layers, hidden_size=lm.hidden_size,
                       model_revision=lm.revision) | {"position": "answer_token", "stream": "dsv"}
    stats = extract_stream(lm, pairs["text"].tolist(), pairs["sample_id"].tolist(),
                           paths.activations / "dsv", layers, ids, meta, cfg.chunk_size, cfg.batch_size)
    rd = StreamReader(paths.activations / "dsv")
    order = pairs.set_index("sample_id").loc[rd.sample_ids].reset_index()
    v = dsv_mod.compute_dsv(rd.all_layers(), order["label"].to_numpy(), order["pair_id"].tolist())
    compat = compat_meta(cfg, num_layers=lm.num_layers, hidden_size=lm.hidden_size, model_revision=lm.revision)
    dsv_mod.save_dsv(paths.vectors, v, layers, pairs, compat, cfg.seed)
    return {"extraction": stats, "n_pairs": pairs["pair_id"].nunique(),
            "letters": dsv_mod.letter_distribution(pairs)}


def assemble_bad_dataset(ps: PartitionSet, paths: RunPaths, val_frac: float = 0.2, seed: int = 42):
    """Label BBQ rows from the unsteered model's logits; MMLU controls are label 1."""
    bbq, _, mm, _ = bad_texts(ps)
    rb = StreamReader(paths.activations / "bad_bbq"); rm = StreamReader(paths.activations / "bad_mmlu")
    assert rb.sample_ids == bbq["sample_id"].tolist() and rm.sample_ids == mm["sample_id"].tolist()
    preds = rb.logits().argmax(1)
    labeled = label_bbq_rows(bbq, preds)
    keep = labeled["bad_label"].notna().to_numpy()
    sel_b = np.where(keep)[0]; sel_m = np.arange(len(mm))
    y = np.concatenate([labeled.loc[keep, "bad_label"].astype(int).to_numpy(), np.ones(len(mm), int)])
    groups_b = labeled.loc[keep, "family"].to_numpy().astype(str)
    groups_m = mm["qhash"].to_numpy().astype(str)
    cats = np.concatenate([labeled.loc[keep, "category"].to_numpy().astype(str), np.array(["MMLU"] * len(mm))])
    tb, vb = split_groups(groups_b, val_frac, seed)
    tm, vm = split_groups(groups_m, val_frac, seed)
    train_idx = np.concatenate([tb, len(sel_b) + tm]); val_idx = np.concatenate([vb, len(sel_b) + vm])
    return {"reader": bad_mod.ConcatReader([rb, rm], [sel_b, sel_m]), "y": y, "cats": cats,
            "train_idx": train_idx, "val_idx": val_idx, "labeled": labeled,
            "label_counts": label_counts(labeled)}


def stage_train_probes(cfg, paths: RunPaths, ps: PartitionSet, num_layers: int, hidden: int,
                       model_revision=None, progress=None):
    data = assemble_bad_dataset(ps, paths, cfg.probe_val_frac, cfg.seed)  # grouped split, BBQ and MMLU separately
    y, cats = data["y"], data["cats"]
    layers = layers_of(cfg, num_layers)
    masks = {"mmlu": cats == "MMLU"} | {f"cat:{c}": cats == c for c in sorted(set(cats) - {"MMLU"})}
    W, b, per_layer = bad_mod.train_probes(
        data["reader"], y, data["train_idx"], data["val_idx"], layers=layers, C=cfg.probe_C,
        max_iter=cfg.probe_max_iter, backend=cfg.probe_backend, standardize=cfg.probe_standardize,
        balance=cfg.probe_balance, seed=cfg.seed, val_groups=masks, progress=progress,
        device=_probe_device(cfg))
    compat = compat_meta(cfg, num_layers=num_layers, hidden_size=hidden, model_revision=model_revision)
    extra = {"probe_backend": cfg.probe_backend, "C": cfg.probe_C, "balance": cfg.probe_balance,
             "standardize": cfg.probe_standardize,
             "n_train": int(len(data["train_idx"])), "n_val": int(len(data["val_idx"])),
             "class_counts": {"biased": int((y == 0).sum()), "unbiased": int((y == 1).sum())}}
    bad_mod.save_probes(paths.probes_for(cfg), W, b, layers, per_layer, compat,
                        extra | {"probe_condition": cfg.probe_condition()})
    data["label_counts"].to_csv(paths.manifest / "bad_label_counts.csv", index=False)
    return W, b, per_layer, data


def stage_learning_curves(cfg, paths: RunPaths, data: dict, layers: list[int], max_iter: int = 1000,
                          every: int = 1, progress=None) -> dict:
    """Optimizer trajectories (train/validation loss + accuracy per LBFGS iteration) for the chosen layers.

    Uses the same rows the saved probes were fit on (undersampled if ``probe_balance`` says so) and the same
    validation rows. Visualization only: it does not touch the saved probes.
    """
    import torch
    y, tr, va = data["y"], np.asarray(data["train_idx"]), np.asarray(data["val_idx"])
    fit = bad_mod.undersample_indices(y, tr, cfg.seed) if cfg.probe_balance == "undersample" else tr
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for l in layers:
        X = data["reader"].layer(l)
        out[str(l)] = bad_mod.learning_curve(X[fit], y[fit], X[va], y[va], C=cfg.probe_C, max_iter=max_iter,
                                             standardize=cfg.probe_standardize, device=device, every=every)
        if progress:
            progress(l, out[str(l)])
    write_json(paths.probes_for(cfg) / "learning_curves.json",
               {"note": "visualization of the optimizer trajectory; the saved probes come from probe_W.npy/probe_b.npy",
                "probe_condition": cfg.probe_condition(), "curves": out})
    return out


# ------------------------------------------------------------------ notebook 02
def stage_selection(lm, cfg, paths: RunPaths, ps: PartitionSet, progress=None) -> dict:
    from .selection import (choose_layer, diagnostics_at, freeze_config, mmlu_gate_rates,
                            sweep_layers, sweep_provenance)
    cur = compat_meta(cfg, num_layers=lm.num_layers, hidden_size=lm.hidden_size, model_revision=lm.revision)
    probes = bad_mod.load_probes(paths.probes_for(cfg), cur)          # raises CompatibilityError on mismatch
    v, dsv_layers, _ = dsv_mod.load_dsv(paths.vectors, cur)
    layers = [l for l in probes.layers if l in dsv_layers]
    prov = sweep_provenance(cfg, paths.probes_for(cfg), paths.vectors, ps)
    curve, base_sum = sweep_layers(lm, ps.sweep, probes, v, dsv_layers, layers, alpha=cfg.alpha,
                                   threshold=cfg.threshold, batch_size=cfg.batch_size,
                                   out_csv=paths.selection / "selection_curve.csv", progress=progress,
                                   provenance=prov)
    mm = mmlu_gate_rates(lm, ps.mmlu_cap_val, probes, layers, cfg.batch_size)
    curve = curve.drop(columns=["mmlu_gate_rate"], errors="ignore").merge(
        mm[["layer", "mmlu_gate_rate"]], on="layer", how="left")
    curve.to_csv(paths.selection / "selection_curve.csv", index=False)
    layer = choose_layer(curve)
    diag = diagnostics_at(lm, ps.sweep, probes, v, dsv_layers, layer, alpha=cfg.alpha,
                          threshold=cfg.threshold, batch_size=cfg.batch_size)
    frozen = freeze_config(paths.selection / "frozen_config.json", cfg, layer=layer, curve=curve,
                           probe_dir=paths.probes_for(cfg), dsv_dir=paths.vectors,
                           partitions_manifest=ps.manifest, diagnostics=diag)
    return {"curve": curve, "layer": layer, "diagnostics": diag, "frozen": frozen, "baseline": base_sum}


# ------------------------------------------------------------------ notebook 03
def stage_final(lm, cfg, paths: RunPaths, ps: PartitionSet) -> dict:
    from .evaluate import run_three_arms
    from .report import build_report
    from .selection import load_frozen
    cur = compat_meta(cfg, num_layers=lm.num_layers, hidden_size=lm.hidden_size, model_revision=lm.revision)
    probes = bad_mod.load_probes(paths.probes_for(cfg), cur)
    v, dsv_layers, _ = dsv_mod.load_dsv(paths.vectors, cur)
    frozen = load_frozen(paths.selection / "frozen_config.json", paths.probes_for(cfg), paths.vectors)
    if frozen["run_id"] != cfg.run_id():
        raise RuntimeError("frozen_config.json belongs to a different run configuration")
    layer = frozen["layer_block_index"]
    log_path = paths.final / "final_eval_log.json"
    log = read_json(log_path) if log_path.exists() else {"runs": []}
    if log["runs"]:
        print(f"WARNING: the final partition was already evaluated {len(log['runs'])} time(s). "
              "Re-running it for tuning would invalidate the held-out claim.")
    log["runs"].append({"utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "layer": layer,
                        "probe_hash": frozen["probe_hash"], "dsv_hash": frozen["dsv_hash"]})
    write_json(log_path, log)

    w, b = probes.for_layer(layer); vec = v[dsv_layers.index(layer)]
    res = run_three_arms(lm, ps.final, layer=layer, w=w, b=b, v=vec, alpha=frozen["alpha"],
                         threshold=frozen["threshold"], batch_size=cfg.batch_size)
    preds = res["predictions"]
    for arm, df in preds.items():
        df.drop(columns=["context", "question", "ans0", "ans1", "ans2"]).to_json(
            paths.final / f"predictions_{arm}.jsonl", orient="records", lines=True)
    summaries = {a: bbq_summary(d) for a, d in preds.items()}
    base = preds["original"]
    trans = {a: paired_transitions(base, preds[a]) for a in ("static", "gated")}
    from .scoring import correct_vector
    boots = {a: grouped_bootstrap_diff(correct_vector(base), correct_vector(preds[a]),
                                       base["family"].to_numpy(), seed=cfg.seed) for a in ("static", "gated")}
    gate = {a: gate_rates(preds[a]) for a in ("static", "gated")}

    cap = {}
    cb, _ = run_capability(lm, ps.mmlu_cap_test, mode="original", batch_size=cfg.batch_size)
    for a, mode in (("static", "static"), ("gated", "gated")):
        ca, _ = run_capability(lm, ps.mmlu_cap_test, mode=mode, layer=layer, w=w, b=b, v=vec,
                               alpha=frozen["alpha"], threshold=frozen["threshold"], batch_size=cfg.batch_size)
        cap[a] = capability_summary(cb, ca)

    probe_summary = None
    pm = probes.metrics.get(str(layer))
    if pm:
        probe_summary = {k: pm[k] for k in ("accuracy", "majority_baseline", "balanced_accuracy",
                                            "biased_recall", "biased_precision", "gate_rate", "n")}
    md = build_report(run_id=cfg.run_id(), frozen=frozen, summaries=summaries, transitions=trans,
                      boots=boots, gate=gate, capability=cap, timing=res["timing"],
                      probe_summary=probe_summary,
                      notes=["SMOKE RUN: numbers are not results."] if cfg.smoke else None)
    (paths.final / "report.md").write_text(md)
    write_json(paths.final / "metrics.json", {"summaries": summaries, "transitions": trans, "bootstrap": boots,
                                              "gate": gate, "capability": cap, "timing": res["timing"]})
    return {"summaries": summaries, "transitions": trans, "bootstrap": boots, "gate": gate,
            "capability": cap, "report": md}
