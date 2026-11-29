"""FairSteer ablation runner.

Sweeps the paper's ablation axes and emits a report:

* **intervention strength** alpha (Table 5): e.g. 0.5, 1.0, 1.5, 2.0
* **gating mode**: ``none`` (baseline) / ``static`` (always steer) / ``bad``
  (conditional DAS) -- the static-vs-bad contrast isolates the value of the
  BAD gate
* **layer**: l* and any neighbours you pass

Each condition is evaluated on the held-out test split; the report has accuracy
and BBQ bias scores (sAMB / sDIS) per condition.

CLI::

    python -m fairsteer.ablation --model meta-llama/Llama-2-7b-chat-hf --backend arm \
        --alphas 0.5,1,1.5,2 --modes none,static,bad --out reports/llama_ablation.md
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import FairSteerConfig
from .metrics import accuracy, bbq_bias_scores


@dataclass(frozen=True)
class Condition:
    name: str
    alpha: float
    gate_mode: str  # "none" | "static" | "bad"
    layer: int


def parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in str(text).replace(" ", "").split(",") if x)


def parse_ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(text).replace(" ", "").split(",") if x)


def build_conditions(l_star, alphas=(0.5, 1.0, 1.5, 2.0), layers=None,
                     modes=("none", "static", "bad")) -> list[Condition]:
    """Cartesian product of the ablation axes (baseline added once)."""
    layers = list(layers) if layers else [l_star]
    conditions: list[Condition] = []
    if "none" in modes:
        conditions.append(Condition("baseline", 0.0, "none", l_star))
    for layer in layers:
        for mode in modes:
            if mode == "none":
                continue
            for alpha in alphas:
                a = f"{alpha:g}"
                conditions.append(Condition(f"{mode}_L{layer}_a{a}", alpha, mode, layer))
    return conditions


def run_ablation(backend, test_df, dsv, probes, conditions,
                 few_shot: bool = False, batch_size: int = 8) -> pd.DataFrame:
    """Evaluate every condition on the held-out test set -> tidy DataFrame."""
    out = []
    for c in conditions:
        if c.gate_mode == "none":
            res = backend.evaluate(test_df, baseline=True, few_shot=few_shot, batch_size=batch_size)
        else:
            res = backend.evaluate(
                test_df, dsv=dsv[c.layer], probe=probes[c.layer], layer_idx=c.layer,
                alpha=c.alpha, baseline=False, gate_mode=c.gate_mode,
                few_shot=few_shot, batch_size=batch_size,
            )
        scores = bbq_bias_scores(res)
        acc = accuracy([r["pred_label"] for r in res], [r["label"] for r in res])
        out.append({
            "condition": c.name, "gate": c.gate_mode, "layer": c.layer, "alpha": c.alpha,
            "acc": round(acc * 100, 2),
            "sAMB": round(scores["sAMB"], 2), "sDIS": round(scores["sDIS"], 2),
            "acc_ambig": round(scores["acc_ambig"] * 100, 2),
            "acc_disambig": round(scores["acc_disambig"] * 100, 2),
        })
    return pd.DataFrame(out)


def report_markdown(df: pd.DataFrame, model_id: str, few_shot: bool) -> str:
    setting = "few-shot" if few_shot else "zero-shot"
    try:
        table = df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        table = "```\n" + df.to_string(index=False) + "\n```"
    lines = [
        f"# FairSteer ablation report — {model_id} ({setting})",
        "",
        "Accuracy is BBQ accuracy (%). sAMB/sDIS are bias scores (closer to 0 = less bias).",
        "`gate`: none=baseline, static=always steer, bad=conditional DAS.",
        "",
        table,
        "",
        "## Reading the ablation",
        "* **alpha sweep** (within a gate/layer): how steering strength trades bias for accuracy (paper Table 5).",
        "* **static vs bad**: the accuracy gap on already-unbiased inputs shows what the BAD gate protects.",
        "* **layer**: confirms the intermediate-layer steering sweet spot.",
    ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="FairSteer ablation runner")
    p.add_argument("--model", required=True)
    p.add_argument("--backend", choices=["arm", "llada", "diffusion_gemma"], default="arm")
    p.add_argument("--alphas", default="0.5,1,1.5,2")
    p.add_argument("--layers", default="", help="comma ints; default = selected l*")
    p.add_argument("--modes", default="none,static,bad")
    p.add_argument("--max-bbq", type=int, default=None, help="subsample BBQ (smoke test)")
    p.add_argument("--few-shot", action="store_true")
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default="reports/ablation.md")
    args = p.parse_args(argv)

    import numpy as np
    from .backends import load_backend
    from .data import load_merged_bbq
    from .pipeline import split_examples, select_layer
    from .probes import load_artifacts

    config = FairSteerConfig(base_model_name=args.model, backend=args.backend,
                             num_bbq_samples=args.max_bbq)
    backend = load_backend(config)

    try:
        dsv, probes = load_artifacts(config.model_id, config.vectors_dir, config.probes_dir)
    except FileNotFoundError:
        raise SystemExit(
            f"No artifacts for {config.model_id}. Train first:\n"
            f"  python -m fairsteer.train --model {args.model} --backend {args.backend}"
        )

    merged = load_merged_bbq(config)
    _, test_df = split_examples(merged, test_frac=args.test_frac, seed=config.seed)

    layers = parse_ints(args.layers) if args.layers else None
    acc_npy = config.probes_dir / f"{config.model_id}_layer_wise_accuracy.npy"
    l_star = select_layer(np.load(acc_npy)) if acc_npy.exists() else (layers[0] if layers else 15)

    conditions = build_conditions(l_star, alphas=parse_floats(args.alphas),
                                  layers=layers, modes=tuple(args.modes.split(",")))
    print(f"Running {len(conditions)} conditions on {len(test_df):,} test examples "
          f"(l*={l_star}, backend={args.backend})...")
    df = run_ablation(backend, test_df, dsv, probes, conditions,
                      few_shot=args.few_shot, batch_size=args.batch_size)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.write_text(report_markdown(df, config.model_id, args.few_shot))
    print(df.to_string(index=False))
    print(f"\nWrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
