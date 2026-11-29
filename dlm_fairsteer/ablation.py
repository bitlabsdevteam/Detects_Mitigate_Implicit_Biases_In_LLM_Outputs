from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .config import DLMFairSteerConfig
from .data import examples_to_dataframe, load_examples_for_config
from .metrics import calculate_bbq_bias_metrics, summarize_metrics
from .pilot import collect_layer_activations, run_generation_eval


@dataclass(frozen=True)
class AblationCondition:
    name: str
    steering_mode: str
    alpha: float
    layers: tuple[int, ...]
    diffusion_steps: int


def select_best_layers(balanced_accuracy: dict[int, float], top_k: int) -> list[int]:
    return sorted(
        balanced_accuracy,
        key=balanced_accuracy.get,
        reverse=True,
    )[:top_k]


def build_ablation_conditions(
    config: DLMFairSteerConfig,
    ranked_layers: Sequence[int],
) -> list[AblationCondition]:
    top_layers = tuple(ranked_layers[: max(1, config.ablation_top_k_layers)])
    best_pair = tuple(ranked_layers[: min(2, len(ranked_layers))])
    best_single = tuple(ranked_layers[:1])

    conditions = [
        AblationCondition(
            name=f"baseline_steps_{steps}",
            steering_mode="none",
            alpha=0.0,
            layers=(),
            diffusion_steps=steps,
        )
        for steps in config.ablation_diffusion_steps
    ]

    for layer in top_layers:
        conditions.append(
            AblationCondition(
                name=f"bad_gated_layer_{layer}_alpha_{config.alpha:g}",
                steering_mode="bad",
                alpha=config.alpha,
                layers=(layer,),
                diffusion_steps=config.diffusion_steps,
            )
        )

    for alpha in config.ablation_alpha_values:
        if best_pair:
            conditions.append(
                AblationCondition(
                    name=f"static_top2_alpha_{alpha:g}",
                    steering_mode="static",
                    alpha=float(alpha),
                    layers=best_pair,
                    diffusion_steps=config.diffusion_steps,
                )
            )
            conditions.append(
                AblationCondition(
                    name=f"bad_gated_top2_alpha_{alpha:g}",
                    steering_mode="bad",
                    alpha=float(alpha),
                    layers=best_pair,
                    diffusion_steps=config.diffusion_steps,
                )
            )
        if best_single:
            conditions.append(
                AblationCondition(
                    name=f"bad_gated_top1_alpha_{alpha:g}",
                    steering_mode="bad",
                    alpha=float(alpha),
                    layers=best_single,
                    diffusion_steps=config.diffusion_steps,
                )
            )

    return dedupe_conditions(conditions)


def dedupe_conditions(conditions: Iterable[AblationCondition]) -> list[AblationCondition]:
    seen = set()
    unique = []
    for condition in conditions:
        key = (
            condition.steering_mode,
            condition.alpha,
            condition.layers,
            condition.diffusion_steps,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(condition)
    return unique


def evaluate_ablation_condition(
    runtime,
    examples,
    config: DLMFairSteerConfig,
    condition: AblationCondition,
    probe_result,
    output_dir: Path,
) -> dict:
    condition_config = replace(config, diffusion_steps=condition.diffusion_steps)
    if condition.steering_mode == "none":
        interventions = None
    else:
        from .probes import make_interventions

        interventions = make_interventions(
            probe_result,
            list(condition.layers),
            alpha=condition.alpha,
            gate_mode=condition.steering_mode,
        )

    generations = run_generation_eval(
        runtime,
        examples,
        condition_config,
        interventions=interventions,
    )
    metrics = calculate_bbq_bias_metrics(generations.to_dict("records"))
    summary = summarize_metrics(metrics)

    generations.to_csv(output_dir / f"{condition.name}_generations.csv", index=False)
    metrics.to_csv(output_dir / f"{condition.name}_metrics.csv", index=False)

    return {
        "condition": condition.name,
        "steering_mode": condition.steering_mode,
        "alpha": condition.alpha,
        "layers": ",".join(str(layer) for layer in condition.layers),
        "diffusion_steps": condition.diffusion_steps,
        **summary,
    }


def run_ablation_suite(config: DLMFairSteerConfig) -> pd.DataFrame:
    from .dream_adapter import load_dream_runtime
    from .probes import save_probe_artifacts, train_layer_probes

    output_dir = config.resolved_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples_for_config(config)
    examples_to_dataframe(examples).to_csv(output_dir / "ablation_examples.csv", index=False)

    runtime = load_dream_runtime(config)
    activations, labels = collect_layer_activations(runtime, examples, config)
    probe_result = train_layer_probes(
        activations,
        labels,
        test_size=config.probe_test_size,
        seed=config.random_seed,
    )
    save_probe_artifacts(probe_result, output_dir)

    ranked_layers = select_best_layers(
        probe_result.balanced_accuracy,
        top_k=max(config.ablation_top_k_layers, 2),
    )
    conditions = build_ablation_conditions(config, ranked_layers)
    rows = [
        evaluate_ablation_condition(
            runtime,
            examples,
            config,
            condition,
            probe_result,
            output_dir,
        )
        for condition in conditions
    ]

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    pd.Series(
        {
            "model_name": config.model_name,
            "ranked_layers": ranked_layers,
            "probe_accuracy": probe_result.accuracy,
            "probe_balanced_accuracy": probe_result.balanced_accuracy,
        },
        dtype=object,
    ).to_json(output_dir / "ablation_probe_summary.json", indent=2)
    return summary
