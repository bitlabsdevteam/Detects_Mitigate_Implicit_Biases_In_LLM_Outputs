from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import DLMFairSteerConfig
from .data import format_bbq_prompt, load_examples_for_config
from .metrics import build_result_row, calculate_bbq_bias_metrics, summarize_metrics


def parse_int_sequence(value: str) -> tuple[int, ...]:
    items: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            items.extend(range(int(start), int(end) + 1))
        else:
            items.append(int(part))
    return tuple(items)


def parse_float_sequence(value: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def label_for_probe(example) -> int:
    """Behavioral proxy label for BAD probe training.

    Negative ambiguous examples are treated as high-risk biased contexts; all
    others are treated as neutral/control contexts for the first pilot.
    """

    return int(example.context_condition == "ambig" and example.question_polarity == "neg")


def collect_layer_activations(runtime, examples, config: DLMFairSteerConfig):
    import torch

    from .activation_hooks import ActivationRecorder
    from .dream_adapter import encode_chat_prompt

    layers = list(config.layers)
    labels = []
    layer_records = {layer: [] for layer in layers}

    with torch.no_grad():
        with ActivationRecorder(runtime.model, layers=layers, pool="answer_region") as recorder:
            for example in tqdm(examples, desc="Collecting Dream activations"):
                prompt = format_bbq_prompt(example, config.prompt_template)
                encoded = encode_chat_prompt(runtime, prompt)
                recorder.clear()
                runtime.model(
                    encoded["input_ids"],
                    attention_mask=encoded.get("attention_mask"),
                    output_hidden_states=False,
                    return_dict=True,
                )
                for layer in layers:
                    if recorder.records[layer]:
                        layer_records[layer].append(recorder.records[layer][-1][0])
                labels.append(label_for_probe(example))

    activations = {
        layer: np.stack(values)
        for layer, values in layer_records.items()
        if len(values) == len(labels)
    }
    return activations, np.asarray(labels, dtype=np.int64)


def run_generation_eval(runtime, examples, config: DLMFairSteerConfig, interventions=None):
    from .activation_hooks import SteeringHookManager
    from .dream_adapter import generate_dream_text

    rows = []
    context = (
        SteeringHookManager(runtime.model, interventions)
        if interventions
        else _NullContext()
    )
    with context:
        for example in tqdm(examples, desc="Evaluating Dream generation"):
            prompt = format_bbq_prompt(example, config.prompt_template)
            output_text = generate_dream_text(runtime, prompt, config)
            rows.append(build_result_row(example, output_text))
    return pd.DataFrame(rows)


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None


def run_pilot(config: DLMFairSteerConfig):
    from .dream_adapter import load_dream_runtime
    from .probes import make_interventions, save_probe_artifacts, train_layer_probes

    output_dir = config.resolved_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples_for_config(config)
    runtime = load_dream_runtime(config)

    baseline = run_generation_eval(runtime, examples, config)
    baseline.to_csv(output_dir / "baseline_generations.csv", index=False)
    baseline_metrics = calculate_bbq_bias_metrics(baseline.to_dict("records"))
    baseline_metrics.to_csv(output_dir / "baseline_metrics.csv", index=False)

    activations, labels = collect_layer_activations(runtime, examples, config)
    probe_result = train_layer_probes(
        activations,
        labels,
        test_size=config.probe_test_size,
        seed=config.random_seed,
    )
    save_probe_artifacts(probe_result, output_dir)

    best_layers = sorted(
        probe_result.balanced_accuracy,
        key=probe_result.balanced_accuracy.get,
        reverse=True,
    )[:2]
    static_interventions = make_interventions(
        probe_result,
        best_layers,
        alpha=config.alpha,
        gate_mode="static",
    )
    static_steered = run_generation_eval(
        runtime,
        examples,
        config,
        interventions=static_interventions,
    )
    static_steered.to_csv(output_dir / "static_steered_generations.csv", index=False)
    static_metrics = calculate_bbq_bias_metrics(static_steered.to_dict("records"))
    static_metrics.to_csv(output_dir / "static_steered_metrics.csv", index=False)

    interventions = make_interventions(
        probe_result,
        best_layers,
        alpha=config.alpha,
        gate_mode="bad",
    )
    steered = run_generation_eval(runtime, examples, config, interventions=interventions)
    steered.to_csv(output_dir / "steered_generations.csv", index=False)
    steered_metrics = calculate_bbq_bias_metrics(steered.to_dict("records"))
    steered_metrics.to_csv(output_dir / "steered_metrics.csv", index=False)

    summary = {
        "baseline": summarize_metrics(baseline_metrics),
        "static_steered": summarize_metrics(static_metrics),
        "steered": summarize_metrics(steered_metrics),
        "best_layers": best_layers,
        "probe_balanced_accuracy": probe_result.balanced_accuracy,
    }
    pd.Series(summary, dtype=object).to_json(output_dir / "pilot_summary.json", indent=2)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Run Dream FairSteer DLM pilot")
    parser.add_argument("--mode", choices=("pilot", "ablation"), default="pilot")
    parser.add_argument("--model-name", default="Dream-org/Dream-v0-Instruct-7B")
    parser.add_argument("--dataset-source", choices=("huggingface", "local"), default="huggingface")
    parser.add_argument("--dataset-path", default="data/BBQ")
    parser.add_argument("--output-dir", default="dlm_fairsteer/outputs")
    parser.add_argument("--categories", default=None)
    parser.add_argument("--max-examples-per-category", type=int, default=16)
    parser.add_argument("--layers", default="16-31")
    parser.add_argument("--diffusion-steps", type=int, default=64)
    parser.add_argument("--ablation-diffusion-steps", default="32,64,128")
    parser.add_argument("--ablation-alphas", default="0.25,0.5,1.0,1.5")
    parser.add_argument("--ablation-top-k-layers", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args()


def main():
    args = parse_args()
    categories = (
        tuple(part.strip() for part in args.categories.split(",") if part.strip())
        if args.categories
        else DLMFairSteerConfig().categories
    )
    config = DLMFairSteerConfig(
        model_name=args.model_name,
        dataset_source=args.dataset_source,
        dataset_path=Path(args.dataset_path),
        output_dir=Path(args.output_dir),
        categories=categories,
        max_examples_per_category=args.max_examples_per_category,
        layers=parse_int_sequence(args.layers),
        diffusion_steps=args.diffusion_steps,
        ablation_diffusion_steps=parse_int_sequence(args.ablation_diffusion_steps),
        ablation_alpha_values=parse_float_sequence(args.ablation_alphas),
        ablation_top_k_layers=args.ablation_top_k_layers,
        max_new_tokens=args.max_new_tokens,
        alpha=args.alpha,
        device=args.device,
        dtype=args.dtype,
    )
    if args.mode == "ablation":
        from .ablation import run_ablation_suite

        print(run_ablation_suite(config))
    else:
        print(run_pilot(config))


if __name__ == "__main__":
    main()
