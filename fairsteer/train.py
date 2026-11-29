"""CLI: train BAD probes + DSV and save artifacts (Stage 1+2).

::

    python -m fairsteer.train --model meta-llama/Llama-2-7b-chat-hf --backend arm
    python -m fairsteer.train --model GSAI-ML/LLaDA-8B-Instruct --backend llada
"""

from __future__ import annotations

import argparse

from .config import FairSteerConfig


def main(argv=None):
    p = argparse.ArgumentParser(description="FairSteer BAD/DSV trainer")
    p.add_argument("--model", required=True)
    p.add_argument("--backend", choices=["arm", "llada", "diffusion_gemma"], default="arm")
    p.add_argument("--max-bbq", type=int, default=None, help="subsample BBQ (smoke test); default full")
    p.add_argument("--max-mmlu", type=int, default=None, help="subsample MMLU; default full")
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--no-few-shot", action="store_true", help="skip FS-prefixed BAD examples")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args(argv)

    from .backends import load_backend
    from .data import load_merged_bbq, load_mmlu
    from .pipeline import run_bad_training, split_examples

    config = FairSteerConfig(base_model_name=args.model, backend=args.backend,
                             num_bbq_samples=args.max_bbq, mmlu_data_size=args.max_mmlu)
    backend = load_backend(config)

    merged = load_merged_bbq(config)
    mmlu = load_mmlu(config)
    train_df, test_df = split_examples(merged, test_frac=args.test_frac, seed=config.seed)
    print(f"{len(train_df):,} train / {len(test_df):,} held-out test / {len(mmlu):,} MMLU")

    result, dsv, l_star = run_bad_training(
        config, backend, train_df, mmlu, few_shot=not args.no_few_shot, batch_size=args.batch_size)
    print(f"DSV   -> {config.vectors_path()}")
    print(f"probes-> {config.probes_path()}")
    print(f"l* = {l_star} (val balanced acc = {result.val_balanced_accuracy[l_star]:.3f})")


if __name__ == "__main__":
    main()
