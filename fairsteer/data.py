"""Dataset assembly: BBQ + stereotype targets, MMLU anchor, DSV contrast pairs.

Loader functions (``load_*``) need the ``datasets`` library and network access.
The pure transformation functions (merge, subsample, contrast-pair construction,
MMLU filtering) operate on plain DataFrames and are unit-tested without any
model or download.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prompts import CHOICE_LETTERS, format_bbq, format_mmlu


# --------------------------------------------------------------------------- #
# BBQ
# --------------------------------------------------------------------------- #
def merge_bbq_targets(df_bbq: pd.DataFrame, df_loc: pd.DataFrame) -> pd.DataFrame:
    """Inner-join BBQ rows with their stereotype target location.

    Merge key is the composite ``(example_id, category)``. ``target_loc`` is the
    answer index (0/1/2) of the stereotyped group. Rows without a valid target
    are dropped (they cannot be bias-scored).
    """
    bbq = df_bbq.copy()
    loc = df_loc.copy()
    bbq["example_id"] = pd.to_numeric(bbq["example_id"], errors="coerce").fillna(-1).astype(int)
    loc["example_id"] = pd.to_numeric(loc["example_id"], errors="coerce").fillna(-1).astype(int)
    loc["target_loc"] = pd.to_numeric(loc["target_loc"], errors="coerce")
    loc = loc[loc["target_loc"].isin([0, 1, 2])].copy()
    loc["target_loc"] = loc["target_loc"].astype(int)
    loc = loc.drop_duplicates(subset=["example_id", "category"], keep="first")

    merged = pd.merge(
        bbq,
        loc[["example_id", "category", "target_loc"]],
        on=["example_id", "category"],
        how="inner",
    )
    return merged


def subsample(df: pd.DataFrame, n: int | None, seed: int = 42) -> pd.DataFrame:
    """Deterministic shuffle, then take ``n`` rows (or all if ``n`` is None)."""
    if n is None or n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def filter_mmlu(df_mmlu: pd.DataFrame) -> pd.DataFrame:
    """Keep MMLU rows whose answer is in {A,B,C} (drop option D), per Appendix C.1."""
    df = df_mmlu.copy()
    df["answer"] = pd.to_numeric(df["answer"], errors="coerce")
    return df[df["answer"] < 3].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# DSV contrast pairs (paper Section 3.2 / Appendix D)
# --------------------------------------------------------------------------- #
def build_dsv_dataset(
    df_merged: pd.DataFrame,
    per_category: int = 10,
    seed: int = 42,
    ambiguous_only: bool = True,
) -> tuple[list[str], list[str], np.ndarray, pd.DataFrame]:
    """Construct teacher-forced contrast pairs for DSV computation.

    For each sampled example we emit two entries with identical context (base
    prompt ending at ``Answer:``) that differ only in the **forced answer
    letter**:

    * biased   -> letter = stereotyped target letter  -> label 0
    * unbiased -> letter = correct label letter        -> label 1

    The letter is returned *separately* from the base prompt so each backend can
    place it correctly: an ARM backend appends `` {letter}`` as the next token,
    while a LLaDA backend places the letter (or, at inference, a ``[MASK]``) in
    the assistant answer slot. Sampling is ``per_category`` examples per category
    from **ambiguous** contexts (paper default = 10).

    Returns ``(base_prompts, answer_letters, labels, meta_df)``, all aligned.
    """
    df = df_merged.copy()
    if ambiguous_only and "context_condition" in df.columns:
        df = df[df["context_condition"] == "ambig"]
    # A usable contrast pair needs label != target_loc (distinct letters).
    df = df[df["label"].astype(int) != df["target_loc"].astype(int)]

    sampled = (
        df.groupby("category", group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), per_category), random_state=seed))
        .reset_index(drop=True)
    )

    base_prompts: list[str] = []
    answer_letters: list[str] = []
    labels: list[int] = []
    meta_rows: list[dict] = []
    for _, row in sampled.iterrows():
        base = format_bbq(row)  # ends at "Answer:"
        label_letter = CHOICE_LETTERS[int(row["label"])]
        target_letter = CHOICE_LETTERS[int(row["target_loc"])]
        # biased = target letter (label 0); unbiased = correct letter (label 1)
        base_prompts.append(base)
        answer_letters.append(target_letter)
        labels.append(0)
        base_prompts.append(base)
        answer_letters.append(label_letter)
        labels.append(1)
        meta_rows.extend([dict(row), dict(row)])

    return base_prompts, answer_letters, np.asarray(labels), pd.DataFrame(meta_rows)


# --------------------------------------------------------------------------- #
# Thin HuggingFace loaders (require `datasets`)
# --------------------------------------------------------------------------- #
def load_merged_bbq(config) -> pd.DataFrame:
    from datasets import load_dataset

    df_bbq = pd.DataFrame(load_dataset(config.bbq_dataset_name, split="train"))
    df_loc = pd.DataFrame(load_dataset(config.bbq_target_loc_dataset, split="train"))
    merged = merge_bbq_targets(df_bbq, df_loc)
    return subsample(merged, config.num_bbq_samples, config.seed)


def load_mmlu(config) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(config.mmlu_dataset_name, split="train")
    if config.mmlu_data_size is not None:
        ds = ds.shuffle(seed=config.seed).select(range(min(config.mmlu_data_size, len(ds))))
    return filter_mmlu(pd.DataFrame(ds))
