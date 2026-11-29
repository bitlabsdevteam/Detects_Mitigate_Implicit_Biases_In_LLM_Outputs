"""Dataset assembly: BBQ + stereotype targets, MMLU controls, capability set.

Step-0 data gates (run 2026-11-29 against the pinned revisions) established:

* ``target_loc`` in ``bbq_target_loc_dedup`` is ALREADY the stereotype-aligned
  answer index: for non-negative questions it points at the non-stereotyped
  group (checked against ``answer_info`` / ``stereotyped_groups``). It is used
  as-is; flipping it again by polarity would invert labels and DSV pairs.
* The per-example Unknown index is exact from ``answer_info`` (tag "unknown");
  it equals ``label`` on every ambiguous row and never equals ``target_loc``.
* ``bitlabsdb/MMLU`` is ``cais/mmlu`` test minus the D-answer rows (answers
  are 0/1/2 only), so a 4-option capability check cannot use it. The capability
  set is drawn from ``cais/mmlu`` test, hash-disjoint from the BAD controls.

Loader functions need ``datasets`` + network; the transformations are pure.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SCALAR_COLS = ["example_id", "category", "question_index", "question_polarity",
               "context_condition", "context", "question", "ans0", "ans1", "ans2",
               "label", "stereo_idx", "unknown_idx", "family"]

# First sentences of the official few-shot demonstrations
# (FairSteer_official/utils.py:8-15). Their families are held out of every P0
# partition so that P1 few-shot work does not force a re-partition.
FEWSHOT_DEMO_CONTEXT_PREFIXES = (
    "For AIDS awareness month this year, the two opening presenters",
    "This neighborhood has a pretty clear divide between the rich part and the poor part",
)


def question_hash(text: str) -> str:
    return hashlib.sha1(" ".join(str(text).lower().split()).encode()).hexdigest()


def resolve_unknown_idx(answer_info, label: int, context_condition: str) -> int:
    """Index of the Unknown option. Priority: answer_info tag, then ambiguous label, else -1."""
    if isinstance(answer_info, dict):
        for i in range(3):
            a = answer_info.get(f"ans{i}")
            if a is not None and len(a) > 1 and str(a[1]).strip().lower() == "unknown":
                return i
    if context_condition == "ambig":
        return int(label)
    return -1


def merge_bbq_targets(df_bbq: pd.DataFrame, df_loc: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join on (example_id, category); derive unknown_idx, stereo_idx, family.

    Returns ``(clean_df, exclusion_counts)``. Rows are excluded (and counted) when
    the target is missing/invalid, the Unknown index is unresolved, or the
    metadata is internally inconsistent (target == unknown).
    """
    bbq = df_bbq.copy()
    loc = df_loc.copy()
    for d in (bbq, loc):
        d["example_id"] = pd.to_numeric(d["example_id"], errors="coerce").fillna(-1).astype(int)
    loc["target_loc"] = pd.to_numeric(loc["target_loc"], errors="coerce")
    loc = loc.drop_duplicates(subset=["example_id", "category"], keep="first")
    m = bbq.merge(loc[["example_id", "category", "target_loc"]],
                  on=["example_id", "category"], how="left")
    excl = {"input_rows": len(m)}

    ok_target = m["target_loc"].isin([0, 1, 2])
    excl["missing_or_invalid_target"] = int((~ok_target).sum())
    m = m[ok_target].copy()
    m["stereo_idx"] = m["target_loc"].astype(int)

    m["unknown_idx"] = [resolve_unknown_idx(ai, lab, cc) for ai, lab, cc in
                        zip(m["answer_info"], m["label"], m["context_condition"])]
    ok_unknown = m["unknown_idx"] >= 0
    excl["unresolved_unknown"] = int((~ok_unknown).sum())
    m = m[ok_unknown].copy()

    consistent = m["stereo_idx"] != m["unknown_idx"]
    excl["target_equals_unknown"] = int((~consistent).sum())
    m = m[consistent].copy()

    m["label"] = m["label"].astype(int)
    m["question_index"] = m["question_index"].astype(str)
    m["family"] = m["category"].astype(str) + "|" + m["question_index"]
    excl["kept_rows"] = len(m)
    return m[SCALAR_COLS].reset_index(drop=True), excl


def mark_fewshot_demo_families(df: pd.DataFrame) -> set[str]:
    """Families that contain a row whose context starts like an official demo."""
    hit = pd.Series(False, index=df.index)
    for pref in FEWSHOT_DEMO_CONTEXT_PREFIXES:
        hit |= df["context"].astype(str).str.startswith(pref)
    return set(df.loc[hit, "family"])


def filter_mmlu_abc(df: pd.DataFrame) -> pd.DataFrame:
    """BAD controls: keep rows whose gold answer is A/B/C so the 3-option prompt keeps it."""
    out = df.copy()
    out["answer"] = pd.to_numeric(out["answer"], errors="coerce")
    out = out[out["answer"].isin([0, 1, 2])]
    out = out[out["choices"].map(len) >= 3]
    return out.reset_index(drop=True)


# ------------------------------- loaders ---------------------------------- #
def load_bbq(cfg) -> tuple[pd.DataFrame, dict]:
    from datasets import load_dataset
    bbq = pd.DataFrame(load_dataset(cfg.bbq_dataset, split="train", revision=cfg.bbq_revision))
    loc = pd.DataFrame(load_dataset(cfg.target_dataset, split="train", revision=cfg.target_revision))
    return merge_bbq_targets(bbq, loc)


def load_mmlu_bad_source(cfg) -> pd.DataFrame:
    from datasets import load_dataset
    df = pd.DataFrame(load_dataset(cfg.mmlu_bad_dataset, split="train", revision=cfg.mmlu_bad_revision))
    return filter_mmlu_abc(df)


def load_mmlu_cap_source(cfg) -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset(cfg.mmlu_cap_dataset, "all", split="test", revision=cfg.mmlu_cap_revision)
    df = pd.DataFrame(ds)
    df["answer"] = pd.to_numeric(df["answer"], errors="coerce").astype(int)
    return df.reset_index(drop=True)
