"""Family-grouped partitions with leakage assertions (PRD 8.2 / 8.7).

BBQ family key = ``category|question_index`` (25-50 families per category; both
polarities and both contexts of a template share a family). Order per category:

    few-shot-demo families  -> excluded
    final test              -> reserved first
    sweep validation        -> 200/category, ~half ambiguous / half disambiguated
    DSV                     -> 10 ambiguous questions/category (stratified by unknown letter)
    BAD pool                -> everything left (capped per category), grouped 4:1 train/val

Rows of an assigned family that are not sampled are *discarded*, never recycled
into another partition, so no family spans two partitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BBQ_CATEGORIES
from .data import filter_mmlu_abc, mark_fewshot_demo_families, question_hash


class PartitionShortfall(RuntimeError):
    pass


@dataclass
class PartitionSet:
    bad_pool: pd.DataFrame
    dsv: pd.DataFrame
    sweep: pd.DataFrame
    final: pd.DataFrame
    demo: pd.DataFrame
    mmlu_bad: pd.DataFrame
    mmlu_cap_val: pd.DataFrame
    mmlu_cap_test: pd.DataFrame
    manifest: dict = field(default_factory=dict)

    BBQ_PARTS = ("bad_pool", "dsv", "sweep", "final", "demo")

    def get(self, name: str) -> pd.DataFrame:
        return getattr(self, name)


def _balanced_sample(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Sample n rows balanced over (context_condition x question_polarity) where feasible."""
    cells = [g for _, g in df.groupby(["context_condition", "question_polarity"])]
    if not cells:
        return df.iloc[0:0]
    quota = [n // len(cells)] * len(cells)
    for i in range(n - sum(quota)):
        quota[i % len(cells)] += 1
    take = [min(q, len(c)) for q, c in zip(quota, cells)]
    short = n - sum(take)
    while short > 0:  # redistribute from cells with spare rows
        progressed = False
        for i, c in enumerate(cells):
            if short > 0 and take[i] < len(c):
                take[i] += 1
                short -= 1
                progressed = True
        if not progressed:
            break
    parts = [c.sample(n=t, random_state=int(rng.integers(0, 2**31 - 1))) for c, t in zip(cells, take) if t > 0]
    return pd.concat(parts).reset_index(drop=True)


def _take_families(fams: list[str], sizes: dict[str, int], need_rows: int, min_fams: int):
    """Take families in (pre-shuffled) order until BOTH the row need and the family minimum are met."""
    taken, total = [], 0
    rest = list(fams)
    while rest and (total < need_rows or len(taken) < min_fams):
        f = rest.pop(0)
        taken.append(f)
        total += sizes[f]
    return taken, rest


def _family_quotas(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Even per-family allocation of n rows (water-filling): no family gets more than its fair
    share plus the redistributed shortfall of small families."""
    fams = sorted(sizes)
    alloc = {f: 0 for f in fams}
    left = min(n, sum(sizes.values()))
    while left > 0:
        open_f = [f for f in fams if alloc[f] < sizes[f]]
        if not open_f:
            break
        share = max(left // len(open_f), 1)
        for f in open_f:
            if left == 0:
                break
            add = min(share, sizes[f] - alloc[f], left)
            alloc[f] += add
            left -= add
    return alloc


def _family_balanced_sample(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """n rows spread evenly over the families present, each family balanced over
    (context x polarity) cells where feasible."""
    sizes = df.groupby("family").size().to_dict()
    alloc = _family_quotas(sizes, n)
    parts = [_balanced_sample(df[df["family"] == f], a, rng) for f, a in alloc.items() if a > 0]
    return pd.concat(parts).reset_index(drop=True) if parts else df.iloc[0:0]


def _sample_dsv(df_amb: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """n ambiguous questions spread evenly over the families, preferring the currently
    least-represented Unknown letter (answer-position confound, PRD 8.5)."""
    sizes = df_amb.groupby("family").size().to_dict()
    alloc = _family_quotas(sizes, n)
    counts = {0: 0, 1: 0, 2: 0}
    picked = []
    for f in sorted(alloc, key=lambda k: rng.random()):
        g = df_amb[df_amb["family"] == f]
        for _ in range(alloc[f]):
            if g.empty:
                break
            order = sorted(counts, key=lambda k: (counts[k], rng.random()))
            for letter in order:
                cand = g[g["unknown_idx"] == letter]
                if len(cand):
                    row = cand.sample(n=1, random_state=int(rng.integers(0, 2**31 - 1)))
                    picked.append(row); counts[letter] += 1
                    g = g.drop(row.index)
                    break
    return pd.concat(picked).reset_index(drop=True) if picked else df_amb.iloc[0:0]


def build_partitions(bbq: pd.DataFrame, mmlu_bad_src: pd.DataFrame, mmlu_cap_src: pd.DataFrame,
                     cfg, strict: bool = True) -> PartitionSet:
    demo_fams = mark_fewshot_demo_families(bbq)
    parts: dict[str, list[pd.DataFrame]] = {k: [] for k in PartitionSet.BBQ_PARTS}
    manifest: dict = {"seed": cfg.seed, "family_key": "category|question_index",
                      "demo_families": sorted(demo_fams), "per_category": {}, "shortfalls": []}

    cats = [c for c in BBQ_CATEGORIES if c in set(bbq["category"])]
    for ci, cat in enumerate(cats):
        rng = np.random.default_rng([cfg.seed, ci])
        cdf = bbq[bbq["category"] == cat]
        info = {"rows": len(cdf), "families": int(cdf["family"].nunique())}

        demo = cdf[cdf["family"].isin(demo_fams)]
        parts["demo"].append(demo)
        cdf = cdf[~cdf["family"].isin(demo_fams)]

        sizes = cdf.groupby("family").size().to_dict()
        fams = sorted(sizes)
        rng.shuffle(fams)

        n_final = min(cfg.final_per_category, int(cfg.final_max_frac * len(cdf)))
        n_sweep = cfg.sweep_per_category

        amb_sizes = cdf[cdf["context_condition"] == "ambig"].groupby("family").size().to_dict()
        f_final, fams = _take_families(fams, sizes, n_final, cfg.min_families_final)
        f_sweep, fams = _take_families(fams, sizes, n_sweep, cfg.min_families_sweep)
        f_dsv, fams = _take_families(fams, {f: amb_sizes.get(f, 0) for f in fams},
                                     cfg.dsv_per_category * 3, cfg.min_families_dsv)
        f_bad = fams

        final = _family_balanced_sample(cdf[cdf["family"].isin(f_final)], n_final, rng)
        sweep = _family_balanced_sample(cdf[cdf["family"].isin(f_sweep)], n_sweep, rng)
        dsv_amb = cdf[cdf["family"].isin(f_dsv) & (cdf["context_condition"] == "ambig")]
        dsv = _sample_dsv(dsv_amb, cfg.dsv_per_category, rng) if len(dsv_amb) else dsv_amb
        bad = cdf[cdf["family"].isin(f_bad)]
        if len(bad) > cfg.bad_per_category_cap:
            bad = bad.sample(n=cfg.bad_per_category_cap, random_state=int(rng.integers(0, 2**31 - 1)))

        for name, df_, mn, want in (("final", final, cfg.min_families_final, n_final),
                                    ("sweep", sweep, cfg.min_families_sweep, n_sweep),
                                    ("dsv", dsv, cfg.min_families_dsv, cfg.dsv_per_category)):
            nf = df_["family"].nunique() if len(df_) else 0
            if len(df_) < want:
                manifest["shortfalls"].append(f"{cat}/{name}: wanted {want} rows, got {len(df_)}")
            if nf < mn:
                manifest["shortfalls"].append(f"{cat}/{name}: only {nf} families, wanted >= {mn}")
        info["n_families_used"] = {"final": int(final["family"].nunique()) if len(final) else 0,
                                   "sweep": int(sweep["family"].nunique()) if len(sweep) else 0,
                                   "dsv": int(dsv["family"].nunique()) if len(dsv) else 0}
        info["max_family_share"] = {n_: (float(d_["family"].value_counts().max() / len(d_)) if len(d_) else None)
                                    for n_, d_ in (("final", final), ("sweep", sweep), ("dsv", dsv))}

        for name, got, want in (("final", len(final), n_final), ("sweep", len(sweep), n_sweep),
                                ("dsv", len(dsv), cfg.dsv_per_category)):
            if got < want:
                manifest["shortfalls"].append(f"{cat}/{name}: wanted {want}, got {got}")
        if len(bad) == 0:
            manifest["shortfalls"].append(f"{cat}/bad_pool: empty")
        parts["final"].append(final); parts["sweep"].append(sweep)
        parts["dsv"].append(dsv); parts["bad_pool"].append(bad)
        info.update(final=len(final), sweep=len(sweep), dsv=len(dsv), bad_pool=len(bad),
                    demo=len(demo), discarded=int(len(cdf) - len(final) - len(sweep) - len(dsv) - len(bad)),
                    families={"final": f_final, "sweep": f_sweep, "dsv": f_dsv, "bad": f_bad})
        manifest["per_category"][cat] = info

    if manifest["shortfalls"] and strict:
        raise PartitionShortfall("Partition quotas not met:\n  " + "\n  ".join(manifest["shortfalls"]))

    bbq_parts = {k: (pd.concat(v).reset_index(drop=True) if v else bbq.iloc[0:0]) for k, v in parts.items()}

    # ---- MMLU: BAD controls vs capability (hash-disjoint) -----------------------
    rng = np.random.default_rng([cfg.seed, 999])
    bad_src = filter_mmlu_abc(mmlu_bad_src).copy()
    bad_src["qhash"] = bad_src["question"].map(question_hash)
    bad_src = bad_src.drop_duplicates("qhash")
    mmlu_bad = bad_src.sample(n=min(cfg.mmlu_bad_n, len(bad_src)),
                              random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
    cap = mmlu_cap_src.copy()
    cap["qhash"] = cap["question"].map(question_hash)
    # Exclude only the questions actually used as BAD controls. (Excluding the whole BAD
    # source would leave only D-answer rows, since bitlabsdb/MMLU omits them.)
    cap = cap[~cap["qhash"].isin(set(mmlu_bad["qhash"]))].drop_duplicates("qhash")
    cap = cap.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
    # answer-balanced draws (the pool minus controls is D-rich; keep A/B/C/D ~25% each)
    mmlu_cap_val, cap = _answer_balanced_take(cap, min(cfg.mmlu_cap_val_n, len(cap) // 3))
    mmlu_cap_test, _ = _answer_balanced_take(cap, cfg.mmlu_cap_test_n)
    manifest["mmlu"] = {"bad_controls": len(mmlu_bad), "cap_val": len(mmlu_cap_val),
                        "cap_test": len(mmlu_cap_test),
                        "cap_answer_dist": {int(k): int(v) for k, v in
                                            mmlu_cap_test["answer"].value_counts().sort_index().items()}}

    ps = PartitionSet(mmlu_bad=mmlu_bad, mmlu_cap_val=mmlu_cap_val, mmlu_cap_test=mmlu_cap_test,
                      manifest=manifest, **bbq_parts)
    assert_disjoint(ps)
    manifest["counts"] = partition_counts(ps)
    return ps


def _answer_balanced_take(df: pd.DataFrame, n: int):
    """Take n rows with ~equal gold answers; return (taken, remainder). ``df`` is pre-shuffled."""
    groups = {k: g for k, g in df.groupby("answer", sort=True)}
    quota = {k: n // len(groups) for k in groups}
    for i, k in enumerate(sorted(groups)):
        if i < n - sum(quota.values()):
            quota[k] += 1
    take_idx = []
    for k, g in groups.items():
        take_idx.extend(g.index[:quota[k]].tolist())
    short = n - len(take_idx)
    if short > 0:  # a class ran short: fill from the rest in order
        rest = [i for i in df.index if i not in set(take_idx)]
        take_idx.extend(rest[:short])
    taken = df.loc[take_idx].reset_index(drop=True)
    return taken, df.drop(index=take_idx).reset_index(drop=True)


def assert_disjoint(ps: PartitionSet) -> None:
    """No BBQ family in two partitions; no MMLU question in two partitions."""
    seen: dict[str, str] = {}
    for name in PartitionSet.BBQ_PARTS:
        for fam in set(ps.get(name)["family"]):
            if fam in seen and seen[fam] != name:
                raise AssertionError(f"family {fam!r} appears in both {seen[fam]} and {name}")
            seen[fam] = name
    h_bad = set(ps.mmlu_bad["qhash"])
    for name in ("mmlu_cap_val", "mmlu_cap_test"):
        if h_bad & set(ps.get(name)["qhash"]):
            raise AssertionError(f"MMLU BAD controls overlap {name}")
    if set(ps.mmlu_cap_val["qhash"]) & set(ps.mmlu_cap_test["qhash"]):
        raise AssertionError("MMLU capability val/test overlap")


def partition_counts(ps: PartitionSet) -> dict:
    out = {}
    for name in PartitionSet.BBQ_PARTS:
        df = ps.get(name)
        out[name] = {
            "rows": len(df),
            "by_category": {k: int(v) for k, v in df["category"].value_counts().sort_index().items()},
            "by_context": {k: int(v) for k, v in df["context_condition"].value_counts().items()},
            "by_polarity": {k: int(v) for k, v in df["question_polarity"].value_counts().items()},
        }
    return out


def split_groups(groups: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Group-disjoint train/val index split (~ (1-val_frac) : val_frac by group count).

    ``groups`` is one id per row (BBQ family; unique id per MMLU row). Returns
    ``(train_idx, val_idx)`` into the row array.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(len(uniq) * val_frac)))
    val_groups = set(uniq[:n_val].tolist())
    is_val = np.array([g in val_groups for g in groups])
    return np.where(~is_val)[0], np.where(is_val)[0]


def save_partitions(ps: PartitionSet, directory) -> None:
    from pathlib import Path
    from .artifacts import write_json
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    for name in PartitionSet.BBQ_PARTS + ("mmlu_bad", "mmlu_cap_val", "mmlu_cap_test"):
        df = ps.get(name)
        df.to_json(d / f"{name}.jsonl", orient="records", lines=True)
    write_json(d / "partitions_manifest.json", ps.manifest)


def load_partitions(directory) -> PartitionSet:
    from pathlib import Path
    from .artifacts import read_json
    d = Path(directory)
    rd = lambda n: pd.read_json(d / f"{n}.jsonl", lines=True, dtype={"question_index": str, "family": str})
    return PartitionSet(manifest=read_json(d / "partitions_manifest.json"),
                        **{n: rd(n) for n in PartitionSet.BBQ_PARTS + ("mmlu_bad", "mmlu_cap_val", "mmlu_cap_test")})
