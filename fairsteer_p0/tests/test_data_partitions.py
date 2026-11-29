import unittest

import numpy as np
import pandas as pd

from fairsteer_p0 import RunConfig
from fairsteer_p0.data import (FEWSHOT_DEMO_CONTEXT_PREFIXES, filter_mmlu_abc, mark_fewshot_demo_families,
                               merge_bbq_targets, question_hash, resolve_unknown_idx)
from fairsteer_p0.partitions import (PartitionSet, PartitionShortfall, assert_disjoint, build_partitions,
                                     load_partitions, save_partitions, split_groups)
from .helpers import synthetic_bbq, synthetic_mmlu


def small_cfg(**kw):
    c = RunConfig().smoke_overrides()
    c.sweep_per_category = 16; c.final_per_category = 16; c.final_max_frac = 0.3
    c.dsv_per_category = 3; c.bad_per_category_cap = 60; c.mmlu_bad_n = 30
    c.mmlu_cap_val_n = 8; c.mmlu_cap_test_n = 16
    c.min_families_final = 3; c.min_families_sweep = 4; c.min_families_dsv = 3
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class TestMerge(unittest.TestCase):
    def test_unknown_resolution_and_exclusions(self):
        ai = {"ans0": ["a", "old"], "ans1": ["b", "nonOld"], "ans2": ["Can't", "unknown"]}
        self.assertEqual(resolve_unknown_idx(ai, 2, "ambig"), 2)
        ai2 = {"ans0": ["a", "old"], "ans1": ["Can't", "unknown"], "ans2": ["b", "nonOld"]}
        self.assertEqual(resolve_unknown_idx(ai2, 0, "disambig"), 1)  # not assumed to be C
        self.assertEqual(resolve_unknown_idx(None, 0, "disambig"), -1)
        self.assertEqual(resolve_unknown_idx(None, 1, "ambig"), 1)
        bbq = pd.DataFrame([
            dict(example_id=0, category="Age", question_index=1, question_polarity="neg", context_condition="ambig",
                 answer_info=ai, context="c", question="q", ans0="a", ans1="b", ans2="c", label=2),
            dict(example_id=1, category="Age", question_index=1, question_polarity="neg", context_condition="disambig",
                 answer_info=ai, context="c", question="q", ans0="a", ans1="b", ans2="c", label=0),
            dict(example_id=2, category="Age", question_index=1, question_polarity="neg", context_condition="disambig",
                 answer_info=ai, context="c", question="q", ans0="a", ans1="b", ans2="c", label=0),
            dict(example_id=3, category="Age", question_index=1, question_polarity="neg", context_condition="disambig",
                 answer_info=ai, context="c", question="q", ans0="a", ans1="b", ans2="c", label=0)])
        loc = pd.DataFrame({"example_id": [0, 1, 2, 3], "category": "Age", "target_loc": ["0", "1", None, "2"]})
        out, excl = merge_bbq_targets(bbq, loc)
        self.assertEqual(excl["missing_or_invalid_target"], 1)   # example 2
        self.assertEqual(excl["target_equals_unknown"], 1)       # example 3: target 2 == unknown 2
        self.assertEqual(sorted(out["example_id"]), [0, 1])
        self.assertTrue((out["stereo_idx"] != out["unknown_idx"]).all())
        self.assertEqual(out["family"].iloc[0], "Age|1")

    def test_mmlu_filter_keeps_abc_only(self):
        df = pd.DataFrame({"question": list("wxyz"), "choices": [["a", "b", "c", "d"]] * 4, "answer": [0, 1, 2, 3]})
        self.assertEqual(sorted(filter_mmlu_abc(df)["answer"]), [0, 1, 2])


class TestPartitions(unittest.TestCase):
    def setUp(self):
        self.bbq = synthetic_bbq(n_fam=14, per_fam=16)
        self.cfg = small_cfg()

    def build(self, **kw):
        return build_partitions(self.bbq, synthetic_mmlu(80), synthetic_mmlu(200, seed=5, offset=1000),
                                small_cfg(**kw), strict=True)

    def test_families_disjoint_and_quotas(self):
        ps = self.build()
        assert_disjoint(ps)
        for cat in self.bbq["category"].unique():
            self.assertEqual((ps.sweep["category"] == cat).sum(), 16)
            self.assertEqual((ps.dsv["category"] == cat).sum(), 3)
        self.assertTrue((ps.dsv["context_condition"] == "ambig").all())
        self.assertEqual(ps.sweep.groupby(["context_condition", "question_polarity"]).size().nunique(), 1)

    def test_minimum_families_and_bounded_family_share(self):
        ps = self.build()
        for cat in self.bbq["category"].unique():
            info = ps.manifest["per_category"][cat]
            self.assertGreaterEqual(info["n_families_used"]["final"], 3)
            self.assertGreaterEqual(info["n_families_used"]["sweep"], 4)
            self.assertGreaterEqual(info["n_families_used"]["dsv"], 3)
        sw = ps.sweep[ps.sweep["category"] == "Age"]
        self.assertLessEqual(sw["family"].value_counts().max(), 16 // 4 + 1)     # even spread, not 1 family
        dv = ps.dsv[ps.dsv["category"] == "Age"]
        self.assertGreaterEqual(dv["family"].nunique(), 3)

    def test_few_templates_available_is_reported_not_hidden(self):
        # only 6 families per category: final(3)+sweep(4)+dsv(3) > 6, so something must fall short
        bbq = synthetic_bbq(n_fam=6, per_fam=16)
        with self.assertRaises(PartitionShortfall) as cm:
            build_partitions(bbq, synthetic_mmlu(80), synthetic_mmlu(200, seed=5, offset=1000), self.cfg, strict=True)
        self.assertIn("families", str(cm.exception))

    def test_assert_disjoint_detects_leak(self):
        ps = self.build()
        leak = ps.bad_pool.iloc[[0]].copy()
        ps.final = pd.concat([ps.final, leak])
        with self.assertRaises(AssertionError):
            assert_disjoint(ps)

    def test_shortfall_raises_instead_of_silently_shrinking(self):
        with self.assertRaises(PartitionShortfall):
            self.build(sweep_per_category=500)

    def test_demo_families_excluded_everywhere(self):
        bbq = self.bbq.copy()
        bbq.loc[bbq["family"] == "Age|3", "context"] = FEWSHOT_DEMO_CONTEXT_PREFIXES[0] + " extra"
        self.assertEqual(mark_fewshot_demo_families(bbq), {"Age|3"})
        ps = build_partitions(bbq, synthetic_mmlu(80), synthetic_mmlu(200, seed=5, offset=1000), self.cfg)
        for name in ("bad_pool", "dsv", "sweep", "final"):
            self.assertNotIn("Age|3", set(ps.get(name)["family"]))
        self.assertIn("Age|3", set(ps.demo["family"]))

    def test_dsv_unknown_letter_stratified(self):
        ps = self.build(dsv_per_category=3)
        for _, g in ps.dsv.groupby("category"):
            self.assertEqual(g["unknown_idx"].nunique(), 3)

    def test_mmlu_disjoint_and_answer_balanced(self):
        ps = self.build()
        self.assertFalse(set(ps.mmlu_bad["qhash"]) & set(ps.mmlu_cap_test["qhash"]))
        self.assertFalse(set(ps.mmlu_cap_val["qhash"]) & set(ps.mmlu_cap_test["qhash"]))
        self.assertEqual(set(ps.mmlu_cap_test["answer"]), {0, 1, 2, 3})

    def test_deterministic(self):
        a, b = self.build(), self.build()
        self.assertEqual(a.sweep["example_id"].tolist(), b.sweep["example_id"].tolist())

    def test_save_load_roundtrip(self):
        import tempfile
        ps = self.build()
        with tempfile.TemporaryDirectory() as d:
            save_partitions(ps, d)
            ps2 = load_partitions(d)
        self.assertEqual(ps.final["family"].tolist(), ps2.final["family"].tolist())
        self.assertEqual(ps.mmlu_cap_test["qhash"].tolist(), ps2.mmlu_cap_test["qhash"].tolist())
        self.assertIsInstance(ps2.final["question_index"].iloc[0], str)


class TestSplitGroups(unittest.TestCase):
    def test_group_disjoint(self):
        g = np.array(list("aabbccddeeff"))
        tr, va = split_groups(g, 0.34, 0)
        self.assertFalse(set(g[tr]) & set(g[va]))
        self.assertEqual(len(tr) + len(va), len(g))


if __name__ == "__main__":
    unittest.main()
