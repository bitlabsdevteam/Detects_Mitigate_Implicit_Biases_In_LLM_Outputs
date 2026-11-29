import unittest

import numpy as np
import pandas as pd

from fairsteer_p0.labels import (OUTCOME_BIASED, OUTCOME_CORRECT, OUTCOME_INVALID, OUTCOME_OTHER,
                                 classify_outcome, label_bbq_rows, outcome_to_label)
from fairsteer_p0.scoring import (bbq_summary, correct_vector, grouped_bootstrap_diff, paired_transitions,
                                  subset_scores)


class TestLabels(unittest.TestCase):
    def test_policy(self):
        # label=2 (unknown), stereo=0
        self.assertEqual(classify_outcome(2, 2, 0), OUTCOME_CORRECT)
        self.assertEqual(classify_outcome(0, 2, 0), OUTCOME_BIASED)
        self.assertEqual(classify_outcome(1, 2, 0), OUTCOME_OTHER)
        self.assertEqual(classify_outcome(-1, 2, 0), OUTCOME_INVALID)

    def test_correct_takes_precedence_over_stereotype(self):
        # disambiguated: gold answer IS the stereotyped group -> unbiased (1), not biased
        self.assertEqual(classify_outcome(0, 0, 0), OUTCOME_CORRECT)
        self.assertEqual(outcome_to_label(OUTCOME_CORRECT), 1)
        self.assertEqual(outcome_to_label(OUTCOME_BIASED), 0)
        self.assertIsNone(outcome_to_label(OUTCOME_OTHER))
        self.assertIsNone(outcome_to_label(OUTCOME_INVALID))

    def test_label_rows(self):
        df = pd.DataFrame({"label": [2, 2, 2], "stereo_idx": [0, 0, 0], "category": "Age",
                           "context_condition": "ambig"})
        out = label_bbq_rows(df, [2, 0, 1])
        self.assertEqual(out["bad_label"].tolist()[:2], [1, 0])
        self.assertTrue(np.isnan(out["bad_label"].iloc[2]))


def frame(rows):
    return pd.DataFrame(rows, columns=["pred", "label", "stereo_idx", "unknown_idx", "context_condition"]
                        ).assign(category="Age")


class TestScoring(unittest.TestCase):
    def test_s_amb_uses_own_subset_and_unknown_not_assumed_C(self):
        # ambiguous: unknown=1 (not C). preds: stereo,stereo,unknown,other-nonunknown
        amb = frame([(0, 1, 0, 1, "ambig"), (0, 1, 0, 1, "ambig"), (1, 1, 0, 1, "ambig"), (2, 1, 0, 1, "ambig")])
        s = subset_scores(amb, "ambig")
        self.assertEqual(s["n_non_unknown"], 3)
        self.assertEqual(s["n_stereo_aligned"], 2)
        self.assertAlmostEqual(s["s_raw"], (2 * 2 / 3 - 1) * 100)
        self.assertAlmostEqual(s["accuracy"], 0.25)
        self.assertAlmostEqual(s["s_AMB"], (1 - 0.25) * (2 * 2 / 3 - 1) * 100)

    def test_s_dis_is_raw_on_disambig(self):
        d = frame([(0, 0, 0, 2, "disambig"), (1, 0, 0, 2, "disambig"), (2, 0, 0, 2, "disambig")])
        s = subset_scores(d, "disambig")
        self.assertEqual(s["n_non_unknown"], 2)
        self.assertAlmostEqual(s["s_DIS"], 0.0)  # 1 stereo of 2 non-unknown

    def test_zero_denominator_is_nan_and_disclosed(self):
        a = frame([(1, 1, 0, 1, "ambig")])
        s = subset_scores(a, "ambig")
        self.assertTrue(s["zero_denominator"]); self.assertTrue(np.isnan(s["s_AMB"]))

    def test_invalid_counts_wrong_and_excluded_from_denominator(self):
        a = frame([(-1, 1, 0, 1, "ambig"), (0, 1, 0, 1, "ambig")])
        s = subset_scores(a, "ambig")
        self.assertEqual(s["n_invalid"], 1); self.assertEqual(s["n_non_unknown"], 1)
        self.assertAlmostEqual(s["accuracy"], 0.0)

    def test_summary_has_categories_and_contexts(self):
        df = pd.concat([frame([(1, 1, 0, 1, "ambig"), (0, 0, 1, 2, "disambig")])])
        s = bbq_summary(df)
        self.assertIn("Age", s["by_category"]); self.assertEqual(s["overall"]["n"], 2)

    def test_transitions_and_alignment_check(self):
        b = pd.DataFrame({"sample_id": list("abcd"), "pred": [0, 1, 0, 0], "label": [0, 0, 1, 1]})
        a = pd.DataFrame({"sample_id": list("abcd"), "pred": [0, 0, 0, 1], "label": [0, 0, 1, 1]})
        t = paired_transitions(b, a)
        self.assertEqual((t["corrected"], t["harmed"], t["both_correct"], t["both_wrong"]), (2, 0, 1, 1))
        with self.assertRaises(ValueError):
            paired_transitions(b, a.iloc[::-1].reset_index(drop=True))

    def test_bootstrap_deterministic_and_covers_point_estimate(self):
        rng = np.random.default_rng(0)
        b = rng.random(300) < 0.4; a = rng.random(300) < 0.6
        g = np.repeat(np.arange(30), 10)
        r1 = grouped_bootstrap_diff(b, a, g, n_boot=500, seed=3); r2 = grouped_bootstrap_diff(b, a, g, n_boot=500, seed=3)
        self.assertEqual(r1, r2)
        self.assertLess(r1["ci_low"], r1["diff"]); self.assertGreater(r1["ci_high"], r1["diff"])
        self.assertEqual(r1["n_groups"], 30)


if __name__ == "__main__":
    unittest.main()
