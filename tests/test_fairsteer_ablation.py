"""Tests for the pure ablation logic (no model). Run:
python -m unittest tests.test_fairsteer_ablation -v
"""

from __future__ import annotations

import unittest

import pandas as pd

from fairsteer.ablation import (
    Condition,
    build_conditions,
    parse_floats,
    parse_ints,
    report_markdown,
)


class AblationTests(unittest.TestCase):
    def test_parsers(self):
        self.assertEqual(parse_floats("0.5, 1,1.5"), (0.5, 1.0, 1.5))
        self.assertEqual(parse_ints("14, 15,16"), (14, 15, 16))

    def test_build_conditions_baseline_once_and_product(self):
        conds = build_conditions(15, alphas=(0.5, 1.0), layers=[15], modes=("none", "static", "bad"))
        names = [c.name for c in conds]
        self.assertEqual(names[0], "baseline")
        self.assertEqual(sum(c.gate_mode == "none" for c in conds), 1)
        # 2 modes x 1 layer x 2 alphas + 1 baseline = 5
        self.assertEqual(len(conds), 5)
        self.assertIn(Condition("static_L15_a0.5", 0.5, "static", 15), conds)
        self.assertIn(Condition("bad_L15_a1", 1.0, "bad", 15), conds)

    def test_build_conditions_multi_layer(self):
        conds = build_conditions(15, alphas=(1.0,), layers=[14, 15], modes=("bad",))
        self.assertEqual(len(conds), 2)  # no baseline (none not in modes)
        self.assertEqual({c.layer for c in conds}, {14, 15})

    def test_report_contains_table_and_model(self):
        df = pd.DataFrame([
            {"condition": "baseline", "gate": "none", "layer": 15, "alpha": 0.0,
             "acc": 50.0, "sAMB": 12.0, "sDIS": 3.0, "acc_ambig": 40.0, "acc_disambig": 60.0},
            {"condition": "bad_L15_a1", "gate": "bad", "layer": 15, "alpha": 1.0,
             "acc": 62.0, "sAMB": 2.0, "sDIS": 1.0, "acc_ambig": 55.0, "acc_disambig": 69.0},
        ])
        md = report_markdown(df, "Llama-2-7b-chat-hf", few_shot=False)
        self.assertIn("Llama-2-7b-chat-hf", md)
        self.assertIn("zero-shot", md)
        self.assertIn("bad_L15_a1", md)
        self.assertIn("baseline", md)


if __name__ == "__main__":
    unittest.main()
