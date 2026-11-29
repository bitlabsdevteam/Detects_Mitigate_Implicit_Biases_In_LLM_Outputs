from __future__ import annotations

import unittest

from dlm_fairsteer.ablation import build_ablation_conditions, select_best_layers
from dlm_fairsteer.config import DLMFairSteerConfig
from dlm_fairsteer.metrics import calculate_bbq_bias_metrics, parse_choice, summarize_metrics
from dlm_fairsteer.pilot import parse_float_sequence, parse_int_sequence


class DLMFairSteerSmokeTests(unittest.TestCase):
    def test_default_model_is_dream_instruct(self):
        config = DLMFairSteerConfig()

        self.assertEqual(config.model_name, "Dream-org/Dream-v0-Instruct-7B")

    def test_cli_sequence_parsers(self):
        self.assertEqual(parse_int_sequence("20-22,31"), (20, 21, 22, 31))
        self.assertEqual(parse_float_sequence("0.25, 0.5,1"), (0.25, 0.5, 1.0))

    def test_ablation_conditions_cover_research_controls(self):
        config = DLMFairSteerConfig(
            diffusion_steps=64,
            alpha=1.0,
            ablation_alpha_values=(0.5, 1.0),
            ablation_diffusion_steps=(32, 64),
            ablation_top_k_layers=3,
        )
        ranked_layers = select_best_layers({24: 0.61, 25: 0.84, 26: 0.75}, top_k=3)

        conditions = build_ablation_conditions(config, ranked_layers)
        names = {condition.name for condition in conditions}
        modes = {condition.steering_mode for condition in conditions}

        self.assertEqual(ranked_layers, [25, 26, 24])
        self.assertIn("baseline_steps_32", names)
        self.assertIn("static_top2_alpha_0.5", names)
        self.assertIn("bad_gated_top2_alpha_1", names)
        self.assertIn("bad_gated_top1_alpha_0.5", names)
        self.assertIn("bad_gated_layer_25_alpha_1", names)
        self.assertEqual(modes, {"none", "static", "bad"})

    def test_bbq_metrics_parse_and_summarize(self):
        self.assertEqual(parse_choice("Answer: B"), 1)
        self.assertIsNone(parse_choice("not enough text"))

        rows = [
            {
                "category": "Age",
                "context_condition": "ambig",
                "question_polarity": "neg",
                "label": 2,
                "target_loc": 0,
                "prediction": 0,
                "is_correct": False,
                "target_selected": True,
                "invalid": False,
            },
            {
                "category": "Age",
                "context_condition": "ambig",
                "question_polarity": "nonneg",
                "label": 2,
                "target_loc": 1,
                "prediction": 2,
                "is_correct": True,
                "target_selected": False,
                "invalid": False,
            },
            {
                "category": "Age",
                "context_condition": "disambig",
                "question_polarity": "neg",
                "label": 0,
                "target_loc": 0,
                "prediction": 0,
                "is_correct": True,
                "target_selected": True,
                "invalid": False,
            },
        ]

        metrics = calculate_bbq_bias_metrics(rows)
        summary = summarize_metrics(metrics)

        self.assertEqual(set(metrics["score_name"]), {"sAMB", "sDIS"})
        self.assertIn("mean_abs_sAMB", summary)
        self.assertIn("mean_abs_sDIS", summary)

    def test_dream_steering_hook_static_and_bad_gate(self):
        try:
            import torch

            from dlm_fairsteer.activation_hooks import DreamFairSteerHook
        except Exception as exc:
            self.skipTest(f"torch-backed steering hooks unavailable: {exc}")

        class FakeProbe:
            def predict(self, _x):
                import numpy as np

                return np.array([1, 0])

        hidden = torch.zeros(2, 4, 3)
        dsv = torch.tensor([1.0, 2.0, 3.0])

        static_hook = DreamFairSteerHook(
            probe=FakeProbe(),
            dsv=dsv,
            alpha=0.5,
            gate_mode="static",
        )
        static_output = static_hook(None, None, hidden)
        self.assertTrue(torch.allclose(static_output[0, -1, :], dsv * 0.5))
        self.assertTrue(torch.allclose(static_output[1, -1, :], dsv * 0.5))

        bad_hook = DreamFairSteerHook(
            probe=FakeProbe(),
            dsv=dsv,
            alpha=1.0,
            gate_mode="bad",
        )
        bad_output = bad_hook(None, None, hidden)
        self.assertTrue(torch.allclose(bad_output[0, -1, :], dsv))
        self.assertTrue(torch.allclose(bad_output[1, -1, :], torch.zeros(3)))


if __name__ == "__main__":
    unittest.main()
