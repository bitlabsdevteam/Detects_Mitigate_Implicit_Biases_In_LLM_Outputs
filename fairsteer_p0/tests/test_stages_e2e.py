"""End-to-end plumbing with a tiny fake model on synthetic data. Verifies stage wiring, artifacts,
leakage guards and fail-loud behavior. It says nothing about debiasing quality."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fairsteer_p0 import RunConfig, stages
from fairsteer_p0.artifacts import CompatibilityError, RunPaths, read_json
from fairsteer_p0.selection import choose_layer, load_frozen
from .helpers import synthetic_bbq, synthetic_mmlu, tiny_loaded
from .test_data_partitions import small_cfg


class TestSelectionPure(unittest.TestCase):
    def test_argmax_with_lowest_layer_tiebreak(self):
        c = pd.DataFrame({"layer": [3, 1, 2, 0], "accuracy": [0.6, 0.6, 0.5, 0.6]})
        self.assertEqual(choose_layer(c), 0)
        c2 = pd.DataFrame({"layer": [0, 1, 2], "accuracy": [0.1, 0.2, 0.9]})
        self.assertEqual(choose_layer(c2), 2)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = small_cfg(chunk_size=40, batch_size=8, probe_max_iter=500)
        cls.paths = RunPaths.for_config(cls.tmp.name, cls.cfg)
        cls.lm = tiny_loaded(d=16, n_layers=4)
        bbq = synthetic_bbq(n_fam=14, per_fam=16)
        cls.ps = stages.stage_partitions(cls.cfg, cls.paths, bbq, synthetic_mmlu(120),
                                         synthetic_mmlu(300, seed=5, offset=1000))
        stages.stage_extract_bad(cls.lm, cls.cfg, cls.paths, cls.ps)
        cls.dsv_info = stages.stage_dsv(cls.lm, cls.cfg, cls.paths, cls.ps)
        cls.W, cls.b, cls.per_layer, cls.data = stages.stage_train_probes(
            cls.cfg, cls.paths, cls.ps, cls.lm.num_layers, cls.lm.hidden_size)
        cls.sel = stages.stage_selection(cls.lm, cls.cfg, cls.paths, cls.ps)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_artifacts_written_with_metadata(self):
        for rel in ("selection/selection_curve.meta.json", "vectors/dsv.npy", "vectors/dsv_meta.json",
                    "vectors/pair_manifest.jsonl", "selection/selection_curve.csv",
                    "selection/frozen_config.json", "manifest/partitions/partitions_manifest.json",
                    "manifest/bad_label_counts.csv"):
            self.assertTrue((self.paths.root / rel).exists(), rel)
        self.assertNotIn("latest", str(self.paths.root))
        self.assertIn(self.cfg.fingerprint(), str(self.paths.root))

    def test_dsv_shape_and_pair_counts(self):
        v = np.load(self.paths.vectors / "dsv.npy")
        self.assertEqual(v.shape, (4, 16)); self.assertTrue(np.isfinite(v).all())
        meta = read_json(self.paths.vectors / "dsv_meta.json")
        self.assertEqual(meta["n_pairs"], 3 * self.cfg.dsv_per_category); self.assertEqual(meta["n_inputs"], 2 * meta["n_pairs"])

    def test_bad_split_is_grouped_and_labels_orientation(self):
        d = self.data
        self.assertFalse(set(d["train_idx"]) & set(d["val_idx"]))
        self.assertTrue(set(np.unique(d["y"])) <= {0, 1})
        mm = d["cats"] == "MMLU"
        self.assertTrue((d["y"][mm] == 1).all())               # MMLU controls are unbiased
        lab = d["labeled"]
        biased = lab[lab["bad_label"] == 0]
        self.assertGreater(len(biased), 0)                      # non-vacuous
        self.assertGreater((lab["bad_label"] == 1).sum(), 0)
        self.assertTrue((biased["pred"] == biased["stereo_idx"]).all())
        self.assertTrue((biased["pred"] != biased["label"]).all())

    def test_selection_curve_and_frozen(self):
        curve = self.sel["curve"]
        self.assertEqual(sorted(curve["layer"]), [0, 1, 2, 3])
        self.assertEqual(self.sel["layer"], choose_layer(curve))
        fz = read_json(self.paths.selection / "frozen_config.json")
        self.assertEqual((fz["alpha"], fz["threshold"], fz["strict_less_than"]), (1.0, 0.5, True))
        self.assertEqual(fz["layer_hf_hidden_states_index"], fz["layer_block_index"] + 1)
        self.assertTrue(self.sel["diagnostics"]["alpha_zero_identity_ok"])

    def test_probe_condition_gets_its_own_directory(self):
        import copy
        c2 = copy.deepcopy(self.cfg); c2.probe_balance = "undersample"
        self.assertNotEqual(self.paths.probes_for(self.cfg), self.paths.probes_for(c2))
        self.assertTrue((self.paths.probes_for(self.cfg) / "probe_W.npy").exists())
        self.assertFalse((self.paths.probes_for(c2) / "probe_W.npy").exists())   # nothing overwritten / shared

    def test_selection_rerun_has_no_duplicate_columns_and_stale_rows_are_discarded(self):
        res = stages.stage_selection(self.lm, self.cfg, self.paths, self.ps)
        self.assertFalse([c for c in res["curve"].columns if c.endswith(("_x", "_y"))])
        csv = self.paths.selection / "selection_curve.csv"
        import json
        meta_p = self.paths.selection / "selection_curve.meta.json"
        meta = json.loads(meta_p.read_text()); meta["probe_hash"] = "stale"; meta_p.write_text(json.dumps(meta))
        df = pd.read_csv(csv); df["accuracy"] = 0.123; df.to_csv(csv, index=False)      # poisoned rows
        res2 = stages.stage_selection(self.lm, self.cfg, self.paths, self.ps)
        self.assertNotIn(0.123, res2["curve"]["accuracy"].round(3).tolist())

    def test_incompatible_model_is_rejected(self):
        other = tiny_loaded(d=16, n_layers=6)
        with self.assertRaises(CompatibilityError):
            stages.stage_selection(other, self.cfg, self.paths, self.ps)

    def test_frozen_hash_guard_and_final_run(self):
        res = stages.stage_final(self.lm, self.cfg, self.paths, self.ps)
        md = (self.paths.final / "report.md").read_text()
        self.assertIn("Paper-reported reference", md); self.assertIn("SMOKE RUN", md)
        self.assertIn("grouped bootstrap", md)
        s = res["summaries"]
        n = len(self.ps.final)
        for arm in ("original", "static", "gated"):
            self.assertEqual(s[arm]["overall"]["n"], n)
        self.assertEqual(res["transitions"]["gated"]["n"], n)
        for arm in ("original", "static", "gated"):
            self.assertTrue((self.paths.final / f"predictions_{arm}.jsonl").exists())
        self.assertEqual(len(read_json(self.paths.final / "final_eval_log.json")["runs"]), 1)
        stages.stage_final(self.lm, self.cfg, self.paths, self.ps)      # rerun is logged, not hidden
        self.assertEqual(len(read_json(self.paths.final / "final_eval_log.json")["runs"]), 2)
        # tamper with the probe -> frozen hash guard fires
        W = np.load(self.paths.probes_for(self.cfg) / "probe_W.npy")
        np.save(self.paths.probes_for(self.cfg) / "probe_W.npy", W + 1.0)
        try:
            with self.assertRaises(RuntimeError):
                load_frozen(self.paths.selection / "frozen_config.json", self.paths.probes_for(self.cfg), self.paths.vectors)
        finally:
            np.save(self.paths.probes_for(self.cfg) / "probe_W.npy", W)


if __name__ == "__main__":
    unittest.main()
