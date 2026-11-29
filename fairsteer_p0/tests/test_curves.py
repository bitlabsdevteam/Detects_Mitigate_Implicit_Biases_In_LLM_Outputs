"""Learning curves and train/validation loss metrics for BAD (no model, synthetic blobs)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from fairsteer_p0 import RunConfig
from fairsteer_p0.artifacts import RunPaths
from fairsteer_p0.bad import ConcatReader, fit_logreg, learning_curve, logloss, p_unbiased, train_probes
from fairsteer_p0.curves import pick_layers, plot_layer_summary, plot_learning_curves
from fairsteer_p0 import stages
from .test_bad_dsv import blobs


class ArrReader:
    def __init__(self, arrs): self.arrs, self.layers = arrs, list(range(len(arrs)))
    def layer(self, l): return self.arrs[l]


class TestLearningCurve(unittest.TestCase):
    def setUp(self):
        X, y = blobs(n=400, d=10, seed=1, shift=1.0)
        self.Xtr, self.ytr, self.Xva, self.yva = X[:300], y[:300], X[300:], y[300:]

    def test_logloss_reference(self):
        self.assertAlmostEqual(logloss(np.array([0.5, 0.5]), np.array([0, 1])), np.log(2))
        self.assertLess(logloss(np.array([0.99, 0.01]), np.array([1, 0])), 0.02)

    def test_curve_shape_monotone_objective_and_matches_sklearn_optimum(self):
        c = learning_curve(self.Xtr, self.ytr, self.Xva, self.yva, C=1.0, max_iter=500)
        n = len(c["iteration"])
        for k in ("train_logloss", "val_logloss", "train_accuracy", "val_accuracy", "objective"):
            self.assertEqual(len(c[k]), n)
        self.assertEqual(c["iteration"][0], 0)
        self.assertAlmostEqual(c["train_logloss"][0], np.log(2), places=6)     # zero weights = chance
        obj = np.array(c["objective"])
        self.assertTrue((np.diff(obj) <= 1e-6 * abs(obj[0])).all())            # LBFGS + strong-Wolfe descends
        self.assertLess(c["train_logloss"][-1], c["train_logloss"][0])
        self.assertTrue(c["converged"])
        w, b, _ = fit_logreg(self.Xtr, self.ytr, C=1.0)                        # same objective as the saved probe
        ref = logloss(p_unbiased(self.Xtr, w, b), self.ytr)
        self.assertAlmostEqual(c["train_logloss"][-1], ref, places=3)
        refv = logloss(p_unbiased(self.Xva, w, b), self.yva)
        self.assertAlmostEqual(c["val_logloss"][-1], refv, places=3)

    def test_every_and_max_iter_cap(self):
        c = learning_curve(self.Xtr, self.ytr, self.Xva, self.yva, max_iter=3)
        self.assertFalse(c["converged"]); self.assertEqual(c["n_iter"], 3)
        self.assertEqual(c["iteration"][-1], 3)
        c2 = learning_curve(self.Xtr, self.ytr, self.Xva, self.yva, max_iter=40, every=10)
        self.assertLess(len(c2["iteration"]), 8)
        self.assertEqual(c2["iteration"][-1], c2["n_iter"])                    # final point always recorded

    def test_standardize_curve_runs_and_improves(self):
        c = learning_curve(self.Xtr * 50, self.ytr, self.Xva * 50, self.yva, standardize=True, max_iter=200)
        w, b, _ = fit_logreg(self.Xtr * 50, self.ytr, standardize=True)
        ref = float(((p_unbiased(self.Xva * 50, w, b) >= 0.5) == self.yva).mean())
        self.assertAlmostEqual(c["val_accuracy"][-1], ref, places=6)
        self.assertLess(c["n_iter"], 200)                                      # stops once converged


class TestTrainProbesRecordsLoss(unittest.TestCase):
    def test_per_layer_metrics_have_train_and_val_loss(self):
        X, y = blobs(n=300, d=8, seed=2)
        reader = ArrReader([X, X * 0.1])
        tr, va = np.arange(0, 220), np.arange(220, 300)
        W, b, per = train_probes(reader, y, tr, va, max_iter=300)
        for l in ("0", "1"):
            m = per[l]
            for k in ("train_logloss", "val_logloss", "train_accuracy", "accuracy"):
                self.assertIn(k, m); self.assertTrue(np.isfinite(m[k]))
        w, b0, _ = fit_logreg(X[tr], y[tr], max_iter=300)
        self.assertAlmostEqual(per["0"]["val_logloss"], logloss(p_unbiased(X[va], w, b0), y[va]), places=6)


class TestStageAndPlots(unittest.TestCase):
    def test_pick_layers(self):
        self.assertEqual(pick_layers(list(range(32)), 6)[0], 0); self.assertEqual(pick_layers(list(range(32)), 6)[-1], 31)
        self.assertEqual(pick_layers([3, 4], 6), [3, 4])

    def test_stage_writes_json_and_plots_render(self):
        import matplotlib; matplotlib.use("Agg")
        X, y = blobs(n=300, d=8, seed=3)
        tr, va = np.arange(0, 220), np.arange(220, 300)
        reader = ArrReader([X, X * 0.5])
        cfg = RunConfig().smoke_overrides(); cfg.probe_max_iter = 300
        W, b, per = train_probes(reader, y, tr, va, max_iter=300)
        data = {"reader": reader, "y": y, "train_idx": tr, "val_idx": va}
        with tempfile.TemporaryDirectory() as t:
            paths = RunPaths.for_config(t, cfg)
            curves = stages.stage_learning_curves(cfg, paths, data, [0, 1], max_iter=200)
            self.assertTrue((paths.probes_for(cfg) / "learning_curves.json").is_file())
            png = Path(t) / "c.png"
            plot_learning_curves(curves, per, png); self.assertGreater(png.stat().st_size, 1000)
            png2 = Path(t) / "s.png"
            plot_layer_summary(per, png2); self.assertGreater(png2.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
