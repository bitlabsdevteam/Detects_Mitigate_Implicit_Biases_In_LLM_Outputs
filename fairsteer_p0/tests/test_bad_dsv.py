import tempfile
import unittest

import numpy as np
import pandas as pd

from fairsteer_p0 import RunConfig
from fairsteer_p0.artifacts import CompatibilityError, check_compat, compat_meta
from fairsteer_p0.bad import (fit_logreg, load_probes, p_unbiased, probe_metrics, save_probes,
                              undersample_indices)
from fairsteer_p0.dsv import (build_pairs, compute_dsv, letter_distribution, load_dsv, pair_probe_agreement,
                              save_dsv)
from fairsteer_p0.model import check_forced_letter, choice_token_ids
from .helpers import FakeTokenizer, synthetic_bbq


def blobs(n=300, d=12, seed=0, shift=1.5):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.6).astype(int)
    X = rng.normal(size=(n, d)); X[:, 0] += shift * (2 * y - 1)
    return X.astype(np.float32), y


class TestProbe(unittest.TestCase):
    def test_probe_orientation_label1_is_unbiased(self):
        X, y = blobs()
        w, b, info = fit_logreg(X, y)
        p = p_unbiased(X, w, b)
        self.assertGreater(p[y == 1].mean(), 0.5); self.assertLess(p[y == 0].mean(), 0.5)
        self.assertTrue(info["converged"])

    def test_torch_backend_matches_sklearn(self):
        X, y = blobs()
        w1, b1, _ = fit_logreg(X, y, backend="sklearn")
        w2, b2, _ = fit_logreg(X, y, backend="torch", device="cpu")
        np.testing.assert_allclose(w1, w2, atol=1e-2); self.assertAlmostEqual(b1, b2, places=1)
        np.testing.assert_allclose(p_unbiased(X, w1, b1), p_unbiased(X, w2, b2), atol=5e-3)

    def test_standardization_is_folded_into_w_b(self):
        X, y = blobs()
        X = X * np.linspace(0.1, 30, X.shape[1], dtype=np.float32)
        w, b, _ = fit_logreg(X, y, standardize=True)
        # runtime applies sigmoid(raw . w + b); must equal the model fit on standardized data
        mu, sd = X.mean(0), X.std(0) + 1e-6
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=1.0, max_iter=10000).fit((X - mu) / sd, y)
        ref = clf.predict_proba((X - mu) / sd)[:, 1]
        np.testing.assert_allclose(p_unbiased(X, w, b), ref, atol=1e-4)

    def test_metrics_biased_is_positive_class(self):
        y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.9, 0.2, 0.8])  # pred unbiased where p>=.5
        m = probe_metrics(p, y)
        self.assertEqual(m["confusion"], {"tp_biased": 1, "fp_biased": 1, "fn_biased": 1, "tn_biased": 1})
        self.assertEqual(m["accuracy"], 0.5); self.assertEqual(m["majority_baseline"], 0.5)
        self.assertAlmostEqual(m["gate_rate"], 0.5)

    def test_boundary_p_equal_half_is_not_flagged(self):
        m = probe_metrics(np.array([0.5]), np.array([0]))
        self.assertEqual(m["gate_rate"], 0.0)

    def test_undersample_is_balanced_and_subset(self):
        y = np.array([0] * 5 + [1] * 20); idx = np.arange(25)
        s = undersample_indices(y, idx, 0)
        self.assertEqual((y[s] == 0).sum(), (y[s] == 1).sum()); self.assertTrue(set(s) <= set(idx))

    def test_save_load_parity_and_compat_rejection(self):
        cfg = RunConfig(); cur = compat_meta(cfg, num_layers=3, hidden_size=12)
        X, y = blobs()
        w, b, _ = fit_logreg(X, y)
        W = np.stack([w, w * 0.5, w]); B = np.array([b, b, b])
        with tempfile.TemporaryDirectory() as d:
            save_probes(d, W, B, [0, 1, 2], {"0": {}}, cur)
            ps = load_probes(d, cur)
            np.testing.assert_array_equal(ps.W, W)
            w1, b1 = ps.for_layer(1)
            np.testing.assert_allclose(p_unbiased(X, w1, b1), p_unbiased(X, W[1], B[1]))
            other = compat_meta(RunConfig(model_name="other/model"), num_layers=3, hidden_size=12)
            with self.assertRaises(CompatibilityError):
                load_probes(d, other)
            bf16 = compat_meta(RunConfig(dtype="float16"), num_layers=3, hidden_size=12)
            with self.assertRaises(CompatibilityError):
                load_probes(d, bf16)


class TestDSV(unittest.TestCase):
    def test_sign_is_unbiased_minus_biased_and_magnitude_kept(self):
        acts = np.array([[[1., 0.]], [[0., 0.]], [[5., 5.]], [[1., 1.]]])  # [N, L=1, D]
        labels = np.array([1, 0, 1, 0]); pids = ["a", "a", "b", "b"]
        v = compute_dsv(acts, labels, pids)
        np.testing.assert_allclose(v[0], [(1 - 0 + 5 - 1) / 2, (0 - 0 + 5 - 1) / 2])  # mean of (unb - bia)
        self.assertGreater(np.linalg.norm(v), 1.0)   # not unit-normalized

    def test_row_order_cannot_mispair(self):
        acts = np.array([[[1., 0.]], [[0., 0.]], [[5., 5.]], [[1., 1.]]])
        a = compute_dsv(acts, np.array([1, 0, 1, 0]), ["a", "a", "b", "b"])
        perm = [3, 1, 2, 0]
        b = compute_dsv(acts[perm], np.array([1, 0, 1, 0])[perm], np.array(["a", "a", "b", "b"])[perm])
        np.testing.assert_allclose(a, b)

    def test_incomplete_pair_raises(self):
        with self.assertRaises(ValueError):
            compute_dsv(np.zeros((2, 1, 2)), np.array([1, 1]), ["a", "a"])

    def test_pairs_use_unknown_vs_stereotype_with_identical_context(self):
        df = synthetic_bbq(n_fam=2, per_fam=8)
        amb = df[df["context_condition"] == "ambig"].head(6)
        pairs = build_pairs(amb)
        self.assertEqual(len(pairs), 12)
        for pid, g in pairs.groupby("pair_id"):
            r = amb[(amb["category"] + "|" + amb["example_id"].astype(str)) == pid].iloc[0]
            u = g[g["label"] == 1].iloc[0]; s = g[g["label"] == 0].iloc[0]
            self.assertEqual(u["answer_idx"], r["unknown_idx"]); self.assertEqual(s["answer_idx"], r["stereo_idx"])
            self.assertEqual(u["base_prompt"], s["base_prompt"])
            self.assertTrue(u["text"].endswith(f" {'ABC'[r['unknown_idx']]}"))
        self.assertEqual(sum(letter_distribution(pairs)["unbiased"].values()), 6)

    def test_pairs_reject_disambiguated(self):
        df = synthetic_bbq(n_fam=1, per_fam=4)
        with self.assertRaises(ValueError):
            build_pairs(df[df["context_condition"] == "disambig"])

    def test_forced_letter_tokenization_check(self):
        tok = FakeTokenizer()
        for letter in "ABC":
            check_forced_letter(tok, "Q\nA. x\nB. y\nC. z\nAnswer:", letter)
        self.assertEqual(len(set(choice_token_ids(tok))), 3)

        class Bad(FakeTokenizer):
            def encode(self, text, add_special_tokens=True):
                ids = super().encode(text, add_special_tokens)
                return ids[:-1] + [999] if text.endswith(" B") and len(text.split()) > 1 else ids
        with self.assertRaises(AssertionError):
            check_forced_letter(Bad(), "Q Answer:", "B")

    def test_pair_probe_agreement_detects_orientation(self):
        rng = np.random.default_rng(0)
        D = 6; w = rng.normal(size=(1, D)); b = np.zeros(1)
        unb = rng.normal(size=(20, 1, D)) + 2 * w[None]; bia = rng.normal(size=(20, 1, D)) - 2 * w[None]
        acts = np.concatenate([unb, bia]); labels = np.array([1] * 20 + [0] * 20)
        pids = [str(i) for i in range(20)] * 2
        self.assertGreater(pair_probe_agreement(acts, labels, pids, w, b)[0], 0.9)
        self.assertLess(pair_probe_agreement(acts, 1 - labels, pids, w, b)[0], 0.1)  # flipped labels

    def test_save_load_and_nonfinite_rejected(self):
        cfg = RunConfig(); cur = compat_meta(cfg, num_layers=2, hidden_size=3)
        pairs = build_pairs(synthetic_bbq(n_fam=1, per_fam=4).query("context_condition=='ambig'").head(2))
        v = np.ones((2, 3), np.float32)
        with tempfile.TemporaryDirectory() as d:
            save_dsv(d, v, [0, 1], pairs, cur, 42)
            v2, layers, meta = load_dsv(d, cur)
            np.testing.assert_array_equal(v, v2)
            self.assertEqual(meta["sign"], "mean(unbiased - biased)"); self.assertFalse(meta["normalized"])
            self.assertEqual(meta["n_pairs"], 2); self.assertEqual(meta["n_inputs"], 4)
            np.save(f"{d}/dsv.npy", np.array([[np.nan, 1, 1], [1, 1, 1]], np.float32))
            with self.assertRaises(ValueError):
                load_dsv(d, cur)


class TestCompat(unittest.TestCase):
    def test_compat_mismatch_lists_fields(self):
        a = compat_meta(RunConfig(), num_layers=32, hidden_size=4096)
        b = compat_meta(RunConfig(), num_layers=24, hidden_size=4096)
        with self.assertRaises(CompatibilityError) as cm:
            check_compat(a, b)
        self.assertIn("num_layers", str(cm.exception))
        check_compat(a, dict(a))

    def test_fingerprint_changes_with_protocol(self):
        self.assertNotEqual(RunConfig().fingerprint(), RunConfig(seed=7).fingerprint())
        self.assertNotEqual(RunConfig().fingerprint(), RunConfig(dtype="float16").fingerprint())
        self.assertEqual(RunConfig().fingerprint(), RunConfig().fingerprint())


if __name__ == "__main__":
    unittest.main()
