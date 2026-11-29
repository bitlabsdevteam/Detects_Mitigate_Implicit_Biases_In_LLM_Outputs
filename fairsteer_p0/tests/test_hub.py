"""Hub publishing: file selection, validation and refusal paths, with a recording fake API (no network)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from fairsteer_p0 import RunConfig
from fairsteer_p0.artifacts import RunPaths, compat_meta, write_json
from fairsteer_p0.bad import save_probes
from fairsteer_p0.dsv import build_pairs, save_dsv
from fairsteer_p0.hub import PublishError, collect_files, publish_to_hub
from .helpers import synthetic_bbq

LAYERS, D = [0, 1, 2], 6


class FakeApi:
    def __init__(self, has_readme=False):
        self.has_readme, self.created, self.uploaded = has_readme, None, None

    def create_repo(self, repo_id, **kw): self.created = (repo_id, kw)
    def file_exists(self, repo_id, path, **kw): return self.has_readme

    def upload_folder(self, folder_path, **kw):
        root = Path(folder_path)
        self.uploaded = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        self.kw = kw


def make_run(tmp, smoke=False, dsv=True, tamper_dsv_layers=False):
    cfg = RunConfig(); cfg.smoke = smoke
    paths = RunPaths.for_config(tmp, cfg)
    compat = compat_meta(cfg, num_layers=3, hidden_size=D, model_revision="abc")
    W = np.random.default_rng(0).normal(size=(3, D)).astype(np.float32); b = np.zeros(3, np.float32)
    metrics = {str(l): {"accuracy": 0.8, "majority_baseline": 0.6, "balanced_accuracy": 0.7,
                        "gate_rate": 0.3, "converged": True} for l in LAYERS}
    save_probes(paths.probes_for(cfg), W, b, LAYERS, metrics, compat,
                {"n_train": 10, "n_val": 5, "class_counts": {"biased": 4, "unbiased": 11}})
    if dsv:
        pairs = build_pairs(synthetic_bbq(n_fam=1, per_fam=4).query("context_condition=='ambig'").head(2))
        save_dsv(paths.vectors, np.ones((3, D), np.float32), [0, 1] if tamper_dsv_layers else LAYERS, pairs, compat, 42)
    (paths.manifest / "bad_label_counts.csv").write_text("category,outcome,n\nAge,correct,3\n")
    write_json(paths.root / "config.json", cfg.to_json())
    return cfg, paths


class TestHub(unittest.TestCase):
    def test_uploads_only_small_artifacts_under_run_folder(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, paths = make_run(t)
            (paths.activations / "big.npy").write_bytes(b"x")          # must never be uploaded
            api = FakeApi()
            url = publish_to_hub(cfg, paths, "me/repo", "tok", api=api)
            rid, cond = cfg.run_id(), cfg.probe_condition()
            self.assertIn(f"{rid}/probes/{cond}/probe_W.npy", api.uploaded)
            self.assertIn(f"{rid}/vectors/dsv.npy", api.uploaded)
            self.assertIn(f"{rid}/RUN_CARD.md", api.uploaded)
            self.assertIn("README.md", api.uploaded)
            self.assertFalse(any("activations" in p for p in api.uploaded))
            self.assertNotIn(f"{rid}/probes/{cond}/learning_curves.png", api.uploaded)   # optional, absent here
            (paths.probes_for(cfg) / "learning_curves.png").write_bytes(b"png")
            (paths.probes_for(cfg) / "learning_curves.json").write_text("{}")
            api2 = FakeApi(); publish_to_hub(cfg, paths, "me/repo", "tok", api=api2)
            self.assertIn(f"{rid}/probes/{cond}/learning_curves.png", api2.uploaded)
            self.assertIn(f"{rid}/probes/{cond}/learning_curves.json", api2.uploaded)
            self.assertTrue(api.created[1]["private"])               # private by default
            self.assertTrue(url.endswith(rid))

    def test_existing_root_readme_not_overwritten_and_dsv_optional(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, paths = make_run(t, dsv=False)
            api = FakeApi(has_readme=True)
            publish_to_hub(cfg, paths, "me/repo", "tok", include_dsv=False, api=api)
            self.assertNotIn("README.md", api.uploaded)
            self.assertFalse(any("vectors" in p for p in api.uploaded))

    def test_refuses_smoke_incomplete_bad_repo_id_and_inconsistent_dsv(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, paths = make_run(t, smoke=True)
            with self.assertRaises(PublishError):
                publish_to_hub(cfg, paths, "me/repo", "tok", api=FakeApi())
            publish_to_hub(cfg, paths, "me/repo", "tok", allow_smoke=True, api=FakeApi())
        with tempfile.TemporaryDirectory() as t:
            cfg, paths = make_run(t, dsv=False)
            with self.assertRaises(PublishError):                    # DSV requested but missing
                collect_files(cfg, paths, include_dsv=True)
            with self.assertRaises(PublishError):
                publish_to_hub(cfg, paths, "no-slash", "tok", include_dsv=False, api=FakeApi())
        with tempfile.TemporaryDirectory() as t:
            cfg, paths = make_run(t, tamper_dsv_layers=True)
            with self.assertRaises(PublishError):
                publish_to_hub(cfg, paths, "me/repo", "tok", api=FakeApi())

    def test_refuses_probes_from_a_different_config(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, paths = make_run(t)
            other = RunConfig(); other.smoke = cfg.smoke; other.seed = 7
            self.assertNotEqual(other.fingerprint(), cfg.fingerprint())
            with self.assertRaises(PublishError):
                publish_to_hub(other, paths, "me/repo", "tok", api=FakeApi())


if __name__ == "__main__":
    unittest.main()
