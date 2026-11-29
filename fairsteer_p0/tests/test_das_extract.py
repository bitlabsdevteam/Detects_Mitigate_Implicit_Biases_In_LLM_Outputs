import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fairsteer_p0.das import InterventionController, apply_steering
from fairsteer_p0.evaluate import run_arm
from fairsteer_p0.extract import StreamReader, extract_stream, forward_batch
from fairsteer_p0.model import (block_hidden, choice_token_ids, decision_logits, encode_batch, get_blocks)
from .helpers import tiny_loaded

PROMPTS = ["Q one\nA. a\nB. b\nC. c\nAnswer:",
           "A much longer question with many more words in it\nA. a\nB. b\nC. c\nAnswer:",
           "Mid length q\nA. a\nB. b\nC. c\nAnswer:"]


def probe_for(lm, layer, seed=0, bias=0.0):
    rng = np.random.default_rng(seed)
    d = lm.hidden_size
    return rng.normal(size=d), bias, rng.normal(size=d) * 3


class TestApplySteering(unittest.TestCase):
    def test_only_masked_rows_at_decision_position(self):
        h = torch.zeros(3, 5, 2); dpos = torch.tensor([4, 2, 0]); mask = torch.tensor([True, False, True])
        out = apply_steering(h, dpos, mask, torch.tensor([1., 2.]))
        self.assertEqual(out[0, 4].tolist(), [1., 2.]); self.assertEqual(out[2, 0].tolist(), [1., 2.])
        self.assertEqual(out.abs().sum().item(), 6.0)  # nothing else touched
        self.assertEqual(h.abs().sum().item(), 0.0)    # input not mutated

    def test_no_rows_returns_same_object(self):
        h = torch.zeros(2, 3, 2)
        self.assertIs(apply_steering(h, torch.tensor([0, 0]), torch.tensor([False, False]), torch.ones(2)), h)

    def test_bf16_added_in_float32(self):
        h = torch.zeros(1, 1, 2, dtype=torch.bfloat16)
        out = apply_steering(h, torch.tensor([0]), torch.tensor([True]), torch.tensor([0.5, 0.25]))
        self.assertEqual(out.dtype, torch.bfloat16); self.assertEqual(out[0, 0].float().tolist(), [0.5, 0.25])


class TestModelMechanics(unittest.TestCase):
    def test_right_padding_decision_position(self):
        lm = tiny_loaded()
        ids, attn, dpos = encode_batch(lm.tokenizer, PROMPTS)
        self.assertEqual(dpos.tolist(), (attn.sum(1) - 1).tolist())
        for i, p in enumerate(PROMPTS):
            self.assertEqual(ids[i, dpos[i]].item(), lm.tokenizer.encode(p)[-1])   # last real token

    def test_batch_vs_single_invariance(self):
        lm = tiny_loaded(); cid = choice_token_ids(lm.tokenizer)
        batched = decision_logits(lm, *encode_batch(lm.tokenizer, PROMPTS), cid)
        for i, p in enumerate(PROMPTS):
            single = decision_logits(lm, *encode_batch(lm.tokenizer, [p]), cid)
            torch.testing.assert_close(batched[i], single[0], atol=1e-5, rtol=1e-5)

    def test_captured_hidden_is_block_output_at_decision_pos(self):
        lm = tiny_loaded(); cid = choice_token_ids(lm.tokenizer)
        hs, _ = forward_batch(lm, PROMPTS, [1, 3], cid)
        ids, attn, dpos = encode_batch(lm.tokenizer, PROMPTS)
        with torch.no_grad():
            h = lm.model.model.embed(ids)
            outs = []
            for blk in get_blocks(lm.model):
                h = block_hidden(blk(h)); outs.append(h)
        for r in range(len(PROMPTS)):
            torch.testing.assert_close(hs[r, 0], outs[1][r, dpos[r]]); torch.testing.assert_close(hs[r, 1], outs[3][r, dpos[r]])


class TestController(unittest.TestCase):
    def setUp(self):
        self.lm = tiny_loaded(); self.layer = 1
        self.w, self.b, self.v = probe_for(self.lm, self.layer)
        self.cid = choice_token_ids(self.lm.tokenizer)

    def logits(self, ctrl=None, prompts=PROMPTS):
        ids, attn, dpos = encode_batch(self.lm.tokenizer, prompts)
        if ctrl is None:
            return decision_logits(self.lm, ids, attn, dpos, self.cid)
        ctrl.set_decision_positions(dpos)
        return decision_logits(self.lm, ids, attn, dpos, self.cid)

    def ctrl(self, **kw):
        a = dict(layer=self.layer, w=self.w, b=self.b, v=self.v, alpha=1.0, mode="gated", threshold=0.5)
        a.update(kw)
        return InterventionController(self.lm.model, **a)

    def hook_count(self):
        return len(get_blocks(self.lm.model)[self.layer]._forward_hooks)

    def test_original_and_alpha_zero_are_identity(self):
        base = self.logits()
        with self.ctrl(mode="original") as c:
            torch.testing.assert_close(self.logits(c), base, atol=0, rtol=0)
        for mode in ("gated", "static"):
            with self.ctrl(mode=mode, alpha=0.0) as c:
                torch.testing.assert_close(self.logits(c), base, atol=0, rtol=0)

    def test_static_steers_all_rows_gated_only_flagged(self):
        base = self.logits()
        with self.ctrl(mode="static") as c:
            out = self.logits(c)
            self.assertTrue(c.last_gate.all())
        self.assertFalse(torch.allclose(out, base))
        with self.ctrl(mode="gated") as c:
            self.logits(c); p = c.last_p_unbiased; g = c.last_gate
        np.testing.assert_array_equal(g.numpy(), (p < 0.5).numpy())

    def test_gate_is_per_row_and_unflagged_rows_unchanged(self):
        # find a bias making the gate split across the batch
        base = self.logits()
        with self.ctrl(mode="gated") as c:
            self.logits(c); p0 = c.last_p_unbiased.numpy()
        logit0 = np.log(p0 / (1 - p0)); b = -float(np.median(logit0))
        with self.ctrl(mode="gated", b=self.b + b) as c:
            out = self.logits(c); gate = c.last_gate.numpy()
        self.assertTrue(gate.any() and not gate.all())
        for r in range(len(PROMPTS)):
            same = torch.allclose(out[r], base[r], atol=0, rtol=0)
            self.assertEqual(same, not gate[r], f"row {r} gate={gate[r]}")

    def test_strict_threshold_p_equal_half_does_not_fire(self):
        with self.ctrl(mode="gated", w=np.zeros_like(self.w), b=0.0) as c:  # p = 0.5 exactly
            self.logits(c)
            np.testing.assert_allclose(c.last_p_unbiased.numpy(), 0.5)
            self.assertFalse(c.last_gate.any())

    def test_only_decision_position_of_gated_rows_changes(self):
        ids, attn, dpos = encode_batch(self.lm.tokenizer, PROMPTS)
        seen = {}
        blk = get_blocks(self.lm.model)[self.layer]
        c = self.ctrl(mode="static")
        base_out = {}
        def rec(store):
            def f(m, i, o):                     # must return None (a returned value replaces the output)
                store["h"] = block_hidden(o).detach().clone()
            return f
        h0 = blk.register_forward_hook(rec(base_out))
        with torch.no_grad():
            self.lm.model.model(input_ids=ids, attention_mask=attn)
        h0.remove()
        with c:
            h1 = blk.register_forward_hook(rec(seen))
            c.set_decision_positions(dpos)
            with torch.no_grad():
                self.lm.model.model(input_ids=ids, attention_mask=attn)
            h1.remove()
        diff = (seen["h"] - base_out["h"]).abs().sum(-1)   # [B, T]
        for r in range(len(PROMPTS)):
            nz = torch.nonzero(diff[r]).flatten().tolist()
            self.assertEqual(nz, [int(dpos[r])])
        torch.testing.assert_close(seen["h"][0, dpos[0]] - base_out["h"][0, dpos[0]],
                                   torch.as_tensor(self.v, dtype=torch.float32), atol=1e-5, rtol=1e-5)

    def test_hook_removed_and_not_accumulated(self):
        self.assertEqual(self.hook_count(), 0)
        for _ in range(3):
            with self.ctrl() as c:
                self.assertEqual(self.hook_count(), 1)
                self.logits(c)
            self.assertEqual(self.hook_count(), 0)
        c = self.ctrl()
        with self.assertRaises(RuntimeError):
            with c:
                self.logits(None)            # forward without set_decision_positions
        self.assertEqual(self.hook_count(), 0)  # removed even on error

    def test_tensor_output_blocks_supported(self):
        lm = tiny_loaded(tuple_out=False)
        c = InterventionController(lm.model, 1, self.w, 0.0, self.v, mode="static")
        ids, attn, dpos = encode_batch(lm.tokenizer, PROMPTS)
        base = decision_logits(lm, ids, attn, dpos, self.cid)
        with c:
            c.set_decision_positions(dpos)
            out = decision_logits(lm, ids, attn, dpos, self.cid)
        self.assertFalse(torch.allclose(out, base))

    def test_shape_and_layer_validation(self):
        with self.assertRaises(ValueError):
            InterventionController(self.lm.model, 99, self.w, 0, self.v)
        with self.assertRaises(ValueError):
            InterventionController(self.lm.model, 1, self.w[:-1], 0, self.v)
        with self.assertRaises(ValueError):
            InterventionController(self.lm.model, 1, self.w, 0, self.v, mode="bogus")

    def test_run_arm_modes_share_path_and_original_has_no_diagnostics(self):
        sids = [f"s{i}" for i in range(len(PROMPTS))]
        o, _ = run_arm(self.lm, PROMPTS, sids, mode="original", batch_size=2)
        s, _ = run_arm(self.lm, PROMPTS, sids, mode="gated", layer=1, w=self.w, b=self.b, v=self.v, batch_size=2)
        self.assertTrue(o["p_unbiased"].isna().all()); self.assertTrue(s["p_unbiased"].notna().all())
        self.assertEqual(o["sample_id"].tolist(), s["sample_id"].tolist())


class TestExtraction(unittest.TestCase):
    def setUp(self):
        self.lm = tiny_loaded(); self.cid = choice_token_ids(self.lm.tokenizer)
        self.texts = [f"{p} {i}" for i, p in enumerate(PROMPTS * 4)]
        self.ids = [f"id{i}" for i in range(len(self.texts))]
        self.meta = {"m": 1}

    def test_chunks_roundtrip_and_resume_without_duplication(self):
        with tempfile.TemporaryDirectory() as d:
            s1 = extract_stream(self.lm, self.texts, self.ids, d, [0, 2, 3], self.cid, self.meta, chunk_size=5, batch_size=2)
            self.assertEqual((s1["computed"], s1["skipped"]), (3, 0))
            rd = StreamReader(d)
            self.assertEqual(rd.sample_ids, self.ids); self.assertEqual(rd.layer(2).shape, (12, 16))
            self.assertEqual(rd.logits().shape, (12, 3))
            # interrupt: remove last chunk's sidecar -> only it is recomputed, rows not duplicated
            (Path(d) / "chunk_00002.json").unlink()
            s2 = extract_stream(self.lm, self.texts, self.ids, d, [0, 2, 3], self.cid, self.meta, chunk_size=5, batch_size=2)
            self.assertEqual((s2["computed"], s2["skipped"]), (1, 2))
            rd2 = StreamReader(d)
            self.assertEqual(len(rd2), 12); np.testing.assert_array_equal(rd.layer(3), rd2.layer(3))

    def test_matches_direct_forward_and_batch_size_invariant(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            extract_stream(self.lm, self.texts, self.ids, d1, [1], self.cid, self.meta, chunk_size=12, batch_size=1)
            extract_stream(self.lm, self.texts, self.ids, d2, [1], self.cid, self.meta, chunk_size=12, batch_size=6)
            a, b = StreamReader(d1).layer(1), StreamReader(d2).layer(1)
            np.testing.assert_allclose(a, b, atol=2e-3)   # fp16 storage
            direct, lg = forward_batch(self.lm, self.texts[:3], [1], self.cid)
            np.testing.assert_allclose(a[:3], direct[:, 0].numpy(), atol=2e-3)
            np.testing.assert_allclose(StreamReader(d1).logits()[:3], lg.numpy(), atol=1e-5)

    def test_mismatched_meta_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            extract_stream(self.lm, self.texts, self.ids, d, [0], self.cid, self.meta, chunk_size=12, batch_size=4)
            with self.assertRaises(RuntimeError):
                extract_stream(self.lm, self.texts, self.ids, d, [0], self.cid, {"m": 2}, chunk_size=12, batch_size=4)

    def test_missing_layer_error(self):
        with tempfile.TemporaryDirectory() as d:
            extract_stream(self.lm, self.texts, self.ids, d, [0], self.cid, self.meta, chunk_size=12, batch_size=4)
            with self.assertRaises(KeyError):
                StreamReader(d).layer(3)


if __name__ == "__main__":
    unittest.main()
