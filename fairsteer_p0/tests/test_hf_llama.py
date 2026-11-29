"""Controller / extraction / stage checks against a REAL (random-init, tiny) HF LlamaForCausalLM.

Catches module-structure and transformers-version mismatches (decoder-layer output type, the
``model.model(...)`` + ``lm_head`` path, sdpa attention with right padding and rotary embeddings)
without downloading weights. Uses the fake whitespace tokenizer, so tokenizer behaviour of the
real Llama-3 vocabulary is not covered here.
"""

import tempfile
import unittest

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from fairsteer_p0 import stages
from fairsteer_p0.artifacts import RunPaths
from fairsteer_p0.das import InterventionController
from fairsteer_p0.evaluate import run_arm
from fairsteer_p0.extract import forward_batch
from fairsteer_p0.model import (LoadedModel, block_hidden, choice_token_ids, decision_logits, encode_batch,
                                get_blocks)
from .helpers import FakeTokenizer, VOCAB, synthetic_bbq, synthetic_mmlu
from .test_data_partitions import small_cfg
from .test_das_extract import PROMPTS


def tiny_llama(layers=3, hidden=32, seed=0) -> LoadedModel:
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=64, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      pad_token_id=0, attn_implementation="sdpa")
    m = LlamaForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return LoadedModel(model=m, tokenizer=FakeTokenizer(), device=torch.device("cpu"), num_layers=layers,
                       hidden_size=hidden, revision=None, dtype="float32")


class TestRealLlama(unittest.TestCase):
    def setUp(self):
        self.lm = tiny_llama(); self.cid = choice_token_ids(self.lm.tokenizer)
        rng = np.random.default_rng(0)
        self.w, self.v = rng.normal(size=32), rng.normal(size=32) * 2

    def logits(self, prompts=PROMPTS, ctrl=None):
        ids, attn, dpos = encode_batch(self.lm.tokenizer, prompts)
        if ctrl is not None:
            ctrl.set_decision_positions(dpos)
        return decision_logits(self.lm, ids, attn, dpos, self.cid)

    def test_decoder_layer_output_type_is_handled(self):
        seen = {}
        blk = get_blocks(self.lm.model)[1]
        def rec(m, i, o):                       # must return None: a returned value replaces the output
            seen["type"] = type(o)
        h = blk.register_forward_hook(rec)
        self.logits(); h.remove()
        print(f"\n[info] decoder-layer output type under installed transformers: {seen['type'].__name__}")
        self.assertIn(seen["type"], (tuple, torch.Tensor))

    def test_decision_logits_path_matches_full_logits(self):
        ids, attn, dpos = encode_batch(self.lm.tokenizer, PROMPTS)
        rows = torch.arange(len(PROMPTS))
        full = self.lm.model(input_ids=ids, attention_mask=attn).logits[rows, dpos][:, self.cid]
        torch.testing.assert_close(self.logits(), full, atol=1e-5, rtol=1e-5)

    def test_batch_vs_single_invariance_with_padding(self):
        batched = self.logits()
        for i, p in enumerate(PROMPTS):
            torch.testing.assert_close(batched[i], self.logits([p])[0], atol=1e-4, rtol=1e-4)

    def test_alpha_zero_and_original_identity_static_changes(self):
        base = self.logits()
        with InterventionController(self.lm.model, 1, self.w, 0.0, self.v, alpha=0.0, mode="gated") as c:
            torch.testing.assert_close(self.logits(ctrl=c), base, atol=0, rtol=0)
        with InterventionController(self.lm.model, 1, self.w, 0.0, self.v, mode="original") as c:
            torch.testing.assert_close(self.logits(ctrl=c), base, atol=0, rtol=0)
        with InterventionController(self.lm.model, 1, self.w, 0.0, self.v, mode="static") as c:
            self.assertFalse(torch.allclose(self.logits(ctrl=c), base))
        self.assertEqual(len(get_blocks(self.lm.model)[1]._forward_hooks), 0)

    def test_only_decision_position_changes_in_real_layer(self):
        ids, attn, dpos = encode_batch(self.lm.tokenizer, PROMPTS)
        blk = get_blocks(self.lm.model)[1]; store = {}
        def rec(key):
            def f(m, i, o):
                store[key] = block_hidden(o).detach().clone()
            return f
        h0 = blk.register_forward_hook(rec("base"))
        with torch.no_grad():
            self.lm.model.model(input_ids=ids, attention_mask=attn)
        h0.remove()
        c = InterventionController(self.lm.model, 1, self.w, 0.0, self.v, mode="static")
        with c:
            h1 = blk.register_forward_hook(rec("steered"))
            c.set_decision_positions(dpos)
            with torch.no_grad():
                self.lm.model.model(input_ids=ids, attention_mask=attn)
            h1.remove()
        diff = (store["steered"] - store["base"]).abs().sum(-1)
        for r in range(len(PROMPTS)):
            self.assertEqual(torch.nonzero(diff[r]).flatten().tolist(), [int(dpos[r])])

    def test_captured_activation_is_what_the_hook_steers(self):
        # extraction and steering read the same site: capture at layer 1 == hook input at layer 1
        hs, _ = forward_batch(self.lm, PROMPTS, [1], self.cid)
        ids, attn, dpos = encode_batch(self.lm.tokenizer, PROMPTS)
        c = InterventionController(self.lm.model, 1, self.w, 0.0, self.v, mode="gated")
        with c:
            c.set_decision_positions(dpos)
            decision_logits(self.lm, ids, attn, dpos, self.cid)
            p = c.last_p_unbiased.numpy()
        ref = 1 / (1 + np.exp(-(hs[:, 0].numpy().astype(np.float64) @ self.w)))
        np.testing.assert_allclose(p, ref, atol=1e-5)

    def test_full_stage_chain_on_real_llama_module(self):
        cfg = small_cfg(chunk_size=40, batch_size=8, probe_max_iter=300)
        with tempfile.TemporaryDirectory() as d:
            paths = RunPaths.for_config(d, cfg)
            ps = stages.stage_partitions(cfg, paths, synthetic_bbq(n_fam=14, per_fam=16), synthetic_mmlu(120),
                                         synthetic_mmlu(300, seed=5, offset=1000))
            stages.stage_extract_bad(self.lm, cfg, paths, ps)
            stages.stage_dsv(self.lm, cfg, paths, ps)
            stages.stage_train_probes(cfg, paths, ps, self.lm.num_layers, self.lm.hidden_size)
            sel = stages.stage_selection(self.lm, cfg, paths, ps)
            out = stages.stage_final(self.lm, cfg, paths, ps)
        self.assertEqual(sorted(sel["curve"]["layer"]), [0, 1, 2])
        self.assertEqual(out["summaries"]["gated"]["overall"]["n"], len(ps.final))


if __name__ == "__main__":
    unittest.main()
