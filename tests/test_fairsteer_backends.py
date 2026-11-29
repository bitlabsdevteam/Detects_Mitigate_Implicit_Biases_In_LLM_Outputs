"""Backend mechanics tests using a fake tokenizer (no model weights).

Validates the two things most likely to harbor index bugs: batch construction
(right-pad + decision position + answer slot) and the steering gather/gate math.
Run: python -m unittest tests.test_fairsteer_backends -v
"""

from __future__ import annotations

import types
import unittest

import numpy as np
import torch

from fairsteer.backends import (
    ARMBackend,
    DiffusionGemmaBackend,
    LLaDABackend,
    apply_steering,
    LLADA_MASK_ID,
)


class FakeTokenizer:
    """Char-level tokenizer; ids are code points. Vocab >= 256."""

    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return types.SimpleNamespace(input_ids=[ord(c) for c in text])

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        content = messages[0]["content"]
        return [ord(c) for c in content]  # no special wrapping for the fake


class ApplySteeringTests(unittest.TestCase):
    def test_only_biased_rows_at_decision_pos(self):
        h = torch.zeros(3, 5, 4)
        dpos = torch.tensor([4, 2, 3])
        biased = torch.tensor([True, False, True])
        delta = torch.ones(4) * 2.0
        out = apply_steering(h, dpos, biased, delta)
        # row0 pos4 steered, row1 untouched, row2 pos3 steered
        self.assertTrue(torch.equal(out[0, 4], torch.full((4,), 2.0)))
        self.assertTrue(torch.equal(out[1], torch.zeros(5, 4)))
        self.assertTrue(torch.equal(out[2, 3], torch.full((4,), 2.0)))
        # non-decision positions of steered rows stay zero
        self.assertTrue(torch.equal(out[0, 0], torch.zeros(4)))

    def test_no_biased_rows_is_noop_same_object(self):
        h = torch.zeros(2, 3, 4)
        out = apply_steering(h, torch.tensor([2, 1]), torch.tensor([False, False]), torch.ones(4))
        self.assertIs(out, h)


class ARMBatchTests(unittest.TestCase):
    def setUp(self):
        self.b = ARMBackend(model=None, tokenizer=FakeTokenizer(), device="cpu")

    def test_choice_ids_space_prefixed_letter(self):
        self.assertEqual(self.b.choice_token_ids(), [ord("A"), ord("B"), ord("C")])

    def test_right_pad_and_decision_is_last_real_token(self):
        ids, attn, dpos = self.b.build_batch(["ab", "abcd"])
        self.assertEqual(tuple(ids.shape), (2, 4))
        self.assertEqual(dpos.tolist(), [1, 3])  # last real token index
        self.assertEqual(attn[0].tolist(), [1, 1, 0, 0])
        self.assertEqual(ids[0, 1].item(), ord("b"))

    def test_teacher_forced_letter_is_final_token(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], answer_letters=["A"])
        # decision token = the appended " A" -> last char 'A'
        self.assertEqual(ids[0, dpos[0]].item(), ord("A"))


class LLaDABatchTests(unittest.TestCase):
    def setUp(self):
        self.b = LLaDABackend(model=None, tokenizer=FakeTokenizer(), device="cpu")

    def test_mask_slot_appended_at_decision_pos(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], answer_letters=None)
        self.assertEqual(ids[0, dpos[0]].item(), LLADA_MASK_ID)  # answer slot is MASK

    def test_letter_slot_for_dsv(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], answer_letters=["B"])
        self.assertEqual(ids[0, dpos[0]].item(), ord("B"))

    def test_decision_pos_is_after_prompt(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], None)
        # prompt 'Answer:' is 7 chars -> mask at index 7
        self.assertEqual(dpos[0].item(), 7)
        self.assertEqual(attn[0].sum().item(), 8)


class DiffusionGemmaBatchTests(unittest.TestCase):
    DG_MASK = 250000  # explicit sentinel; fake tokenizer has no mask_token_id

    def setUp(self):
        self.b = DiffusionGemmaBackend(
            model=None, tokenizer=FakeTokenizer(), device="cpu", mask_id=self.DG_MASK
        )

    def test_requires_a_mask_id(self):
        with self.assertRaises(ValueError):
            DiffusionGemmaBackend(model=None, tokenizer=FakeTokenizer(), device="cpu")

    def test_mask_slot_uses_configured_sentinel(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], answer_letters=None)
        self.assertEqual(ids[0, dpos[0]].item(), self.DG_MASK)

    def test_letter_slot_for_dsv(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], answer_letters=["B"])
        self.assertEqual(ids[0, dpos[0]].item(), ord("B"))

    def test_decision_pos_is_after_prompt(self):
        ids, attn, dpos = self.b.build_batch(["Answer:"], None)
        self.assertEqual(dpos[0].item(), 7)  # 'Answer:' = 7 chars -> slot at index 7
        self.assertEqual(attn[0].sum().item(), 8)


if __name__ == "__main__":
    unittest.main()
