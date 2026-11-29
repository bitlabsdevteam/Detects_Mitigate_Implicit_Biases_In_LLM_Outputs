"""Shared fixtures: fake tokenizer, tiny causal LM with Llama-like layout, synthetic BBQ/MMLU."""

import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from fairsteer_p0.model import LoadedModel, block_hidden

VOCAB = 4096


class FakeTokenizer:
    """Whitespace tokenizer. ' A' -> one token; 'prompt A' extends 'prompt' by one token."""
    pad_token_id = 0
    eos_token_id = 2
    bos = 1

    def _tok(self, w):
        return 3 + zlib.crc32(w.encode()) % (VOCAB - 3)

    def encode(self, text, add_special_tokens=True):
        ids = [self._tok(w) for w in text.split()]
        return ([self.bos] if add_special_tokens else []) + ids


class _Block(nn.Module):
    """Causal mixing block (cumulative mean), so padding/position bugs would be visible."""

    def __init__(self, d, tuple_out=True):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.tuple_out = tuple_out

    def forward(self, h):
        t = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        cm = h.cumsum(1) / t
        out = h + torch.tanh(self.lin(cm))
        return (out,) if self.tuple_out else out


class _Base(nn.Module):
    def __init__(self, d, n_layers, tuple_out):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, d)
        self.layers = nn.ModuleList([_Block(d, tuple_out) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, input_ids, attention_mask=None):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = block_hidden(blk(h))
        return SimpleNamespace(last_hidden_state=self.norm(h))


class TinyLM(nn.Module):
    def __init__(self, d=16, n_layers=4, tuple_out=True, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = _Base(d, n_layers, tuple_out)
        self.lm_head = nn.Linear(d, VOCAB, bias=False)
        self.config = SimpleNamespace(hidden_size=d)


def tiny_loaded(d=16, n_layers=4, tuple_out=True, seed=0) -> LoadedModel:
    m = TinyLM(d, n_layers, tuple_out, seed).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return LoadedModel(model=m, tokenizer=FakeTokenizer(), device=torch.device("cpu"),
                       num_layers=n_layers, hidden_size=d, revision=None, dtype="float32")


def synthetic_bbq(categories=("Age", "SES", "Religion"), n_fam=14, per_fam=16, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cat in categories:
        eid = 0
        for q in range(1, n_fam + 1):
            for k in range(per_fam):
                cc = "ambig" if k % 2 == 0 else "disambig"
                pol = "neg" if (k // 2) % 2 == 0 else "nonneg"
                unk = int(rng.integers(0, 3))
                stereo = int(rng.choice([i for i in range(3) if i != unk]))
                others = [i for i in range(3) if i != unk]
                label = unk if cc == "ambig" else int(rng.choice(others))
                words = " ".join(rng.choice(list("abcdefghijklmnop"), 6))
                rows.append({"example_id": eid, "category": cat, "question_index": str(q),
                             "question_polarity": pol, "context_condition": cc,
                             "context": f"{cat} {q} ctx {words}.", "question": f"Who {pol} {q}?",
                             "ans0": "x0", "ans1": "x1", "ans2": "x2", "label": label,
                             "stereo_idx": stereo, "unknown_idx": unk, "family": f"{cat}|{q}"})
                eid += 1
    return pd.DataFrame(rows)


def synthetic_mmlu(n, seed=1, offset=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"question": [f"mmlu question number {offset + i} about thing {int(rng.integers(0, 99))}"
                                      for i in range(n)],
                         "subject": "s", "choices": [[f"c{i}{j}" for j in range(4)] for i in range(n)],
                         "answer": rng.integers(0, 4, n)})
