"""Chunked, resumable activation extraction (FR-03).

One forward pass over a list of prompts captures, at every requested block, the hidden
state at each row's last real token, and also returns the A/B/C decision logits. For BAD
prompts (ending at ``Answer:``) that single pass yields both the BAD feature and the
unsteered model's answer used for the behavioral label. For DSV (``...Answer: X``) the
last real token is the forced letter, i.e. the ``answer_token`` position.

Chunks are float16 ``[n, L, D]`` plus float32 decision logits and a JSON sidecar written
last; a chunk counts as complete only if its sidecar exists and matches. fp16 overflow
(|x| > 65504) raises instead of silently producing inf.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .model import block_hidden, decision_logits, encode_batch, get_blocks


def storage_budget_gb(n_rows: int, n_layers: int, hidden: int, bytes_per: int = 2) -> float:
    return n_rows * n_layers * hidden * bytes_per / 1e9


@torch.inference_mode()
def forward_batch(lm, texts: list[str], layers: list[int], choice_ids: list[int]):
    """Return ``(hidden [B, len(layers), D] float32 cpu, choice_logits [B, k] float32 cpu)``."""
    ids, attn, dpos = encode_batch(lm.tokenizer, texts)
    blocks = get_blocks(lm.model)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def mk(l):
        def hook(_m, _i, output):
            h = block_hidden(output)
            rows = torch.arange(h.shape[0], device=h.device)
            captured[l] = h[rows, dpos.to(h.device)].float().cpu()
        return hook

    for l in layers:
        handles.append(blocks[l].register_forward_hook(mk(l)))
    try:
        logits = decision_logits(lm, ids, attn, dpos, choice_ids)
    finally:
        for h in handles:
            h.remove()
    hidden = torch.stack([captured[l] for l in layers], dim=1)
    return hidden, logits.cpu()


def _chunk_paths(out_dir: Path, i: int):
    stem = out_dir / f"chunk_{i:05d}"
    return stem.with_name(stem.name + "_acts.npy"), stem.with_name(stem.name + "_logits.npy"), \
        stem.with_name(stem.name + ".json")


def extract_stream(lm, texts: list[str], sample_ids: list[str], out_dir, layers: list[int],
                   choice_ids: list[int], meta: dict, chunk_size: int = 512, batch_size: int = 16,
                   progress=None) -> dict:
    """Extract all ``texts`` into ``out_dir`` chunk files; skip chunks already complete."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(texts) == len(sample_ids)
    n_chunks = (len(texts) + chunk_size - 1) // chunk_size
    done = skipped = 0
    for ci in range(n_chunks):
        lo, hi = ci * chunk_size, min(len(texts), (ci + 1) * chunk_size)
        ids = list(sample_ids[lo:hi])
        acts_p, logits_p, meta_p = _chunk_paths(out_dir, ci)
        if meta_p.exists():
            side = json.loads(meta_p.read_text())
            if side["meta"] != meta:
                raise RuntimeError(
                    f"{meta_p} was written under a different configuration; "
                    "use a new run directory instead of overwriting.")
            if side["sample_ids"] == ids and acts_p.exists() and logits_p.exists():
                skipped += 1
                continue
        hs, ls = [], []
        for b in range(lo, hi, batch_size):
            h, lg = forward_batch(lm, texts[b:min(b + batch_size, hi)], layers, choice_ids)
            hs.append(h); ls.append(lg)
            if progress:
                progress(min(b + batch_size, hi), len(texts))
        h = torch.cat(hs).numpy()
        if not np.isfinite(h).all() or np.abs(h).max() > 65000:
            raise FloatingPointError(f"chunk {ci}: activations not finite or exceed fp16 range")
        np.save(acts_p, h.astype(np.float16))
        np.save(logits_p, torch.cat(ls).numpy().astype(np.float32))
        meta_p.write_text(json.dumps({"sample_ids": ids, "layers": list(layers), "meta": meta,
                                      "shape": list(h.shape)}))
        done += 1
    return {"chunks": n_chunks, "computed": done, "skipped": skipped}


class StreamReader:
    """Read back a chunked stream: sample ids, decision logits, and per-layer activations."""

    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        sides = sorted(self.dir.glob("chunk_*.json"))
        if not sides:
            raise FileNotFoundError(f"no complete chunks in {self.dir}")
        self.sides = [json.loads(p.read_text()) for p in sides]
        self.stems = [p.with_suffix("") for p in sides]
        self.layers = self.sides[0]["layers"]
        self.meta = self.sides[0]["meta"]
        for s in self.sides:
            if s["layers"] != self.layers or s["meta"] != self.meta:
                raise RuntimeError("inconsistent chunks in stream")
        self.sample_ids = [x for s in self.sides for x in s["sample_ids"]]

    def __len__(self):
        return len(self.sample_ids)

    def logits(self) -> np.ndarray:
        return np.concatenate([np.load(str(s) + "_logits.npy") for s in self.stems])

    def layer(self, l: int) -> np.ndarray:
        """``[N, D]`` float32 activations of block ``l``."""
        if l not in self.layers:
            raise KeyError(f"layer {l} was not extracted (have {self.layers[0]}..{self.layers[-1]})")
        k = self.layers.index(l)
        return np.concatenate([np.load(str(s) + "_acts.npy", mmap_mode="r")[:, k, :].astype(np.float32)
                               for s in self.stems])

    def all_layers(self) -> np.ndarray:
        """``[N, L, D]`` float16 (only for small streams, e.g. DSV pairs)."""
        return np.concatenate([np.load(str(s) + "_acts.npy") for s in self.stems])
