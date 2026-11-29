"""Model loading and the batch/position/hook mechanics shared by every stage.

Hook site (O-06, audited): the OUTPUT of decoder block ``i`` (``model.model.layers[i]``),
i.e. the residual stream after block ``i`` = HF ``hidden_states[i+1]`` before the final
norm. Probes, DSVs and steering all use this same site, so there is no pre/post-norm
mismatch at the last layer. Layer indices everywhere in this package are 0-based block
indices; the HF ``hidden_states`` index is ``block + 1``.

Position: sequences are right-padded and the decision position of row ``r`` is
``attention_mask[r].sum() - 1`` (last real token), which is correct under right padding.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .prompts import CHOICE_LETTERS


@dataclass
class LoadedModel:
    model: torch.nn.Module
    tokenizer: object
    device: torch.device
    num_layers: int
    hidden_size: int
    revision: str | None
    dtype: str


# ---- hook-output shim (transformers <=4.5x returns a tuple, newer a tensor) ---- #
def block_hidden(output):
    return output[0] if isinstance(output, tuple) else output


def with_hidden(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + tuple(output[1:])
    return new_hidden


def get_blocks(model):
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "layers"):
        raise AttributeError("expected model.model.layers (Llama/Mistral-style decoder)")
    return inner.layers


# ---- tokenization --------------------------------------------------------------- #
def choice_token_ids(tokenizer, letters=CHOICE_LETTERS) -> list[int]:
    """Token id of ' A'/' B'/... (the first token generated after 'Answer:')."""
    ids = []
    for letter in letters:
        enc = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"' {letter}' encodes to {len(enc)} tokens {enc}; need exactly 1")
        ids.append(int(enc[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"choice token ids are not distinct: {ids}")
    return ids


def check_forced_letter(tokenizer, prompt: str, letter: str) -> None:
    """DSV teacher forcing: tokens of ``prompt`` must be a prefix of ``prompt + ' X'`` and the
    final token must be the choice token (so the answer_token position is the letter)."""
    base = tokenizer.encode(prompt, add_special_tokens=True)
    forced = tokenizer.encode(f"{prompt} {letter}", add_special_tokens=True)
    want = choice_token_ids(tokenizer)[CHOICE_LETTERS.index(letter)]
    if forced[:-1] != base or forced[-1] != want or len(forced) != len(base) + 1:
        raise AssertionError(
            f"forced-letter tokenization mismatch for letter {letter!r}: "
            f"prefix_ok={forced[:-1] == base} last={forced[-1]} want={want}")


def pad_id_of(tokenizer) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if pid is None:
        pid = getattr(tokenizer, "eos_token_id", None)
    return int(pid if pid is not None else 0)


def encode_batch(tokenizer, texts: list[str]):
    """Right-padded ``(input_ids, attention_mask, decision_pos)`` (decision = last real token)."""
    enc = [tokenizer.encode(t, add_special_tokens=True) for t in texts]
    T = max(len(e) for e in enc)
    pad = pad_id_of(tokenizer)
    ids = torch.full((len(enc), T), pad, dtype=torch.long)
    attn = torch.zeros((len(enc), T), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, : len(e)] = torch.tensor(e)
        attn[i, : len(e)] = 1
    dpos = attn.sum(1) - 1
    return ids, attn, dpos


# ---- forward ---------------------------------------------------------------------- #
def decision_logits(lm_or_model, input_ids, attn, dpos, choice_ids):
    """Logits over ``choice_ids`` at each row's decision position (float32, on device).

    Runs the base model, gathers the decision-position state and applies ``lm_head`` only
    there, so a [B, T, vocab] logits tensor is never materialised.
    """
    model = getattr(lm_or_model, "model", lm_or_model) if isinstance(lm_or_model, LoadedModel) else lm_or_model
    device = next(model.parameters()).device
    input_ids, attn = input_ids.to(device), attn.to(device)
    dpos = dpos.to(device)
    rows = torch.arange(input_ids.shape[0], device=device)
    base = getattr(model, "model", None)
    head = getattr(model, "lm_head", None)
    if base is not None and head is not None:
        h = base(input_ids=input_ids, attention_mask=attn).last_hidden_state
        logits = head(h[rows, dpos])
    else:  # fallback: full logits
        logits = model(input_ids=input_ids, attention_mask=attn).logits[rows, dpos]
    return logits[:, choice_ids].float()


def load_model(cfg) -> LoadedModel:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, cfg.dtype)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, revision=cfg.model_revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, revision=cfg.model_revision, torch_dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else None, attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)  # FR-01: the LLM receives no updates
    rev = getattr(model.config, "_commit_hash", None)
    return LoadedModel(model=model, tokenizer=tok, device=next(model.parameters()).device,
                       num_layers=len(get_blocks(model)), hidden_size=model.config.hidden_size,
                       revision=rev, dtype=cfg.dtype)


def pin_model_revision(cfg) -> str:
    """Resolve ``cfg.model_revision`` to a commit hash (if unset) so the run fingerprint pins it.

    Every notebook calls this before computing paths; if the upstream repo changes between
    notebooks the run id changes and the artifacts are not found (loud, intended).
    """
    if cfg.model_revision is None:
        from huggingface_hub import HfApi
        cfg.model_revision = HfApi().model_info(cfg.model_name).sha
    return cfg.model_revision
