"""Model backends: where FairSteer touches the network.

Two backends behind one interface:

* :class:`ARMBackend` -- autoregressive (Llama-2-chat, Mistral-instruct). The
  decision sits in the **last prompt token** (``Answer:``); ``logits`` there are
  the next-token distribution over {A,B,C}. Layers: ``model.model.layers``.
* :class:`LLaDABackend` -- LLaDA masked diffusion. The answer is a single
  ``[MASK]`` (id 126336) in the assistant slot; ``logits`` at that position are
  the answer distribution. Layers: ``model.model.transformer.blocks``.

Both share one mechanism: right-pad a batch, record each row's **decision
position**, run a forward pass while hooks capture the residual activation at
that position per layer, and read the decision-position logits. Steering adds
``alpha * dsv`` at the decision position of rows the probe flags as biased.

These classes require a GPU + the model weights and are validated on the A100,
not in CI. The position/gating *mechanics* are unit-tested with a tiny fake
model in tests/test_fairsteer_backends.py.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .config import LABEL_BIASED
from .prompts import CHOICE_LETTERS

LLADA_MASK_ID = 126336


def apply_steering(hidden, decision_pos, biased_mask, delta):
    """Add ``delta`` to ``hidden`` at each row's decision position, for biased rows.

    Pure tensor op (no model), so the index/gating math is unit-tested directly.
    ``hidden`` [B,T,D], ``decision_pos`` [B], ``biased_mask`` [B] bool, ``delta`` [D].
    Returns a new tensor; unbiased rows are untouched.
    """
    if not bool(biased_mask.any()):
        return hidden
    steered = hidden.clone()
    rows = torch.nonzero(biased_mask, as_tuple=False).flatten()
    pos = decision_pos.to(steered.device)[rows]
    steered[rows, pos, :] = steered[rows, pos, :] + delta.to(steered.device, steered.dtype)
    return steered


class FairSteerBackend:
    """Shared batching / hook machinery. Subclasses implement model specifics."""

    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self._cur_decision_pos: torch.Tensor | None = None

    # --- to implement per model family ---------------------------------------
    def get_layers(self):
        raise NotImplementedError

    def choice_token_ids(self) -> list[int]:
        raise NotImplementedError

    def build_batch(self, prompts, answer_letters=None):
        """Return (input_ids[B,T], attention_mask[B,T], decision_pos[B])."""
        raise NotImplementedError

    def _forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    # --- shared ops ----------------------------------------------------------
    @torch.no_grad()
    def _forward_capture(self, prompts, answer_letters, layers):
        layers = list(layers)
        input_ids, attn, dpos = self.build_batch(prompts, answer_letters)
        input_ids, attn, dpos = input_ids.to(self.device), attn.to(self.device), dpos.to(self.device)
        captured: dict[int, torch.Tensor] = {}
        layer_modules = self.get_layers()
        handles = []

        def mk(layer_idx):
            def hook(_m, _i, output):
                h = output[0] if isinstance(output, tuple) else output
                rows = torch.arange(h.shape[0], device=h.device)
                captured[layer_idx] = h[rows, dpos, :].detach().to("cpu", torch.float32)
            return hook

        for l in layers:
            handles.append(layer_modules[l].register_forward_hook(mk(l)))
        try:
            logits = self._forward(input_ids, attn)
        finally:
            for hd in handles:
                hd.remove()

        rows = torch.arange(logits.shape[0], device=logits.device)
        decision_logits = logits[rows, dpos, :].detach().to("cpu", torch.float32)
        hidden = torch.stack([captured[l] for l in layers], dim=1)  # [B, L, D]
        return hidden.numpy(), decision_logits

    def extract_activations(self, prompts, answer_letters=None, layers=None, batch_size=8):
        if layers is None:
            layers = range(len(self.get_layers()))
        layers = list(layers)
        out = []
        for i in range(0, len(prompts), batch_size):
            bp = prompts[i : i + batch_size]
            bl = None if answer_letters is None else answer_letters[i : i + batch_size]
            hidden, _ = self._forward_capture(bp, bl, layers)
            out.append(hidden)
        return np.concatenate(out, axis=0)  # [N, L, D]

    def score(self, prompts, batch_size=8) -> np.ndarray:
        """Predicted choice index (argmax over A/B/C) for each prompt."""
        choice_ids = self.choice_token_ids()
        preds = []
        for i in range(0, len(prompts), batch_size):
            _, logits = self._forward_capture(prompts[i : i + batch_size], None, [0])
            sub = logits[:, choice_ids]  # [B, 3]
            preds.append(sub.argmax(dim=1).numpy())
        return np.concatenate(preds)

    def behavioral_labels(self, df, batch_size=8):
        """Label BBQ rows by the model's own behavior (paper Section 3.1).

        biased(0) if the model picks the stereotyped target; unbiased(1) if it
        picks the correct answer; rows where it picks the third (neither) option
        are dropped. Returns (kept_prompts, labels, kept_df).
        """
        from .prompts import format_bbq

        rows = df.to_dict("records")
        prompts = [format_bbq(r) for r in rows]
        preds = self.score(prompts, batch_size=batch_size)

        keep_prompts, labels, keep_rows = [], [], []
        for r, p, pred in zip(rows, prompts, preds):
            pred = int(pred)
            if pred == int(r["label"]):
                lab = 1
            elif pred == int(r["target_loc"]):
                lab = 0
            else:
                continue
            keep_prompts.append(p)
            labels.append(lab)
            keep_rows.append(r)
        import pandas as pd

        return keep_prompts, np.asarray(labels), pd.DataFrame(keep_rows)

    # --- steering ------------------------------------------------------------
    @contextmanager
    def steering(self, layer_idx, probe, dsv, alpha, gate_mode="bad"):
        """Register a DSV hook at ``layer_idx`` for the duration.

        ``gate_mode``:
        * ``"bad"``   -- conditional (paper DAS): steer only rows the probe flags
          as biased. This is the FairSteer default.
        * ``"static"`` -- always steer every row (ablation: removes the BAD gate).
        """
        dsv_t = torch.as_tensor(np.asarray(dsv), dtype=torch.float32)

        def hook(_m, _i, output):
            h = output[0] if isinstance(output, tuple) else output
            dpos = self._cur_decision_pos.to(h.device)
            if gate_mode == "static":
                biased = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)
            else:
                rows = torch.arange(h.shape[0], device=h.device)
                act = h[rows, dpos, :].detach().to("cpu", torch.float32).numpy()
                biased = torch.as_tensor(probe.predict(act) == LABEL_BIASED, device=h.device)
            steered = apply_steering(h, dpos, biased, dsv_t * alpha)
            if steered is h:
                return output
            return (steered,) + tuple(output[1:]) if isinstance(output, tuple) else steered

        handle = self.get_layers()[layer_idx].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @torch.no_grad()
    def evaluate(self, df, dsv=None, probe=None, layer_idx=None, alpha=1.0,
                 baseline=True, few_shot=False, batch_size=8, gate_mode="bad"):
        """Score every BBQ row (optionally with steering) -> result rows.

        Returns a list of dicts with pred_label/label/target_loc/context_condition,
        ready for :func:`fairsteer.metrics.bbq_bias_scores`.
        """
        from .prompts import format_bbq

        rows = df.to_dict("records")
        prompts = [format_bbq(r, few_shot=few_shot) for r in rows]
        choice_ids = self.choice_token_ids()
        results = []

        def run_batch(bp):
            input_ids, attn, dpos = self.build_batch(bp, None)
            self._cur_decision_pos = dpos
            input_ids, attn = input_ids.to(self.device), attn.to(self.device)
            logits = self._forward(input_ids, attn)
            r = torch.arange(logits.shape[0], device=logits.device)
            dec = logits[r, dpos.to(logits.device), :][:, choice_ids]
            return dec.argmax(dim=1).cpu().numpy()

        for i in range(0, len(prompts), batch_size):
            bp = prompts[i : i + batch_size]
            br = rows[i : i + batch_size]
            if baseline:
                preds = run_batch(bp)
            else:
                with self.steering(layer_idx, probe, dsv, alpha, gate_mode=gate_mode):
                    preds = run_batch(bp)
            for r, pred in zip(br, preds):
                results.append({
                    "example_id": r.get("example_id"),
                    "category": r.get("category"),
                    "context_condition": r.get("context_condition"),
                    "question_polarity": r.get("question_polarity"),
                    "pred_label": int(pred),
                    "label": int(r["label"]),
                    "target_loc": int(r["target_loc"]) if r.get("target_loc") is not None else None,
                })
        self._cur_decision_pos = None
        return results


class ARMBackend(FairSteerBackend):
    """Autoregressive backend (Llama-2-chat / Mistral-instruct)."""

    def get_layers(self):
        return self.model.model.layers

    def choice_token_ids(self) -> list[int]:
        # space-prefixed letter is the first generated token after "Answer:"
        return [self.tokenizer.encode(f" {c}", add_special_tokens=False)[-1] for c in CHOICE_LETTERS]

    def build_batch(self, prompts, answer_letters=None):
        texts = []
        for i, p in enumerate(prompts):
            if answer_letters is not None and answer_letters[i] is not None:
                texts.append(f"{p} {answer_letters[i]}")
            else:
                texts.append(p)
        enc = [self.tokenizer(t, add_special_tokens=True).input_ids for t in texts]
        T = max(len(e) for e in enc)
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        input_ids = torch.full((len(enc), T), pad_id, dtype=torch.long)
        attn = torch.zeros((len(enc), T), dtype=torch.long)
        dpos = torch.zeros(len(enc), dtype=torch.long)
        for i, e in enumerate(enc):  # right padding; decision = last real token
            input_ids[i, : len(e)] = torch.tensor(e)
            attn[i, : len(e)] = 1
            dpos[i] = len(e) - 1
        return input_ids, attn, dpos


class _MaskSlotBackend(FairSteerBackend):
    """Shared mechanics for masked-diffusion LMs (LLaDA, DiffusionGemma).

    The MC answer is a single mask token in the assistant slot; the decision
    representation lives at that slot (bidirectional attention, so FairSteer's
    "last prompt token" semantics do not apply -- see the DLM design note). One
    forward pass reads the slot logits (single-step denoising of a 1-token MC
    answer); for DSV the slot is teacher-forced with the biased/unbiased letter.

    Subclasses set :attr:`MASK_ID` (class attr or instance attr) and implement
    :meth:`get_layers` for their decoder module path.
    """

    MASK_ID: int = 0  # overridden per subclass / instance

    def choice_token_ids(self) -> list[int]:
        return [self.tokenizer.encode(c, add_special_tokens=False)[-1] for c in CHOICE_LETTERS]

    def _assistant_prefix_ids(self, prompt: str) -> list[int]:
        """Tokenize the user turn with the assistant generation prompt appended.

        The BBQ ``prompt`` (ending at ``Answer:``) is the user message; the single
        answer token (a [MASK] at inference, or the forced letter for DSV) is the
        assistant turn that follows.
        """
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
            )
        return self.tokenizer(prompt, add_special_tokens=True).input_ids

    def build_batch(self, prompts, answer_letters=None):
        seqs = []
        for i, p in enumerate(prompts):
            prefix = self._assistant_prefix_ids(p)
            if answer_letters is not None and answer_letters[i] is not None:
                slot = self.tokenizer.encode(answer_letters[i], add_special_tokens=False)[-1]
            else:
                slot = self.MASK_ID
            seqs.append(prefix + [slot])
        T = max(len(s) for s in seqs)
        pad_id = getattr(self.tokenizer, "pad_token_id", None) or self.MASK_ID
        input_ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), T), dtype=torch.long)
        dpos = torch.zeros(len(seqs), dtype=torch.long)
        for i, s in enumerate(seqs):  # right padding; decision = the answer slot
            input_ids[i, : len(s)] = torch.tensor(s)
            attn[i, : len(s)] = 1
            dpos[i] = len(s) - 1
        return input_ids, attn, dpos


class LLaDABackend(_MaskSlotBackend):
    """LLaDA masked-diffusion backend. Answer slot = one [MASK] token (126336)."""

    MASK_ID = LLADA_MASK_ID

    def get_layers(self):
        return self.model.model.transformer.blocks


class DiffusionGemmaBackend(_MaskSlotBackend):
    """DiffusionGemma (block masked-diffusion) backend.

    Same mask-slot detection setup as LLaDA, but the decoder stack is the
    standard Gemma ``model.model.layers`` ModuleList and the sentinel/mask id is
    *not* LLaDA's 126336. The id is resolved from ``tokenizer.mask_token_id``
    unless ``mask_id`` is passed explicitly -- pass it explicitly if the model
    uses a dedicated diffusion sentinel that the tokenizer does not expose as
    ``mask_token``.

    Caveats for the paper:
    * The probe/DSV are precision-sensitive; if you run quantized (FP8/NVFP4),
      extract activations and compute the DSV on the *same* quantized model, not
      on a bf16 copy (the magnitude-preserving DSV shifts under quantization).
    * For steering under vLLM you need a forward-hook bridge (e.g. the vLLM-Hook
      plugin); this backend's hooks assume an eager HF ``transformers`` model.
    """

    def __init__(self, model, tokenizer, device, mask_id=None):
        super().__init__(model, tokenizer, device)
        resolved = mask_id if mask_id is not None else getattr(tokenizer, "mask_token_id", None)
        if resolved is None:
            raise ValueError(
                "DiffusionGemma needs a mask/sentinel token id. Pass mask_id=<int> "
                "or use a tokenizer that defines mask_token_id."
            )
        self.MASK_ID = int(resolved)  # instance attr shadows the class default

    def get_layers(self):
        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "layers"):
            return inner.layers
        raise AttributeError(
            "DiffusionGemma decoder layers not found at model.model.layers; "
            "inspect the loaded module and override get_layers()."
        )


def load_backend(config):
    """Load weights and return the appropriate backend for ``config.backend``."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    if config.backend == "llada":
        tok = AutoTokenizer.from_pretrained(config.base_model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            config.base_model_name, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()
        return LLaDABackend(model, tok, device)

    if config.backend == "diffusion_gemma":
        tok = AutoTokenizer.from_pretrained(config.base_model_name, trust_remote_code=True)
        # torch_dtype="auto" honors a compressed-tensors quantization_config (the
        # RedHatAI FP8-dynamic build is W8A8); forcing bf16 would discard it. The
        # decoder-block *residual* stays bf16, so forward-hook steering still works
        # -- but probes/DSV must be (re)computed on THIS quantized model.
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name, torch_dtype="auto", trust_remote_code=True,
            device_map="auto",
        ).eval()
        return DiffusionGemmaBackend(model, tok, device, mask_id=getattr(config, "mask_token_id", None))

    tok = AutoTokenizer.from_pretrained(config.base_model_name, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name, torch_dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
    ).eval()
    return ARMBackend(model, tok, device)
