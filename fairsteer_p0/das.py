"""Dynamic Activation Steering: the inference-time controller (PRD 6.4, FR-07/FR-08).

    original : no hook; identical to the unsteered model
    static   : always add alpha * v at the decision position (always-on DSV arm)
    gated    : add alpha * v only for rows whose probe gives p_unbiased < threshold (strict)

The gate is per example in the batch, reads only the hooked activation (never a gold label),
and acts only at each row's decision position (``prompt_end``). One forward pass per prompt,
no decode steps, so the KV-cache is not involved in P0. The hook is removed on exit.
"""

from __future__ import annotations

import numpy as np
import torch

from .model import block_hidden, get_blocks, with_hidden

MODES = ("original", "static", "gated")


def apply_steering(hidden: torch.Tensor, dpos: torch.Tensor, mask: torch.Tensor,
                   delta: torch.Tensor) -> torch.Tensor:
    """Add ``delta`` to ``hidden[row, dpos[row]]`` for rows where ``mask`` is True.

    Pure tensor op. The addition is done in float32 and rounded once to ``hidden``'s dtype.
    Returns ``hidden`` itself (same object) when no row is selected.
    """
    if not bool(mask.any()):
        return hidden
    out = hidden.clone()
    rows = torch.nonzero(mask, as_tuple=False).flatten()
    pos = dpos.to(out.device)[rows]
    cur = out[rows, pos, :].float()
    out[rows, pos, :] = (cur + delta.to(out.device, torch.float32)).to(out.dtype)
    return out


def probe_p_unbiased(act: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(act.float() @ w + b)


class InterventionController:
    """Context manager that installs/removes the steering hook on one decoder block."""

    def __init__(self, model, layer: int, w: np.ndarray, b: float, v: np.ndarray,
                 alpha: float = 1.0, mode: str = "gated", threshold: float = 0.5, device=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.blocks = get_blocks(model)
        if not 0 <= layer < len(self.blocks):
            raise ValueError(f"layer {layer} out of range 0..{len(self.blocks) - 1}")
        w = np.asarray(w).reshape(-1); v = np.asarray(v).reshape(-1)
        if w.shape != v.shape:
            raise ValueError(f"probe dim {w.shape} != vector dim {v.shape}")
        device = device or next(model.parameters()).device
        self.layer, self.alpha, self.mode, self.threshold = layer, float(alpha), mode, float(threshold)
        self.w = torch.as_tensor(w, dtype=torch.float32, device=device)
        self.b = torch.as_tensor(float(b), dtype=torch.float32, device=device)
        self.delta = self.alpha * torch.as_tensor(v, dtype=torch.float32, device=device)
        self._handle = None
        self._dpos = None
        self.last_p_unbiased: torch.Tensor | None = None
        self.last_gate: torch.Tensor | None = None
        self.calls = 0

    # -- lifecycle ----------------------------------------------------------------
    def __enter__(self):
        if self.mode != "original" and self._handle is None:
            self._handle = self.blocks[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._dpos = None
        return False

    def set_decision_positions(self, dpos: torch.Tensor) -> None:
        self._dpos = dpos
        self.last_p_unbiased = self.last_gate = None

    # -- hook ------------------------------------------------------------------------
    def _hook(self, _module, _inputs, output):
        if self._dpos is None:
            raise RuntimeError("set_decision_positions() must be called before each forward")
        h = block_hidden(output)
        dpos = self._dpos.to(h.device)
        rows = torch.arange(h.shape[0], device=h.device)
        p = probe_p_unbiased(h[rows, dpos], self.w, self.b)
        mask = (p < self.threshold) if self.mode == "gated" else torch.ones_like(p, dtype=torch.bool)
        self.last_p_unbiased = p.detach().float().cpu()
        self.last_gate = mask.detach().cpu()
        self.calls += 1
        new_h = apply_steering(h, dpos, mask, self.delta)
        return output if new_h is h else with_hidden(output, new_h)
