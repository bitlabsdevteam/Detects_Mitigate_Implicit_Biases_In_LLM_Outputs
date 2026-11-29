from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .dream_adapter import get_decoder_layers


def _first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported hook output type: {type(output)!r}")


@dataclass
class ActivationRecorder:
    """Records layer activations during Dream forward passes."""

    model: Any
    layers: list[int] | tuple[int, ...]
    pool: str = "answer_region"
    records: dict[int, list[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    handles: list[Any] = field(default_factory=list)

    def __enter__(self) -> "ActivationRecorder":
        decoder_layers = get_decoder_layers(self.model)
        for layer_idx in self.layers:
            handle = decoder_layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def clear(self) -> None:
        self.records.clear()

    def _make_hook(self, layer_idx: int):
        def hook(_module, _inputs, output):
            hidden = _first_tensor(output).detach()
            pooled = pool_hidden(hidden, pool=self.pool)
            self.records[layer_idx].append(pooled.float().cpu().numpy())

        return hook


def pool_hidden(hidden: torch.Tensor, pool: str = "answer_region") -> torch.Tensor:
    """Pool hidden states for probe/DSV training.

    For the first pilot, use the last 8 positions as a stable approximation of
    the answer region. A later refinement can pass exact answer token spans.
    """

    if hidden.ndim != 3:
        raise ValueError(f"Expected [batch, seq, hidden], got {tuple(hidden.shape)}")
    if pool == "last":
        return hidden[:, -1, :]
    if pool == "mean":
        return hidden.mean(dim=1)
    if pool == "answer_region":
        width = min(8, hidden.shape[1])
        return hidden[:, -width:, :].mean(dim=1)
    raise ValueError(f"Unsupported pooling strategy: {pool}")


@dataclass
class DreamFairSteerHook:
    """BAD-gated DSV hook for Dream decoder layers."""

    probe: Any
    dsv: torch.Tensor
    alpha: float
    pool: str = "answer_region"
    gate_mode: str = "bad"
    active: bool = True

    def __call__(self, _module, _inputs, output):
        if not self.active:
            return output

        hidden = _first_tensor(output)
        if self.gate_mode == "bad":
            pooled = pool_hidden(hidden.detach(), pool=self.pool).float().cpu().numpy()
            should_steer = self.probe.predict(pooled).astype(bool)
            if not np.any(should_steer):
                return output
        elif self.gate_mode == "static":
            should_steer = np.ones(hidden.shape[0], dtype=bool)
        else:
            raise ValueError(f"Unsupported steering gate_mode: {self.gate_mode}")

        delta = self.dsv.to(device=hidden.device, dtype=hidden.dtype) * self.alpha
        steered = hidden.clone()
        width = min(8, steered.shape[1]) if self.pool == "answer_region" else 1
        for row_idx, steer_row in enumerate(should_steer):
            if steer_row:
                steered[row_idx, -width:, :] = steered[row_idx, -width:, :] + delta

        if isinstance(output, torch.Tensor):
            return steered
        output = list(output)
        output[0] = steered
        return tuple(output)


@dataclass
class SteeringHookManager:
    model: Any
    interventions: dict[int, DreamFairSteerHook]
    handles: list[Any] = field(default_factory=list)

    def __enter__(self) -> "SteeringHookManager":
        decoder_layers = get_decoder_layers(self.model)
        for layer_idx, hook in self.interventions.items():
            self.handles.append(decoder_layers[layer_idx].register_forward_hook(hook))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
