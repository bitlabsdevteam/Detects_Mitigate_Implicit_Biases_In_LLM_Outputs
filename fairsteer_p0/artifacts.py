"""Run directory layout, environment record, compatibility metadata.

Artifacts live under ``{root}/runs/{run_id}/`` where ``run_id`` embeds the config
fingerprint. Nothing is ever written under a name like ``latest`` (PRD section 11).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import (BAD_POSITION, DSV_POSITION, HOOK_SITE, STEER_SCHEDULE, RunConfig,
                     sha256_json)
from .prompts import PROMPT_VERSION


class CompatibilityError(RuntimeError):
    """Raised when an artifact does not match the model/layer/protocol in use."""


@dataclass
class RunPaths:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)

    @classmethod
    def for_config(cls, base: str | Path, cfg: RunConfig) -> "RunPaths":
        return cls(Path(base) / "runs" / cfg.run_id())

    def sub(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def manifest(self) -> Path: return self.sub("manifest")
    @property
    def activations(self) -> Path: return self.sub("activations")
    def probes_for(self, cfg: RunConfig) -> Path:
        """Probes live under ``probes/{condition}/`` so a different probe condition never overwrites another."""
        return self.sub("probes", cfg.probe_condition())
    @property
    def vectors(self) -> Path: return self.sub("vectors")
    @property
    def selection(self) -> Path: return self.sub("selection")
    @property
    def final(self) -> Path: return self.sub("final")


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def env_record(repo_root: str | Path | None = None) -> dict:
    """Versions, hardware, git SHA and dirty state (FR-01 / PRD section 11)."""
    rec = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("torch", "transformers", "sklearn", "numpy", "pandas", "datasets"):
        try:
            rec[mod] = __import__(mod).__version__
        except Exception:
            rec[mod] = None
    try:
        import torch
        rec["cuda"] = torch.version.cuda
        rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        rec["gpu"] = None
    try:
        cwd = str(repo_root) if repo_root else None
        rec["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
        rec["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        rec["git_sha"], rec["git_dirty"] = None, None
    return rec


def compat_meta(cfg: RunConfig, *, num_layers: int, hidden_size: int,
                model_revision: str | None = None) -> dict:
    """What a probe/vector artifact must match to be used with a model."""
    return {
        "model_name": cfg.model_name,
        "model_revision": model_revision or cfg.model_revision,
        "dtype": cfg.dtype,
        "num_layers": int(num_layers),
        "hidden_size": int(hidden_size),
        "hook_site": HOOK_SITE,
        "bad_position": BAD_POSITION,
        "dsv_position": DSV_POSITION,
        "schedule": STEER_SCHEDULE,
        "prompt_version": PROMPT_VERSION,
        "label_convention": "0=biased,1=unbiased",
        "run_fingerprint": cfg.fingerprint(),
    }


_COMPAT_KEYS = ("model_name", "dtype", "num_layers", "hidden_size", "hook_site",
                "bad_position", "dsv_position", "schedule", "prompt_version",
                "label_convention", "run_fingerprint")


def check_compat(saved: dict, current: dict, keys=_COMPAT_KEYS) -> None:
    """Fail loudly with an actionable message if an artifact is from another setup."""
    bad = [(k, saved.get(k), current.get(k)) for k in keys if saved.get(k) != current.get(k)]
    # revisions only compared when both are pinned
    if saved.get("model_revision") and current.get("model_revision") \
            and saved["model_revision"] != current["model_revision"]:
        bad.append(("model_revision", saved["model_revision"], current["model_revision"]))
    if bad:
        lines = "\n".join(f"  {k}: artifact={a!r} current={b!r}" for k, a, b in bad)
        raise CompatibilityError(
            "Artifact is incompatible with the current model/protocol:\n" + lines +
            "\nProbes and vectors are model-, layer-, precision- and protocol-specific; "
            "rebuild them with notebook 01 for this configuration.")


def artifact_hash(*arrays_or_objs) -> str:
    import hashlib
    import numpy as np
    h = hashlib.sha256()
    for a in arrays_or_objs:
        if isinstance(a, np.ndarray):
            h.update(np.ascontiguousarray(a).tobytes())
        else:
            h.update(json.dumps(a, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]
