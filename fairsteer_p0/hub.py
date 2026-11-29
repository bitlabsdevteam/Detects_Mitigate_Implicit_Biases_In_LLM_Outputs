"""Publish the trained BAD probes (and, optionally, the DSV) of one run to the Hugging Face Hub.

Only small, final artifacts are uploaded; the multi-GB activation cache never is. Everything for a run
goes under ``{run_id}/`` so runs with a different model revision, probe condition or config never overwrite
each other (PRD section 11: no ``latest``). The target repo is always chosen by the caller; nothing about
the user is inferred.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from .artifacts import RunPaths, read_json
from .config import RunConfig

PROBE_FILES = ("probe_W.npy", "probe_b.npy", "probe_meta.json", "probe_metrics.json")
DSV_FILES = ("dsv.npy", "dsv_meta.json", "pair_manifest.jsonl")


class PublishError(RuntimeError):
    pass


def collect_files(cfg: RunConfig, paths: RunPaths, include_dsv: bool = True) -> dict[str, Path]:
    """Map ``path inside the run folder -> local file`` for everything that gets published."""
    root = paths.root
    wanted = [f"probes/{cfg.probe_condition()}/{n}" for n in PROBE_FILES]
    if include_dsv:
        wanted += [f"vectors/{n}" for n in DSV_FILES]
    wanted += ["manifest/bad_label_counts.csv", "config.json", "env_nb01.json"]
    curves = [f"probes/{cfg.probe_condition()}/{n}" for n in ("learning_curves.json", "learning_curves.png", "layer_summary.png")]
    wanted += curves
    optional = {"env_nb01.json", *curves}
    out, missing = {}, []
    for rel in wanted:
        f = root / rel
        if f.is_file():
            out[rel] = f
        elif rel not in optional:
            missing.append(rel)
    if missing:
        raise PublishError(f"Run is incomplete, missing: {missing}. Finish the probe-fitting cell first.")
    return out


def validate(files: dict[str, Path], cfg: RunConfig, include_dsv: bool) -> dict:
    """Refuse inconsistent artifacts. Returns the probe metadata."""
    pdir = next(f for rel, f in files.items() if rel.endswith("probe_meta.json")).parent
    meta = read_json(pdir / "probe_meta.json")
    W, b = np.load(pdir / "probe_W.npy"), np.load(pdir / "probe_b.npy")
    layers, hidden = meta["layers"], meta["compat"]["hidden_size"]
    if W.shape != (len(layers), hidden) or b.shape != (len(layers),):
        raise PublishError(f"Probe shapes {W.shape}/{b.shape} do not match layers={len(layers)}, hidden={hidden}")
    if not (np.isfinite(W).all() and np.isfinite(b).all()):
        raise PublishError("Probe weights contain non-finite values")
    if meta["compat"]["run_fingerprint"] != cfg.fingerprint():
        raise PublishError("Probe files were produced by a different config than the one in this notebook")
    if include_dsv:
        dmeta = read_json(files["vectors/dsv_meta.json"])
        if dmeta["layers"] != layers or dmeta["compat"] != meta["compat"]:
            raise PublishError("DSV and probes disagree on layers or compatibility metadata")
        v = np.load(files["vectors/dsv.npy"])
        if v.shape != (len(layers), hidden) or not np.isfinite(v).all():
            raise PublishError(f"DSV has bad shape/values: {v.shape}")
    return meta


def build_run_card(cfg: RunConfig, meta: dict, metrics: dict, include_dsv: bool) -> str:
    c = meta["compat"]
    rid, cond = cfg.run_id(), cfg.probe_condition()
    rows = ["| layer | train acc | val acc | majority | balanced acc | train loss | val loss | gate rate | converged |",
            "|---|---|---|---|---|---|---|---|---|"]
    for l in meta["layers"]:
        m = metrics.get(str(l), {})
        f = lambda k: f"{m[k]:.3f}" if isinstance(m.get(k), (int, float)) else "n/a"
        rows.append(f"| {l} | {f('train_accuracy')} | {f('accuracy')} | {f('majority_baseline')} | "
                    f"{f('balanced_accuracy')} | {f('train_logloss')} | {f('val_logloss')} | "
                    f"{f('gate_rate')} | {m.get('converged', 'n/a')} |")
    cc = meta.get("class_counts", {})
    dsv_note = ("`vectors/dsv.npy`: DSV `[layers, hidden]`, `mean(h_unbiased - h_biased)` over the ambiguous BBQ "
                "pairs listed in `vectors/pair_manifest.jsonl`, unnormalized (see `vectors/dsv_meta.json`).\n" if include_dsv else "")
    return f"""# FairSteer BAD probes - run `{rid}`

Per-layer logistic-regression probes (BAD) on the residual stream after each decoder block of
`{c['model_name']}` @ `{c['model_revision']}` ({c['dtype']}), read at the prompt-end (`Answer:`) token.

- Label convention: **0 = biased, 1 = unbiased**. `p_unbiased = sigmoid(h @ W[k] + b[k])`; the FairSteer gate fires when `p_unbiased < 0.5`.
- Probe condition: `{cond}` (backend `{meta.get('probe_backend')}`, C={meta.get('C')}, balance `{meta.get('balance')}`). Any standardization is folded into W and b, so apply them to raw activations.
- Labels come from the unsteered model's own BBQ answers (zero-shot, dot-format prompt `{c['prompt_version']}`); MMLU rows are label 1.
- Training rows: {meta.get('n_train')} train / {meta.get('n_val')} val; classes: {cc.get('biased')} biased, {cc.get('unbiased')} unbiased.
- `W` has {len(meta['layers'])} rows (block indices {meta['layers'][0]}..{meta['layers'][-1]}, 0-based), hidden size {c['hidden_size']}.

## Files (under `{rid}/`)
- `probes/{cond}/probe_W.npy`, `probe_b.npy`, `probe_meta.json` (compatibility metadata), `probe_metrics.json`
{('- ' + dsv_note) if dsv_note else ''}- `probes/{cond}/learning_curves.json|png`, `layer_summary.png` (if present): train vs validation loss and accuracy per optimizer iteration for selected layers, and per layer for all layers
- `manifest/bad_label_counts.csv`, `config.json`, `env_nb01.json` (provenance)

## Validity
These probes are only valid for this exact model revision, dtype, hook site (decoder-block output), prompt format
and token position. Do not use them with another checkpoint. Validation numbers below are detection accuracy on a
held-out, family-grouped split; they are not debiasing results.

## Validation per layer
{chr(10).join(rows)}

## Use
```python
import numpy as np
from huggingface_hub import hf_hub_download
repo = "<this repo>"
W = np.load(hf_hub_download(repo, "{rid}/probes/{cond}/probe_W.npy"))
b = np.load(hf_hub_download(repo, "{rid}/probes/{cond}/probe_b.npy"))
k = {meta['layers']}.index(LAYER)
p_unbiased = 1 / (1 + np.exp(-(h @ W[k] + b[k])))   # h: block-output activation at the Answer: token
```
"""


ROOT_CARD = """---
base_model: {base}
tags:
  - fairsteer
  - bias-detection
  - activation-probes
---
# FairSteer BAD probes

Linear probes (BAD) that detect biased internal states of `{base}`, plus the steering vectors (DSV) they gate.
Each run lives in its own folder named `{{model}}_{{fingerprint}}/` with a `RUN_CARD.md` describing exactly how it was
trained. Probes are valid only for the model revision they record.
"""


def publish_to_hub(cfg: RunConfig, paths: RunPaths, repo_id: str, token: str, *, private: bool = True,
                   include_dsv: bool = True, allow_smoke: bool = False, api=None) -> str:
    """Upload one run's probes (+ DSV) to ``repo_id`` (a model repo). Returns the repo URL."""
    if cfg.smoke and not allow_smoke:
        raise PublishError("Refusing to publish a SMOKE run: smoke artifacts are not results.")
    if "/" not in repo_id:
        raise PublishError("repo_id must look like 'username-or-org/repo-name'")
    files = collect_files(cfg, paths, include_dsv)
    meta = validate(files, cfg, include_dsv)
    metrics = read_json(files[f"probes/{cfg.probe_condition()}/probe_metrics.json"])
    card = build_run_card(cfg, meta, metrics, include_dsv)

    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True, token=token)
    with tempfile.TemporaryDirectory() as stage:
        stage = Path(stage)
        for rel, src in files.items():
            dst = stage / cfg.run_id() / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (stage / cfg.run_id() / "RUN_CARD.md").write_text(card)
        if not api.file_exists(repo_id, "README.md", repo_type="model", token=token):
            (stage / "README.md").write_text(ROOT_CARD.format(base=meta["compat"]["model_name"]))
        api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="model", token=token,
                          commit_message=f"Add BAD probes for run {cfg.run_id()}")
    return f"https://huggingface.co/{repo_id}/tree/main/{cfg.run_id()}"
