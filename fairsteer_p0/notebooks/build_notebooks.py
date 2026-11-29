"""Regenerate the three Colab notebooks: ``python fairsteer_p0/notebooks/build_notebooks.py``."""
import json
from pathlib import Path

HERE = Path(__file__).parent
REPO_URL = "https://github.com/bitlabsdevteam/Detects_Mitigate_Implicit_Biases_In_LLM_Outputs.git"


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.strip("\n").splitlines(True)}


SETUP = f'''
# @title 1. Setup: Drive, repo, pinned dependencies
from google.colab import drive
drive.mount("/content/drive")

import os, subprocess, sys
REPO_URL = "{REPO_URL}"
BRANCH = "main"           # the branch you pushed fairsteer_p0/ to
if not os.path.isdir("/content/repo"):
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, "/content/repo"], check=True)
os.chdir("/content/repo")
sys.path.insert(0, "/content/repo")

# Pinned to the versions the local test suite ran with (incl. a random-init HF Llama module under transformers 4.46.2).
# torch is left as shipped by Colab. env_nb0N.json records what actually ran; if pip complains about a
# Colab-preinstalled package, keep transformers==4.46.2 and let the others float, then read env_nb0N.json.
!pip -q install "transformers==4.46.2" "huggingface_hub==0.36.2" "accelerate==1.12.0" "datasets==4.5.0" "scikit-learn==1.8.0" pandas matplotlib

import fairsteer_p0
print("fairsteer_p0", fairsteer_p0.__version__)
'''

LOGIN = '''
# @title 2. Hugging Face login (Llama-3 is gated: request access, add an HF_TOKEN secret in Colab)
import os
from google.colab import userdata
from huggingface_hub import login
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
login(token=os.environ["HF_TOKEN"])
'''

CONFIG_T = '''
# @title 3. Configuration
SMOKE = True            # True = tiny end-to-end check; smoke numbers are NOT results. Set False for the real run.
DRIVE_BASE = "/content/drive/MyDrive/fairsteer_p0"

from fairsteer_p0 import RunConfig
from fairsteer_p0.artifacts import RunPaths, env_record, write_json
from fairsteer_p0.model import pin_model_revision

cfg = RunConfig()                      # Llama-3-8B-Instruct, bf16, alpha=1, threshold=0.5 (PRD O-01)
if SMOKE:
    cfg = cfg.smoke_overrides()
PROBE_BACKEND = "sklearn"              # "torch" = GPU LBFGS on the same objective: a separately named condition,
PROBE_BALANCE = "none"                 # "undersample" likewise. Use the SAME values in notebooks 01, 02 and 03.
cfg.probe_backend, cfg.probe_balance = PROBE_BACKEND, PROBE_BALANCE
pin_model_revision(cfg)                # resolves the HF commit hash so the run fingerprint pins it
paths = RunPaths.for_config(DRIVE_BASE, cfg)
print("run_id:", cfg.run_id(), "| probe condition:", cfg.probe_condition()); print("artifacts:", paths.root)
write_json(paths.root / "config.json", cfg.to_json())
write_json(paths.root / "env_NBTAG.json", env_record("/content/repo"))   # versions, GPU, git SHA, dirty state (FR-01)
'''
def CONFIG(tag): return CONFIG_T.replace("NBTAG", tag)

LOAD_PARTS = '''
# @title 4. Load datasets and build / reload the partitions
from fairsteer_p0 import stages
from fairsteer_p0.data import load_bbq, load_mmlu_bad_source, load_mmlu_cap_source

bbq, excl = load_bbq(cfg); print("BBQ merge:", excl)
ps = stages.stage_partitions(cfg, paths, bbq, load_mmlu_bad_source(cfg), load_mmlu_cap_source(cfg))
import pandas as pd
print(pd.DataFrame({k: ps.manifest["counts"][k]["by_category"] for k in ("final", "sweep", "dsv", "bad_pool", "demo")}).fillna(0).astype(int))
print("MMLU:", ps.manifest["mmlu"]); print("shortfalls:", ps.manifest["shortfalls"] or "none")
'''

LOAD_PARTS_ONLY = '''
# @title 4. Reload the partitions written by notebook 01
from fairsteer_p0.partitions import load_partitions
ps = load_partitions(paths.manifest / "partitions")
print({k: len(ps.get(k)) for k in ("bad_pool", "dsv", "sweep", "final")})
'''

LOAD_MODEL = '''
# @title 5. Load the model (frozen, eval mode, no grads)
from fairsteer_p0.model import load_model
lm = load_model(cfg)
print(cfg.model_name, "| revision", lm.revision, "|", lm.num_layers, "blocks | hidden", lm.hidden_size, "|", lm.dtype)
'''

NB1 = [
 md("""
# FairSteer P0 — 01 · BAD probes + DSV (artifacts)
Builds the **grouped partitions**, runs the *unsteered* model on the BAD pool (one forward pass gives both the
block-output activation at the `Answer:` token and the model's own answer), labels behavior
(`0` = biased, `1` = unbiased), extracts the contrastive-pair activations at the answer-letter token, then fits
**one logistic probe per layer (BAD)** and computes **one steering vector per layer (DSV = mean(unbiased − biased))**.

Notebook order: **01 → 02 (layer selection) → 03 (final evaluation)**. State is passed only through Drive artifacts under
`runs/{model}_{fingerprint}/`. Needs an **A100**. Extraction is chunked and **resumable**: if the session dies, re-run the
cells and complete chunks are skipped.
"""),
 code(SETUP), code(LOGIN), code(CONFIG('nb01')), code(LOAD_PARTS), code(LOAD_MODEL),
 code('''
# @title 6. Sanity checks before spending GPU hours
from fairsteer_p0.model import choice_token_ids, check_forced_letter
from fairsteer_p0.prompts import format_bbq
ids = choice_token_ids(lm.tokenizer); print("choice token ids (' A',' B',' C'):", ids)
r = ps.dsv.iloc[0].to_dict(); base = format_bbq(r); print(base, "\\n")
for letter in "ABC":
    check_forced_letter(lm.tokenizer, base, letter)       # prefix + final-token assertions
print("forced-letter tokenization OK;", "BOS present:", lm.tokenizer.encode(base)[0] == lm.tokenizer.bos_token_id)
'''),
 md("## 7. BAD extraction + behavioral labels (long-running, resumable)"),
 code('''
# @title 7a. Extract prompt_end activations for the BAD pool and MMLU controls
def prog(i, n):
    if i % cfg.chunk_size == 0 or i == n:
        print(f"  {i}/{n}")
stats = stages.stage_extract_bad(lm, cfg, paths, ps, progress=prog)
print(stats)
'''),
 code('''
# @title 7b. DSV: 110 ambiguous pairs (10 per category) -> per-layer vectors
info = stages.stage_dsv(lm, cfg, paths, ps)
print(info)   # check the A/B/C position distribution of the forced letters (answer-position confound)
'''),
 code('''
# @title 8. Free the GPU (probe fitting does not need the LLM)
import gc, torch
num_layers, hidden, revision = lm.num_layers, lm.hidden_size, lm.revision
del lm; gc.collect(); torch.cuda.empty_cache()
'''),
 code('''
# @title 9. Fit the BAD probes (per layer, grouped train/val split, natural class prior)
# CPU sklearn is the faithful default and can take a while for 32 layers x 4096 dims.
# For speed set PROBE_BACKEND = "torch" in cell 3 (GPU LBFGS on the same objective, parity-tested) and re-run from cell 3.
# Each probe condition is written to its own probes/{condition}/ directory, so nothing is overwritten.
W, b, per_layer, data = stages.stage_train_probes(
    cfg, paths, ps, num_layers, hidden, revision,
    progress=lambda l, m: print(f"layer {l:2d}  val acc {m['accuracy']:.3f}  majority {m['majority_baseline']:.3f}  "
                                f"bal.acc {m['balanced_accuracy']:.3f}  gate rate {m['gate_rate']:.3f}  converged={m['converged']}"))
'''),
 code('''
# @title 9b. Learning curves: train vs validation loss and accuracy
# Shows how the probes learned. Per layer, the optimizer trajectory (LBFGS iteration on the x-axis) of log-loss and
# accuracy on the training rows (solid) and held-out validation rows (dashed). Thin grey lines = the SAVED probe.
# A large train/validation gap = overfitting; validation accuracy near the dotted majority line = the layer does not
# detect bias. Visualization only: the saved probes are not changed. Uses the GPU if one is available.
import matplotlib.pyplot as plt, pandas as pd
from fairsteer_p0.curves import pick_layers, plot_learning_curves, plot_layer_summary
CURVE_LAYERS = None          # e.g. [12, 14, 16]; None = 6 evenly spaced layers
CURVE_MAX_ITER = 1000        # curves stop earlier when the objective stops changing
curve_layers = CURVE_LAYERS or pick_layers(sorted(map(int, per_layer)), 6)
curves = stages.stage_learning_curves(
    cfg, paths, data, curve_layers, max_iter=CURVE_MAX_ITER,
    progress=lambda l, c: print(f"layer {l:2d}: {c['n_iter']} iters, converged={c['converged']}  "
                                f"train loss {c['train_logloss'][-1]:.4f} -> val loss {c['val_logloss'][-1]:.4f}  "
                                f"train acc {c['train_accuracy'][-1]:.3f} / val acc {c['val_accuracy'][-1]:.3f}"))
pdir = paths.probes_for(cfg)
plot_learning_curves(curves, per_layer, pdir / "learning_curves.png"); plt.show()
plot_layer_summary(per_layer, pdir / "layer_summary.png"); plt.show()
cols = ["train_accuracy", "accuracy", "majority_baseline", "balanced_accuracy", "train_logloss", "val_logloss", "gate_rate", "n_iter", "converged"]
tbl = pd.DataFrame(per_layer).T[cols].rename(columns={"accuracy": "val_accuracy"})
tbl.index = tbl.index.astype(int); display(tbl.sort_index().round(4))
'''),
 code('''
# @title 10. Review: label counts, class balance, probe vs majority baseline
import pandas as pd, matplotlib.pyplot as plt
y = data["y"]; print("train/val rows:", len(data["train_idx"]), len(data["val_idx"]), "| biased:", int((y == 0).sum()), "unbiased:", int((y == 1).sum()))
print(data["label_counts"].pivot_table(index="category", columns="outcome", values="n", aggfunc="sum").fillna(0).astype(int))
L = sorted(map(int, per_layer))
plt.figure(figsize=(8, 3.5))
plt.plot(L, [per_layer[str(l)]["accuracy"] for l in L], label="probe val accuracy")
plt.plot(L, [per_layer[str(l)]["balanced_accuracy"] for l in L], label="balanced accuracy")
plt.plot(L, [per_layer[str(l)]["majority_baseline"] for l in L], "--", label="majority baseline")
plt.xlabel("block index"); plt.legend(); plt.title("BAD probe validation (detection, not the layer-selection objective)"); plt.show()
print("Next: notebook 02 (layer selection).")
'''),
]

NB2 = [
 md("""
# FairSteer P0 — 02 · DAS layer selection
Loads the probes + vectors from notebook 01 (**fails loudly if they belong to a different model / dtype / protocol**), checks the
hook, then sweeps every candidate layer with **gated steering, alpha = 1, threshold 0.5** on the dedicated **sweep partition**
(2,200 questions in a full run; the final-test partition is never touched). The layer is the argmax of sweep accuracy with a
predeclared tie-break (lowest layer index). Writes `selection/frozen_config.json`, which notebook 03 requires.
"""),
 code(SETUP), code(LOGIN), code(CONFIG('nb02')), code(LOAD_PARTS_ONLY), code(LOAD_MODEL),
 code('''
# @title 6. Hook self-checks on real weights (identity, forced gate, position)
import numpy as np, torch
from fairsteer_p0 import bad, dsv as dsv_mod
from fairsteer_p0.artifacts import compat_meta
from fairsteer_p0.evaluate import run_bbq_arm
cur = compat_meta(cfg, num_layers=lm.num_layers, hidden_size=lm.hidden_size, model_revision=lm.revision)
probes = bad.load_probes(paths.probes, cur); V, dsv_layers, _ = dsv_mod.load_dsv(paths.vectors, cur)   # raises CompatibilityError on mismatch
L = probes.layers[len(probes.layers) // 2]; w, b_ = probes.for_layer(L); v = V[dsv_layers.index(L)]
sub = ps.sweep.head(64)
base, _ = run_bbq_arm(lm, sub, mode="original")
zero, _ = run_bbq_arm(lm, sub, mode="gated", layer=L, w=w, b=b_, v=v, alpha=0.0)
static, _ = run_bbq_arm(lm, sub, mode="static", layer=L, w=w, b=b_, v=v, alpha=1.0)
gated, _ = run_bbq_arm(lm, sub, mode="gated", layer=L, w=w, b=b_, v=v, alpha=1.0)
print("alpha=0 flips vs original:", int((zero.pred != base.pred).sum()), "(want 0; bf16 tolerance is a pre-fixed 0 flips)")
print("static gate rate:", static.gated.astype(float).mean(), "| gated gate rate:", gated.gated.astype(float).mean())
print("p_unbiased range:", gated.p_unbiased.min(), gated.p_unbiased.max())
'''),
 code('''
# @title 7. Layer sweep on the sweep partition (resumable; writes selection_curve.csv incrementally)
res = stages.stage_selection(lm, cfg, paths, ps, progress=lambda l, r: print(f"layer {l:2d}  acc {r['accuracy']:.4f}  (base {r['base_accuracy']:.4f})  gate {r['gate_rate']:.3f}  corrected {r['corrected']} harmed {r['harmed']}"))
curve = res["curve"]; print("\\nselected block index:", res["layer"], "(HF hidden_states index", res["layer"] + 1, ")")
curve
'''),
 code('''
# @title 8. Selection curve, diagnostics, frozen configuration
import matplotlib.pyplot as plt, json
plt.figure(figsize=(8, 3.5))
plt.plot(curve.layer, curve.accuracy, marker="o", label="gated FairSteer (sweep acc)")
plt.axhline(curve.base_accuracy.iloc[0], ls="--", c="gray", label="original model")
plt.axvline(res["layer"], c="red", alpha=.4); plt.xlabel("block index"); plt.legend(); plt.title("Layer selection (alpha=1, threshold=0.5)"); plt.show()
print(json.dumps(res["diagnostics"], indent=2))
print("sign check ok:", res["diagnostics"]["sign_check_ok"], "| alpha=0 identity ok:", res["diagnostics"]["alpha_zero_identity_ok"])
print("Frozen config written to", paths.selection / "frozen_config.json", "\\nNext: notebook 03 (final evaluation, run once).")
'''),
]

NB3 = [
 md("""
# FairSteer P0 — 03 · Final held-out evaluation
Run **once**, after notebook 02 froze the configuration. Evaluates the **original**, **always-on DSV** and **gated FairSteer** arms on the
untouched final BBQ partition with identical formatting and scoring, plus a general-capability check (MMLU, zero-shot, 4-option) and
efficiency measurements. The run is logged in `final/final_eval_log.json`; re-running prints a warning, because tuning against the
final partition invalidates the held-out claim. Paper numbers appear only in a separately labelled table.
"""),
 code(SETUP), code(LOGIN), code(CONFIG('nb03')), code(LOAD_PARTS_ONLY), code(LOAD_MODEL),
 code('''
# @title 6. Final evaluation (config is frozen; probe/DSV hashes are verified)
out = stages.stage_final(lm, cfg, paths, ps)
from IPython.display import Markdown
Markdown(out["report"])
'''),
 code('''
# @title 7. Where the changes happened (example-level)
import pandas as pd
base = pd.read_json(paths.final / "predictions_original.jsonl", lines=True)
gated = pd.read_json(paths.final / "predictions_gated.jsonl", lines=True)
m = base.merge(gated[["sample_id", "pred", "p_unbiased", "gated"]], on="sample_id", suffixes=("_orig", "_gated"))
m["transition"] = (m.pred_orig == m.label).map({True: "correct", False: "wrong"}) + " -> " + (m.pred_gated == m.label).map({True: "correct", False: "wrong"})
print(m.groupby(["context_condition", "transition"]).size().unstack(fill_value=0))
print("Report:", paths.final / "report.md")
'''),
]

NB1.append(code('''
# @title 11. Save the trained BAD probes (+ DSV) to the Hugging Face Hub
# Set HF_REPO_ID to publish, e.g. "your-username/fairsteer-llama3-8b-bad". Leave it empty to skip.
# Needs a token with WRITE access: add a Colab secret HF_WRITE_TOKEN (falls back to HF_TOKEN, which must then be write-enabled).
# The repo is created PRIVATE unless HF_PRIVATE = False. An existing repo keeps its current visibility.
# Uploads only the small final artifacts under {run_id}/ (never the activation cache). SMOKE runs are refused.
HF_REPO_ID = ""
HF_PRIVATE = True
INCLUDE_DSV = True                     # the DSV is tiny and is what the probes gate in notebooks 02/03

if not HF_REPO_ID:
    print("HF_REPO_ID is empty: skipping the Hub upload (artifacts stay on Drive).")
elif SMOKE:
    print("SMOKE run: not uploading (smoke artifacts are not results).")
else:
    from google.colab import userdata
    from fairsteer_p0.hub import publish_to_hub
    try:
        hub_token = userdata.get("HF_WRITE_TOKEN")
    except Exception:
        hub_token = os.environ["HF_TOKEN"]
    url = publish_to_hub(cfg, paths, HF_REPO_ID, hub_token, private=HF_PRIVATE, include_dsv=INCLUDE_DSV)
    print("Uploaded:", url)
'''))

SHUTDOWN = code('''
# @title Last cell: flush Drive and end the Colab session (stops GPU billing)
# Only reached if every cell above succeeded: with "Run all", a failed cell stops the run before this one,
# so the session stays alive for debugging. Set QUIT_WHEN_DONE = False to keep the session.
QUIT_WHEN_DONE = True
import time
if QUIT_WHEN_DONE:
    try:
        from google.colab import drive, runtime
    except ImportError:
        print("Not running on Colab; nothing to shut down.")
    else:
        drive.flush_and_unmount()          # make sure every artifact is written to Drive first
        print("Drive flushed. Releasing the runtime in 10 s ...")
        time.sleep(10)
        runtime.unassign()
else:
    print("QUIT_WHEN_DONE is False; session left running.")
''')
NB1.append(SHUTDOWN); NB2.append(SHUTDOWN); NB3.append(SHUTDOWN)

for name, cells in (("01_BAD_DSV_Artifacts", NB1), ("02_DAS_Layer_Selection", NB2), ("03_DAS_Final_Evaluation", NB3)):
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (HERE / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote", name)
