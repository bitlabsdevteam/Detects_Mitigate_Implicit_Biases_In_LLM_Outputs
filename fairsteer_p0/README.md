# fairsteer_p0: BAD, DSV and DAS (FairSteer P0, PRD milestones M1-M4)

Self-contained package (it does not import the older `fairsteer/`). One frozen model, BBQ, three arms
(original / always-on DSV / gated FairSteer), strict held-out evaluation. `PRD.md` is the source of truth;
section 8.10 records the audit findings and the deliberate variations from the authors' code.

## Run order (Google Colab, A100)

| # | Notebook | What it does | Re-runnable? |
|---|---|---|---|
| 01 | `notebooks/01_BAD_DSV_Artifacts.ipynb` | Grouped partitions -> unsteered pass over the BAD pool (activation at `Answer:` + the model's own answer) -> behavioral labels -> **BAD probes** (one per layer) and **DSV** (110 ambiguous pairs) | Yes; extraction is chunked and resumes |
| 02 | `notebooks/02_DAS_Layer_Selection.ipynb` | Hook self-checks, **layer sweep** with gated steering on the sweep partition, diagnostics (always-on, sign-reversed, alpha=0), writes `frozen_config.json` | Yes; sweep resumes |
| 03 | `notebooks/03_DAS_Final_Evaluation.ipynb` | Three arms on the untouched final partition, MMLU capability check, efficiency, `report.md` | Run **once**; reruns are logged and warned |

BAD and DSV share one notebook (same model load and extraction code; DSV is 220 forward passes). DAS is split into selection
and final evaluation so that "final test untouched until the configuration is frozen" is structural.

Each notebook starts with `SMOKE = True` (tiny end-to-end check, separate run id; smoke numbers are not results). Set it to
`False` for the real run. Needs: a Hugging Face token with Llama-3 access in Colab Secrets as `HF_TOKEN`, and the repo
pushed to GitHub (`git clone` in cell 1; `BRANCH` in that cell must match).

State lives on Drive under `MyDrive/fairsteer_p0/runs/{model}_{fingerprint}/`:
`manifest/` (partitions, label counts) · `activations/` (fp16 chunks) · `probes/{condition}/` (one directory per probe condition, e.g. `sklearn_natural_C1_raw`) · `vectors/` · `selection/` · `final/` · `config.json`, `env_nb0N.json`.
Nothing is written under a name like `latest`. Probes and vectors carry compatibility metadata
(model, revision, dtype, layer count, hook site, positions, prompt version) and loading them with a different setup raises `CompatibilityError`.

## Partition guarantees (checked on the real data)

Each of final / sweep / DSV draws from at least 6 / 5 / 5 distinct template families per category (`question_index`), spread evenly
across them (max family share about 0.14-0.38 on the real data), so layer selection, the DSV and the family-level bootstrap never rest on 1-2
templates. Families of the official few-shot demonstrations are held out of every partition. Full-run sizes on the pinned revisions:
final 4,791, sweep 2,200, DSV 110, BAD pool 11,140 BBQ rows (+4,000 MMLU controls); small categories keep fewer BAD rows
(Sexual_orientation 224, Disability_status 392).

## Conventions

- Label `0` = biased, `1` = unbiased. Gate: `p_unbiased < 0.5` (strict). `p_biased = 1 - p_unbiased`.
- DSV = `mean(h_unbiased - h_biased)`, magnitude preserved. DAS adds `alpha * v` (alpha = 1) at the `prompt_end` token of gated rows.
- Hook site: output of decoder block `i` (`model.model.layers[i]`, = HF `hidden_states[i+1]`, pre final norm). Layer indices are 0-based block indices.
- BAD/steering position: last real token of `...Answer:`. DSV position: the appended answer letter token.
- Scoring: logit argmax over ` A`/` B`/` C`; one forward pass, no decode steps (matches the authors' evaluation).
- Final-test data is never used to choose a layer, alpha, threshold, sign, prompt or parser.

## Module map

`config` (RunConfig, fingerprint) · `prompts` · `data` (merge, unknown index, MMLU filters) · `partitions` (family-grouped, manifest, leakage assert) ·
`labels` (behavioral policy) · `scoring` (s_AMB/s_DIS, grouped bootstrap) · `model` (loading, padding-aware batch, hook shim) ·
`extract` (chunked cache) · `bad` (probes) · `dsv` · `das` (controller) · `evaluate` · `selection` · `report` · `artifacts` · `stages` (what the notebooks call).

## Tests (no GPU)

```bash
.venv/bin/python -m unittest discover -s fairsteer_p0/tests -t .
```

Includes a random-init tiny `LlamaForCausalLM` (real HF decoder layers, sdpa attention, right padding) so hook/version mismatches show up locally. Covers partitions, labels, scoring, probes, DSV arithmetic/sign, the controller (identity, per-row gate, strict threshold, position,
hook lifecycle, tuple/tensor outputs), chunked extraction and resume, compatibility rejection, and an end-to-end run on a tiny fake
model. **Llama-3 weights have not been loaded locally**; real-model behavior is first exercised by the Colab smoke run. The real Llama-3 *tokenizer* was checked on the real data (single-token ` A/B/C`, forced-letter prefix check on all 220 DSV inputs, prompts end at `:`).
Regenerate the notebooks with `python fairsteer_p0/notebooks/build_notebooks.py`.
