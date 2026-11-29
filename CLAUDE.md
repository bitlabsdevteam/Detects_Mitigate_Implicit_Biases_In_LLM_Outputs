# CLAUDE.md — FairSteer reproduction (GPU_Labs)

Reproduction and evaluation of **FairSteer** (Li et al., Findings of ACL 2025): inference-time debiasing of a frozen LLM by detecting biased internal states with a linear probe and conditionally adding a steering vector. The local PDF is in the repo root; the authors' code is checked out at `FairSteer_official/` (commit `0545cdb`, read-only reference for the M0 audit).

## Source of truth: `PRD.md`

**`PRD.md` defines what to build.** Read the relevant section before starting any task, and do not re-derive its decisions here or in code comments. If code, a notebook, or this file disagrees with the PRD, the PRD wins. If the PRD is silent, wrong, or underspecified, say so and propose an edit to `PRD.md` instead of deciding silently.

| Need | PRD section |
|---|---|
| Scope, priorities (P0/P1/P2), non-goals | §4 |
| Paper-reported settings and results (not reproduced here) | §5 |
| Math: BAD / DSV / DAS, label orientation, gate, token and layer semantics | §6 |
| Pipeline and component responsibilities | §7 |
| Partitions, BAD labeling policy, MMLU prep, contrastive pairs, HF datasets and revisions | §8 |
| Known defects in existing notebooks and pipeline | §8.9 |
| Functional requirements FR-01…FR-11 with acceptance criteria | §9 |
| Evaluation arms, metrics, statistics, efficiency | §10 |
| Artifact and provenance requirements | §11 |
| Technical defaults and constraints | §12 |
| Verification checks and success criteria | §13–14 |
| Milestones M0–M6 | §15 |
| Open decisions O-01…O-12 | §16.1 |

Current focus is **P0 / milestones M0–M4**: one model, BBQ, three arms (original, always-on DSV, gated FairSteer), held-out evaluation. P1 and P2 work only starts when the user asks for it.

## The method in one paragraph

Keep weights frozen. **BAD**: per-layer logistic regression on the residual activation at the prompt-end token, labeled from the *unsteered* model's own behavior (`0` = biased, `1` = unbiased). **DSV**: mean of `h(unbiased answer) − h(stereotyped answer)` over 110 ambiguous BBQ pairs (10 per category, 11 categories). **DAS**: at one selected layer, if `p_unbiased < 0.5` (strict) add `alpha * DSV` (alpha = 1); otherwise identity. Details and the exact conventions are in PRD §6.

## Repository map

| Path | What it is |
|---|---|
| `fairsteer/` | Shared core package that all notebooks import (`config`, `prompts`, `data`, `probes`, `metrics`, `backends`, `pipeline`, `train`, `ablation`) |
| `fairsteer_p0/` | Self-contained P0 implementation of BAD, DSV and DAS (does not import `fairsteer/`) with 3 Colab notebooks and its own tests; see its README |
| `production_colabs/` | Thin notebooks (BAD training, layer sweep, inference evaluation) per model; `backup/` holds earlier versions |
| `tests/` | Unit tests for the core package |
| `dlm_fairsteer/` | **Deprecated** Dream pilot (structural labels, unit-normalized DSV, wrong bias-score denominator). Do not build on it or cite its results |
| `FairSteer_official/` | Authors' implementation, for audit only |
| `colab/`, `bias_bench/`, `templates/`, `generate_*.py`, `utils.py` | Upstream BBQ generation and scoring material |
| `FairSteer_Fixes.md`, `FairSteer_Notebook_Review.md`, `FairSteer_DLM_Feasibility.md` | Earlier review notes; PRD §8.9 is the current statement of known defects |
| `activations/ artifacts/ data/ results/ probes/ vectors/` | Generated or large; git-ignored |

Notebook-to-model mapping is PRD §8.8. **Model identity comes from the notebook's config, not its filename** (for example `FairSteer_Inference_Evaluation_llada.ipynb` currently runs DiffusionGemma).

## Commands

```bash
# Tests (no GPU needed; model-touching code is not covered)
.venv/bin/python -m unittest discover -s tests

# Train probes + DSVs, then sweep ablations (needs GPU, HF auth)
python -m fairsteer.train    --model <hf-id> --backend arm|llada|diffusion_gemma [--max-bbq N --max-mmlu N]
python -m fairsteer.ablation --model <hf-id> --backend arm|llada --alphas 0.5,1,1.5,2 --modes none,static,bad --out reports/x.md
```

Models of this size cannot run on the local Mac. Code that touches a model is validated on a GPU runtime (Colab/RunPod), so write it to be self-consistent and unit-test the pure logic (index math, DSV sign, gate, scoring) locally. Say plainly when something was not run on a real model.

## Conventions that must not drift

- **Labels**: `0` = biased, `1` = unbiased. Gate is `p_unbiased < 0.5`, strict. Log `p_biased = 1 - p_unbiased` explicitly.
- **DSV sign**: unbiased minus biased, magnitude preserved. Normalizing, or using a probe weight as the DSV, is a separate named condition.
- **One prompt format** everywhere (extraction, DSV, evaluation): `fairsteer/prompts.py` is the single source of truth (dot format `A. …\nAnswer:`). The earlier `(A)` vs `A.` mismatch was a real bug.
- **Unknown answer index is per-example**, never assumed to be `C`. Respect question polarity when deciding stereotype alignment.
- **Bias scores**: `s_AMB = (1 − acc_AMB) · s_raw(ambiguous)` and `s_DIS = s_raw(disambiguated)`; each uses its own subset's raw score.
- **Artifacts are model-, layer-, precision- and protocol-specific.** Never evaluate with probes/vectors from another checkpoint. Save compatibility metadata with each artifact, and do not overwrite under names like `latest`.
- **Diffusion models** (LLaDA, DiffusionGemma) use the single-mask-slot QA form only; open-ended generation needs its own protocol (PRD §4.3). Probes and DSVs must be built at the same precision used for inference.

## Experimental hygiene (the usual way this project goes wrong)

- Never use the final-test partition to pick a layer, alpha, threshold, sign, prompt, or parser. Selection data and final data are separate partitions (PRD §8.2, §8.7).
- Split by question/template family **before** any augmentation (few-shot variants, permutations).
- Recompute behavioral labels under each actual prompt condition; do not copy zero-shot labels to few-shot rows.
- Always report counts next to percentages, keep invalid and refusal outputs visible, and label paper-reported numbers separately from measured ones.
- A negative or mixed result is a valid outcome. Do not tune thresholds, tolerances, or parsers to make results look favorable.

## Known gaps against the PRD

These exist in the current code and notebooks (details in PRD §8.9); fix them rather than working around them:

1. `split_examples` is a 70/30 split grouped by `(example_id, category)`. Layer and alpha selection currently reuse the test split, and there is no template-family grouping or distinct sweep partition.
2. Few-shot BAD labels are copied from zero-shot behavior (`run_bad_training`).
3. Hook site, extraction token for DSV, and the prefill-vs-decode steering schedule are not yet audited against `FairSteer_official/` (open decisions O-02, O-06, O-07).
4. DeepSeek notebooks are legacy smoke tests (22-question sweep) and not reproduction evidence. Llama-2-7B-Chat was the earlier ARM standard, while the PRD proposes Llama-3-8B-Instruct; the starting checkpoint is still open (O-01), so confirm with the user before committing compute.

## Working rules

- Prefer editing `fairsteer/` and keeping notebooks thin; do not fork logic into notebooks.
- Add a unit test for any change to gating, index math, DSV arithmetic, partitioning, or scoring.
- Do not commit `.env`, tokens, or generated artifact directories. Check `git status` before any commit, and only commit or push when asked.
- When a task resolves an open decision (O-xx) or a PRD checklist item (§19), update `PRD.md` in the same change.
