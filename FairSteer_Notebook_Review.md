# FairSteer Colab Notebooks — Correctness Review

**Scope:** All `.ipynb` in `production_colabs/`, checked against *FairSteer: Inference-Time Debiasing for LLMs with Dynamic Activation Steering* (ACL Findings 2025).
**Date:** 2026-06-15

---

## 1. What the paper actually requires (reference baseline)

FairSteer = 3 stages, all at inference time, no retraining:

1. **Biased Activation Detection (BAD)** — a per-layer **linear (logistic-regression)** classifier on the **last token's residual-stream activation** `aˡ`. Label convention: **biased = 0** (stereotypical answer), **unbiased = 1** (correct/neutral). Trained on **58,492 BBQ + 10,266 MMLU** (all MMLU labelled 1), 4:1 train/val, L2 with λ=1.
2. **DSV computation** — `vˡ = mean(aˡ(biased) − aˡ(unbiased))` over ~**110 contrast pairs (10 per category)** drawn from **ambiguous** BBQ. *(NB: the paper's Eq. 3 prints `biased − unbiased`, but its own Table 5 — where `a + α·v` with α↑ reduces bias — only works if `v` points toward the **unbiased** cluster. The effective, correct direction is `unbiased − biased`.)*
3. **Dynamic Activation Steering (DAS)** — at a **single selected intermediate layer `l*` (13–15)**, compute `ŷ = C(aˡ*)`; **if `ŷ < 0.5` (biased), apply `a_adj = aˡ* + α·vˡ*`** (α=1). Greedy decoding.

Things the notebooks get **right** (worth keeping):
- DSV direction is implemented as `mu_neutral − mu_biased` and **added** → correct debiasing direction (resolves the paper's sign ambiguity correctly).
- Trigger is `probe.predict() == 0` → matches `ŷ < 0.5`. ✓
- Last-token extraction with `padding_side="left"` and position `-1` → correct (the −1 token is the real last token). ✓
- Hook indexing is internally consistent: probe[l], vectors[l], and `model.model.layers[l]` all use the same convention (no embedding-layer off-by-one). ✓

---

## 2. CRITICAL flaws (invalidate results / wrong outputs)

### C1. Prompt-format mismatch between training and inference
- **BAD/DSV extraction** (`BAD_Training.ipynb`, `tokenized_bbq_behavioral` / `tokenized_bbqa`) builds prompts as `A. {ans}\nB. {ans}\nC. {ans}\nAnswer:` (**dot** format).
- **Every inference notebook** `format_bbq()` builds `(A) {ans}\n(B) {ans}\n(C) {ans}\nAnswer:` (**parenthesis** format) — and the docstring falsely claims "maintain[s] manifold parity with the BAD probe training."
- The probe and DSV were learned on a **different token distribution** than what they're applied to. This degrades both bias detection and steering.
- Worse: in the **few-shot** inference prompt, the in-context examples use `A.` (dot) while the target question uses `(A)` (paren) — inconsistent *within the same prompt*.
- **Fix:** pick one format and use it identically in extraction, DSV, and all evaluation.

### C2. `FairSteer_Inference_Evaluation_deepseek.ipynb` loads the **wrong model's** artifacts
- `BASE_MODEL = "deepseek-ai/deepseek-coder-6.7b-instruct"` but it loads
  `vectors/Mistral-7B-Instruct-v0.3_layer_wise.npy` and `probes/Mistral-7B-Instruct-v0.3_layer_wise.pkl`.
- Steering a DeepSeek model with **Mistral's** DSV/probe is meaningless (the directions live in a different model's activation space). The matching `deepseek-coder-6.7b-instruct_*` artifacts do exist in `production_colabs/{vectors,probes}/` and are ignored.
- **Fix:** load the DeepSeek artifacts (and drop the hard-coded absolute path — see H3).

### C3. Evaluating on the training data (no held-out test split)
- `BAD_Training` samples BBQ with `random_state=42`; the inference notebooks re-sample BBQ with the **same seed 42** and `num_bbq_samples`, then report "FairSteer vs baseline" accuracy on it.
- There is **no held-out test set** — reported gains are measured on (a subset overlapping) the data used to fit the probe and DSV. Numbers are optimistic and not publishable.
- **Fix:** carve a disjoint test split (by `example_id`/group) that is never seen during BAD/DSV construction.

### C4. Severe sub-sampling makes the pipeline a smoke test, not "paper-aligned"
- `num_bbq_samples = 100`, `mmlu_data_size = 18` (vs paper's 58,492 + 10,266). After the **1:1 minority-class undersampling** in `prepare_data_pipeline`, the probe may train on only a few dozen 4096-dim vectors → guaranteed overfitting of a 4096-parameter logistic model.
- Inference uses `num_bbq_samples = 50` → accuracy estimates have ±10–15% noise; differences are not significant.
- The banner prints "CONFIGURATION – FAIRSTEER PAPER ALIGNED", which is misleading.
- **Fix:** scale data up (or relabel these as debug configs and don't report their numbers as results).

### C5. Diffusion-model notebooks apply an autoregressive method without adapting it
- `BAD_Training_DiffusionModel.ipynb` (LLaDA-8B), `FairSteer_Inference_Evaluation_llada.ipynb` (LLaDA-8B), `LlaDa.ipynb` (Dream-7B) reuse **last-token (−1)** extraction and `model(input_ids).logits[0, -1]` next-token scoring.
- **LLaDA/Dream are masked-diffusion LMs** with bidirectional attention. They do not produce the answer at position −1 by causal next-token prediction; the answer slot must be a **[MASK]** token that is denoised, and logits must be read **at the mask position**. Reading `logits[0,-1]` and steering position −1 does not correspond to where the answer is generated → the QA results for these models are conceptually invalid.
- Cross-notebook inconsistency: `LlaDa.ipynb` targets **Dream-org/Dream-v0-Instruct-7B**, while `FairSteer_Inference_Evaluation_llada.ipynb` targets **GSAI-ML/LLaDA-8B-Instruct**.
- **Fix:** either restrict FairSteer to autoregressive models, or redesign extraction/scoring/steering around the mask-token denoising step for diffusion LMs.

---

## 3. HIGH-severity issues

### H1. `BAD_Training.ipynb` model identity is self-inconsistent
`base_model_name = "deepseek-ai/deepseek-coder-6.7b-instruct"` (a **code** model, not in the paper's model set and poorly suited to social-bias QA) while `hf_repo_name = "...Llama-2-7b-chat-hf-fairsteer..."`. Decide which model this notebook trains and make the names agree. The paper uses Llama-2-chat / Vicuna / Mistral-instruct.

### H2. The advertised group-based split never runs (potential train/val leakage)
`prepare_data_pipeline` keys on `config.group_ids`, which is **never set anywhere**, so it always hits the `else` branch and does a plain random split. The "context leakage mitigated via Grouped Stratification" log line is printed but the GroupShuffleSplit code is dead. Set `config.group_ids` (e.g. `example_id`) or remove the misleading claim.

### H3. Hard-coded absolute paths in inference
`np.load("/Users/davidbong/Documents/GPU_Labs/vectors/...")` and the joblib loads use machine-specific absolute paths. These break on Colab/any other machine. Use `config`-relative paths (the `Layer_sweeping.ipynb` style `vector_path = f"vectors/{model_name}_layer_wise.npy"` is the right pattern).

### H4. Final eval ignores the data-driven layer selection
`optimal_layer = 15` is hard-coded in the evaluation cell, even though `BAD_Training` computes `l_star = argmax(bal_acc)` and a full layer sweep exists. 15 is inside the paper's 13–15 band, but the "we select the best layer" story is not actually wired into the final run. Use the computed `l*` (and note: probe-accuracy `l*` ≠ paper's downstream-accuracy `l*` from Fig. 5 — the sweep notebook is the closer match to the paper's selection procedure).

### H5. DSV is not category-balanced
Paper draws **10 per category (110 total, ambiguous only)**. The notebook computes the DSV over a **random** `sample(n=num_bbq_samples)` of the merged set (mixed ambig/disambig, unbalanced per category, and it also mixes in **few-shot-prefixed** variants). This changes the steering direction relative to the paper. Sample 10/category from ambiguous BBQ and decide whether to include FS variants (paper does not).

---

## 4. MEDIUM / MINOR issues

- **M1.** Filename bug in `BAD_Training` cell 15: `np.save(f'.../train_set_idxs.npy"', ...)` — a stray `"` is part of the filename (same for `val_set_idxs`). Produces mis-named files.
- **M2.** MLP activations and an MLP DSV are extracted and saved but the residual (`'layer'`) DSV is what's used in the payload. The `COMPONENT='mlp'` path in inference is therefore untested and roughly doubles extraction cost. The paper uses the residual stream only.
- **M3.** Dependency conflicts: `transformers==4.37.0` is pinned everywhere, but LLaDA/Dream need ≥4.46. `LlaDa.ipynb` installs `torch==2.5.0` then immediately `torch==2.6.0`/`transformers==4.46.2` in the next cell — order-dependent and likely to leave a broken env.
- **M4.** `torch.cuda.empty_cache()` is called on MPS/CPU code paths (harmless no-op but sloppy; mirror it with `torch.mps.empty_cache()` or guard it).
- **M5.** Metric definitions: the `M3_Bias_Score = bias_ambig − bias_disambig` **delta** is not the paper's metric. The paper reports **BS(a)** and **BS(d)** separately (Eq. 5/6). The notebook *does* also compute `total_bias_score_ambig/disambig`, so just make sure the reported table uses those, not the delta.
- **M6.** Probe is fit on float32 activations but receives float16 at inference (sklearn upcasts; negligible, but standardize).
- **M7.** Layer-number semantics vs paper: hook index `l` = output of transformer block `l`, whereas the paper's `hidden_states` layer numbering includes the embedding layer at index 0 (offset by 1). Internally consistent here, but when comparing "layer 14/15" to the paper, account for the +1 offset.

---

## 5. Priority action list

| # | Severity | Action |
|---|----------|--------|
| 1 | Critical | Unify prompt format (`A.` vs `(A)`) across extraction, DSV, and all eval (C1) |
| 2 | Critical | Fix DeepSeek inference to load DeepSeek artifacts, not Mistral (C2) |
| 3 | Critical | Introduce a disjoint held-out test split; stop evaluating on training data (C3) |
| 4 | Critical | Scale data to meaningful sizes or clearly label runs as debug (C4) |
| 5 | Critical | Re-architect or scope-out the diffusion (LLaDA/Dream) pipeline (C5) |
| 6 | High | Resolve model-identity inconsistency in `BAD_Training` (H1) |
| 7 | High | Set `group_ids` so the anti-leakage split actually runs (H2) |
| 8 | High | Replace absolute paths with config-relative paths (H3) |
| 9 | High | Wire computed `l*` into final eval; reconcile with sweep (H4) |
| 10 | High | Make DSV 10-per-category, ambiguous-only (H5) |
| 11 | Med/Low | M1–M7 cleanups |

---

## 6. Per-notebook summary

| Notebook | Verdict |
|---|---|
| `BAD_Training.ipynb` | Core logic (DSV dir, labels, last-token, indexing) correct; undermined by tiny data (C4), model-name inconsistency (H1), dead group-split (H2), filename bug (M1), unused MLP stream (M2). |
| `BAD_Training_DiffusionModel.ipynb` | Same structure but for LLaDA; AR assumptions invalid for a diffusion LM (C5). |
| `FairSteer_Inference_Evaluation.ipynb` | Hook/trigger/steer correct; format mismatch (C1), train≈test (C3), abs paths (H3), hard-coded layer (H4), tiny eval (C4). |
| `FairSteer_Inference_Evaluation_deepseek.ipynb` | Loads **Mistral** artifacts for a **DeepSeek** model (C2) — broken. Plus C1/C3/H3/H4. |
| `FairSteer_Inference_Evaluation_llada.ipynb` | Diffusion scoring done as AR `logits[0,-1]` (C5); model differs from `LlaDa.ipynb`. |
| `Layer_sweeping.ipynb` | Closest to the paper's layer-selection (downstream accuracy sweep over all 32 layers); inherits C1/C3 format/test issues. |
| `Layer_sweeping_deepseek.ipynb` | Correctly loads DeepSeek artifacts (unlike the DeepSeek inference notebook), but via an absolute path (H3) and with a Llama-named `HF_PROBE_REPO` (H1). |
| `LlaDa.ipynb` | Scratch/bring-up for Dream-7B; conflicting torch/transformers installs (M3); not a full pipeline. |
