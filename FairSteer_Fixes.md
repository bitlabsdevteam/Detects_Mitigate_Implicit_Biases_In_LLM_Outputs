# FairSteer — Fixes Applied

Companion to `FairSteer_Notebook_Review.md` (the original flaw list). The flawed,
1600-line notebooks were replaced by a paper-faithful shared package
(`fairsteer/`) plus thin notebooks. Logic is unit-tested (30 tests, all green:
`python -m unittest discover -s tests`).

## Architecture

```
fairsteer/                      # shared, tested core (imported by every notebook)
  config.py     FairSteerConfig (backend="arm"|"llada"), label consts, repo-relative paths
  prompts.py    single dot-format source of truth + few-shot block
  data.py       BBQ+target merge, MMLU filter, DSV contrast-pair builder
  probes.py     compute_dsv (unbiased-biased), group-aware split, per-layer probes
  metrics.py    sAMB/sDIS (Parrish Eq 5/6), context-aware Unknown option
  backends.py   ARMBackend (last-token) + LLaDABackend (mask-slot) + steering
  pipeline.py   run_bad_training / run_layer_sweep / run_evaluation + held-out split
tests/          test_fairsteer_core.py, test_fairsteer_backends.py
production_colabs/
  BAD_Training.ipynb                       (Llama-2-7b-chat, ARM)
  Layer_sweeping.ipynb                     (Llama-2-7b-chat, ARM)
  FairSteer_Inference_Evaluation.ipynb     (Llama-2-7b-chat, ARM)
  BAD_Training_DiffusionModel.ipynb        (LLaDA-8B, diffusion)
  FairSteer_Inference_Evaluation_llada.ipynb (LLaDA-8B, diffusion)
```

## Flaw → fix

| Original flaw | Fix |
|---|---|
| **C1** prompt format `(A)` at inference vs `A.` at training | one `format_bbq` (dot format) used by every stage; unit-tested |
| **C2** DeepSeek inference loaded Mistral artifacts | DeepSeek dropped per your instruction; artifacts are derived from `config.model_id`, never cross-loaded |
| **C3** evaluation ran on training data | `pipeline.split_examples` holds out a group-disjoint test set; BAD/DSV fit on train, all metrics on test |
| **C4** tiny subsample mislabeled "paper aligned" | `num_bbq_samples`/`mmlu_data_size` default to **None = full data**; smoke sizes are opt-in and documented |
| **C5** diffusion used AR last-token logic | `LLaDABackend`: `[MASK]` (id 126336) answer slot, hooks `transformer.blocks`, detect/steer at the **mask position**; scoring reads logits at the mask. See `BAD_Training_DiffusionModel.ipynb` markdown |
| **H1** model-name inconsistency / code model | standardized on `meta-llama/Llama-2-7b-chat-hf`; model id flows from one config field |
| **H2** dead group-split (`group_ids` never set) | `group_aware_split` always groups by `example_id`; disjointness unit-tested |
| **H3** hard-coded absolute paths | all paths repo-relative via `FairSteerConfig` |
| **H4** hard-coded `optimal_layer=15` | `select_layer` picks the intermediate-band balanced-accuracy peak; `Layer_sweeping` confirms on held-out data |
| **H5** DSV not category-balanced / mixed FS | `build_dsv_dataset`: ambiguous-only, 10/category, ZS contrast pairs |
| **M1** filename bug `train_set_idxs.npy"` | gone (artifact I/O centralized in `probes.save_artifacts`) |
| **M2** unused MLP stream | removed; residual stream only (paper) |
| **M3** transformers pin / conflicting installs | `requirements.txt` → `transformers==4.46.2` (LLaDA-compatible); notebooks install one consistent stack |
| **M5** bias metric drift | `bbq_bias_scores` reports sAMB and sDIS separately per the paper |
| BBQ "C is always Unknown" assumption | `metrics._unknown_index` derives Unknown per context (ambig=label, disambig=leftover), honors explicit `unknown_loc` |

## How FairSteer maps onto a diffusion LM (the new part)

FairSteer assumes an autoregressive decision in the **last prompt token**. LLaDA
is a masked-diffusion LM with bidirectional attention, so:

* The answer is a single **`[MASK]` token (id 126336)** in the assistant slot;
  `model(x).logits[0, mask_pos]` over {A,B,C} is the prediction (one denoising step).
* BAD probe, bias detection, and steering all act at the **mask-slot position**
  (`model.model.transformer.blocks[l]`), the diffusion analog of the AR last token.
* DSV contrast pairs fill that same slot with the biased vs unbiased letter and
  take `mean(unbiased) − mean(biased)` — same index as the mask, so probe and DSV
  are better aligned than in the AR case.

Because the backend hides this, the LLaDA notebooks are identical to the ARM ones
except `backend="llada"`.

## Not done (out of scope / needs your call)

* `FairSteer_Inference_Evaluation_deepseek.ipynb`, `Layer_sweeping_deepseek.ipynb`,
  `LlaDa.ipynb` (Dream scratch) — left untouched ("no DeepSeek for now"). Recommend
  deleting or porting to the package later.
* Open-ended generation (CEB) for diffusion would require steering every masked
  position across the denoising loop — noted as future work.
* The model-touching code (`backends.py`, `pipeline.py`) is unit-tested at the
  mechanics level with a fake model but must be run end-to-end on your A100 with
  real weights/datasets; I could not execute 8B models here.
