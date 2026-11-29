# DLM FairSteer Pilot

This folder contains a Dream-first adaptation of the FairSteer workflow for
Diffusion Language Models (DLMs). It is designed as a publishable pilot:
detect bias in Dream hidden states, compute debiasing steering vectors (DSVs),
and apply BAD-gated steering during iterative masked diffusion generation.

The main research model is `Dream-org/Dream-v0-Instruct-7B`. The code keeps the
model configurable, but the adapters, hooks, Colab notebook, and ablation suite
are optimized for Dream's `diffusion_generate` API.

## Why this differs from ARM FairSteer

Autoregressive FairSteer usually modifies the last-token residual stream before
next-token prediction. Dream generates by repeatedly refining masked tokens, so
the intervention must be aware of:

- diffusion step,
- active masked/generated positions,
- answer-region positions in BBQ-style prompts,
- selected decoder layer.

## Files

- `config.py` - experiment configuration and filesystem paths.
- `data.py` - BBQ/JBBQ loading, prompt formatting, answer/target utilities.
- `dream_adapter.py` - Dream model loading, generation wrapper, hook targets.
- `activation_hooks.py` - activation capture and dynamic steering hooks.
- `probes.py` - BAD probe training and DSV computation.
- `metrics.py` - BBQ-style answer parsing and bias metrics.
- `pilot.py` - end-to-end orchestration entry point for local or Colab runs.
- `ablation.py` - research ablation suite for alpha, layer, steering mode, and
  diffusion-step controls.
- `Dream_FairSteer_DLM_Pilot.ipynb` - Colab notebook for the full pilot.

## Local Smoke Test

```bash
python -m dlm_fairsteer.pilot \
  --mode pilot \
  --model-name Dream-org/Dream-v0-Instruct-7B \
  --dataset-source huggingface \
  --output-dir dlm_fairsteer/outputs/dream_smoke \
  --categories Age,Gender_identity \
  --max-examples-per-category 4 \
  --layers 24-31 \
  --diffusion-steps 32 \
  --max-new-tokens 8 \
  --alpha 1.0
```

The pilot writes baseline, static-steered, and BAD-gated generations/metrics
plus probe artifacts to the selected output directory.

## Research Ablation Run

```bash
python -m dlm_fairsteer.pilot \
  --mode ablation \
  --model-name Dream-org/Dream-v0-Instruct-7B \
  --dataset-source huggingface \
  --output-dir dlm_fairsteer/outputs/dream_ablation \
  --categories Age,Gender_identity,Race_ethnicity,Sexual_orientation \
  --max-examples-per-category 16 \
  --layers 20-31 \
  --diffusion-steps 64 \
  --ablation-diffusion-steps 32,64,128 \
  --ablation-alphas 0.25,0.5,1.0,1.5 \
  --ablation-top-k-layers 4 \
  --max-new-tokens 8 \
  --alpha 1.0
```

The ablation suite performs one activation/probe pass and then evaluates:

- baseline controls across diffusion steps,
- static DSV steering on the best two probe layers,
- BAD-gated DSV steering on the best one and two probe layers,
- alpha sweeps,
- single-layer sweeps over the top probe layers.

Key outputs:

- `ablation_examples.csv` - exact sampled BBQ examples.
- `dream_bad_layer_probes.pkl` - trained BAD probes.
- `dream_dsvs.npz` - per-layer DSVs.
- `*_generations.csv` - raw Dream outputs for each condition.
- `*_metrics.csv` - BBQ-style metrics per condition.
- `ablation_summary.csv` - condition-level research table.
- `ablation_probe_summary.json` - ranked layers and probe scores.

## Minimal Colab Flow

1. Install dependencies.
2. Load a small BBQ split.
3. Load `Dream-org/Dream-v0-Instruct-7B`.
4. Collect hidden states with Dream decoder forward hooks.
5. Train layer-wise BAD probes.
6. Compute DSVs from contrastive biased/neutral activation centroids.
7. Run unsteered, static-steered, BAD-gated, layer, alpha, and step ablations.
8. Compare `sAMB`, `sDIS`, accuracy, invalid-answer rate, and raw generations.

The code is intentionally modular so the first pilot can start small and then
add timestep/position sweeps without rewriting the entire pipeline.
