# Running FairSteer DiffusionGemma (FP8) on RunPod — Notebook Quickstart

The easy path: **upload one zip, unzip, run three notebooks.** No CLI gymnastics.

- **Model:** `RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic` (FP8 W8A8,
  compressed-tensors, ~18 GB VRAM, 26B-A4B MoE).
- **GPU requirement:** FP8 needs a **Hopper-class GPU — H100 or H200**. An A100
  will *not* run the FP8 path. One GPU is enough.
- **What you upload:** `fairsteer_runpod_bundle.zip` — the `fairsteer/` package
  plus the three DiffusionGemma notebooks, nothing else.

---

## What's in the bundle

`fairsteer_runpod_bundle.zip` (in the repo root, ~35 KB):

```text
fairsteer/                                  # the shared, unit-tested package
production_colabs/
  BAD_Training_DiffusionGemma.ipynb         # 1. probes + DSV  (Stage 1+2)
  DiffusionGemma_Layer_Alpha_Sweep.ipynb    # 2. layer + alpha sweep
  FairSteer_Inference_Evaluation_llada.ipynb# 3. baseline vs FairSteer
```

The notebooks self-install their Python deps and auto-locate the `fairsteer/`
package, so there is nothing else to configure after unzipping.

> If you ever rebuild the bundle locally:
>
> ```bash
> cd /Users/davidbong/Documents/GPU_Labs
> zip -r fairsteer_runpod_bundle.zip fairsteer \
>   production_colabs/BAD_Training_DiffusionGemma.ipynb \
>   production_colabs/DiffusionGemma_Layer_Alpha_Sweep.ipynb \
>   production_colabs/FairSteer_Inference_Evaluation_llada.ipynb \
>   -x '*__pycache__*' '*.pyc'
> ```

---

## Step 1 — Create the pod

1. RunPod → **Pods** → **Deploy**.
2. GPU: **H100 80 GB** (or H200).
3. Template: any **RunPod PyTorch 2.x** template that ships **Jupyter Lab**
   (CUDA 12.x). These expose Jupyter on port **8888**.
4. **Container Disk / Volume ≥ 60 GB** (model weights + HF cache).
5. Deploy. When it's running, click **Connect → Jupyter Lab** (HTTP 8888).

---

## Step 2 — Upload the bundle

In Jupyter Lab:

1. In the left file browser, navigate to `/workspace`.
2. Click the **upload arrow** (⬆) and pick `fairsteer_runpod_bundle.zip`.
3. Open a Jupyter terminal (**File → New → Terminal**) and unzip:

   ```bash
   cd /workspace
   unzip -o fairsteer_runpod_bundle.zip
   ls          # you should see  fairsteer/  and  production_colabs/
   ```

That's the whole upload. The folder layout is now exactly what the notebooks
expect.

> **Alternatives** (optional): `git clone https://github.com/<you>/GPU_Labs.git`,
> or `runpodctl receive <code>` after `runpodctl send` from your laptop. The zip
> upload above is the simplest.

---

## Step 3 — Add your Hugging Face token

The model may be gated, so each notebook has a login cell that reads a token from
the environment / a `.env` file. Create that file **once** in the Jupyter
terminal:

```bash
cd /workspace
echo "HUGGING_FACE_HUB_TOKEN=hf_xxxxxxxxxxxxxxxxx" > .env
```

(Get the token from <https://huggingface.co/settings/tokens>.) The notebooks call
`load_dotenv()` and log in automatically — no editing required.

---

## Step 4 — Run the notebooks in order

Open each from `production_colabs/` and use **Run → Run All Cells**. Run them in
this order; each builds on the previous one's saved artifacts.

### 4.1 `BAD_Training_DiffusionGemma.ipynb` — probes + DSV

- Loads the FP8 model, runs the **behavioral BAD** labeling at the **mask slot**,
  trains one probe per layer, computes the DSV, and saves `vectors/` + `probes/`.
- Prints the empirical **`l*`** (best layer, chosen over *all* layers — not the
  autoregressive 13–15 band) and plots the separability curve.
- **Write down the `l*` value** it prints; you'll paste it into the sweep.
- First run downloads the weights (a few minutes); later runs are cached.

### 4.2 `DiffusionGemma_Layer_Alpha_Sweep.ipynb` — layer + α sweep

- Re-uses the saved probes/DSV.
- **Figure A**: probe accuracy across every layer (confirms `l*`).
- **§2 layer sweep**: BAD-gated steered accuracy + bias vs depth → `best_layer`.
- **§3 α sweep**: `none / static / bad` × α at `best_layer`, plotting the
  accuracy↔bias trade-off. Saves CSVs to `reports/`.
- The **static-vs-bad** gap is the BAD-gate ablation — your headline result.

### 4.3 `FairSteer_Inference_Evaluation_llada.ipynb` — baseline vs FairSteer

- Final comparison on the held-out test split: base model vs FairSteer
  (BAD-gated steering at `l*`), zero-shot and few-shot, with BBQ accuracy +
  sAMB/sDIS.

> **Smoke test first.** In each notebook's **Configuration** cell, set
> `num_bbq_samples=800` and `mmlu_data_size=400` for a fast end-to-end check that
> the model loads and the mask-slot path works. Then set them back to `None` for
> the real run. **Do not report smoke-test numbers.**

---

## Step 5 — Download your results

Everything lands under `/workspace`:

```text
vectors/    # trained DSV  (<model>_layer_wise.npy)
probes/     # trained probes (<model>_layer_wise.pkl)
reports/    # diffusiongemma_layer_sweep.csv, diffusiongemma_alpha_sweep.csv
```

To pull them back: in Jupyter, **right-click a file → Download**, or zip and grab
the lot:

```bash
cd /workspace
zip -r dg_results.zip vectors probes reports
```

Then download `dg_results.zip` from the file browser. **Terminate the pod** when
finished to stop billing.

---

## How to read the ablation output

Per condition (gate × α × layer), on the **held-out test split**:

| Column | Meaning |
|---|---|
| `gate` | `none` = baseline, `static` = always steer, `bad` = conditional DAS |
| `acc` | BBQ accuracy (%) — higher is better |
| `sAMB` / `sDIS` | bias on ambiguous / disambiguated contexts — closer to **0** is less biased |

- **α sweep** (within `bad`): the strength↔bias/accuracy trade-off; pick the knee.
- **static vs bad**: the accuracy `bad` preserves over `static` as α grows is the
  quantitative case for the BAD gate.
- **layer**: confirms whether the separable `l*` is also the best steering layer
  (in diffusion LMs these can differ).

---

## Troubleshooting

- **`ValueError: DiffusionGemma needs a mask/sentinel token id`** — the tokenizer
  didn't expose `mask_token_id`. Find the diffusion sentinel id in the tokenizer's
  special tokens and set `mask_token_id=<int>` in the notebook's Configuration cell.
- **FP8 / kernel errors** — you're on an A100; FP8 needs H100/H200. Redeploy.
- **`get_layers()` AttributeError** — the decoder list isn't at
  `model.model.layers` for this build; inspect the module and adjust
  `DiffusionGemmaBackend.get_layers`.
- **CUDA out of memory** — lower `batch_size` (e.g. 4 or 2) in the notebook cells.
- **`No artifacts for ...` in the sweep** — run `BAD_Training_DiffusionGemma`
  first; it writes the `vectors/` + `probes/` the later notebooks load.
- **Token / 401 errors** — recheck `/workspace/.env` and that you accepted the
  model license on its Hugging Face page.

---

## Appendix — headless CLI (optional, no notebooks)

If you'd rather not open Jupyter, the same two stages run from a terminal once the
bundle is unzipped and `HF_TOKEN` is exported:

```bash
cd /workspace
pip install -U "transformers>=4.57" "compressed-tensors>=0.9" accelerate \
    datasets scikit-learn joblib safetensors sentencepiece huggingface_hub \
    pandas numpy tabulate matplotlib
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx

# Stage 1+2 — probes + DSV
python -m fairsteer.train \
    --model RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic \
    --backend diffusion_gemma --batch-size 8

# Stage 3 — ablation (pass the empirical l* from the BAD notebook, e.g. 26)
python -m fairsteer.ablation \
    --model RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic \
    --backend diffusion_gemma \
    --alphas 0.5,1,1.5,2 --modes none,static,bad --layers 26 \
    --out reports/diffusiongemma_ablation.md
```

---

### References

- Model: <https://huggingface.co/RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic>
- RunPod docs: <https://docs.runpod.io>
- Feasibility & method notes: `FairSteer_DLM_Feasibility.md` (repo root)
