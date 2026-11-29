# Can FairSteer Actually Apply to Diffusion Language Models?

**Deep-research feasibility memo — 2026-06-18**

Question: FairSteer (ACL Findings 2025) is built for *autoregressive* (AR) LLMs.
Does its three-stage recipe — Biased Activation Detection (BAD) → Debiasing
Steering Vector (DSV) → Dynamic Activation Steering (DAS) — actually transfer to
a masked **Diffusion Language Model** (DLM: LLaDA, Dream, DiffusionGemma)?

## TL;DR verdict

**Partially yes — and only the single-mask multiple-choice (QA) form transfers
cleanly. The open-ended generation form does not transfer as-is.** The core
premise (bias is a low-dimensional, linearly steerable direction) survives in
DLMs, but three FairSteer assumptions are AR-specific and must be *re-validated
empirically, not assumed*:

1. **"Bias is most separable in intermediate layers 13–15."** AR-specific. In
   DLMs, bidirectional attention pushes interpretable/semantic content toward
   the *final* layers; intermediate layers do heavy "mixing." Your probe may
   peak at a different (likely later) depth — **redo the layer sweep, do not
   hard-code 13–15.**
2. **"Steer once at one layer l\*, and it propagates."** AR-specific. In an AR
   model a single intervention propagates causally to every later token. A DLM
   generates over *many* denoising steps; one forward pass = one step. Single-
   layer/single-shot steering only cleanly covers a **one-token** answer. Multi-
   token answers need steering at **every denoising step** (what the existing
   DLM-steering literature does).
3. **"The last prompt token's activation encodes the decision *before*
   generation"** (this is what makes the BAD gate a pre-emptive trigger).
   AR-specific. In a DLM the answer "crystallizes" only in late layers / later
   denoising steps via confidence-based remasking, so the gate's reliability at
   step 0 is an open empirical question.

For **BBQ-style detection** (one `[MASK]` slot, answer read in one forward pass)
none of these break the method — that is exactly the `fairsteer/` mask-slot
backend design, and it is the defensible, publishable core. For reproducing
FairSteer's CrowS/CEB open-ended results, you would be re-deriving the existing
masked-diffusion steering paper and should cite, not reinvent, it.

---

## Stage-by-stage transfer analysis

### Stage 1 — BAD (linear probe on activations)

| Assumption | AR | DLM reality | Transfers? |
|---|---|---|---|
| Bias is linearly separable in activation space | ✓ | ✓ — DLMs admit "low-dimensional, controllable activation subspaces" (PCA shows biased/benign separation in LLaDA-8B) | **Yes** |
| Peak separability at intermediate layers (13–15) | ✓ | ✗ — semantic content concentrates in *final* layers (~25+); intermediate layers do uninterpretable bidirectional mixing | **No — re-sweep** |
| Probe on the **last prompt token** | ✓ | n/a — must use the **mask-slot** position (bidirectional, no "last-token" decision) | **Adapt** |

> **Critical subtlety that rescues the premise:** the "intermediate layers are
> uninterpretable" result comes from **LogitLens**, which measures alignment with
> the *output/unembedding basis* (can you read the final token here?). A trained
> **linear probe** can find a separating direction in *any* basis, even where
> LogitLens reads nothing. The DLM-steering paper confirms **mid-layers are the
> *most steerable*** even though LogitLens can't decode them. So:
> probe-separability for bias likely *does* survive at mid-layers — but you must
> demonstrate it (probe accuracy curve), because it is no longer guaranteed by
> FairSteer's AR evidence (Figure 2).

**Behavioral labeling still works:** run the DLM on the MC item, read the answer
distribution at the mask slot, label biased=0 if it picks the stereotype,
unbiased=1 if neutral — identical to AR. (This is what `fairsteer/`'s
`behavioral_labels` does and what the deprecated `dlm_fairsteer/` got wrong by
using a *structural* `ambig+neg` proxy instead.)

### Stage 2 — DSV (difference-of-means over contrast pairs)

| Assumption | DLM reality | Transfers? |
|---|---|---|
| DSV = mean(unbiased) − mean(biased) over teacher-forced contrast pairs | ✓ — the DLM-steering paper computes exactly this (difference-in-means over contrastive prompts, single unmasked forward pass) | **Yes** |
| Magnitude is meaningful ("average distance between subspaces"), keep it | ⚠ — the DLM literature **normalizes** to unit length and tunes a separate gain. The residual stream is *rewritten across denoising steps*, so a single fixed magnitude is on weaker footing | **Yes, but treat magnitude/α as a tuned hyperparameter, not α=1** |

This is the **strongest-transferring stage**. The existing DLM-steering work is
direct empirical proof that a difference-in-means direction extracted from
contrastive prompts in a single forward pass changes DLM behavior.

### Stage 3 — DAS (conditional, single-layer, one-shot)

This is the **weakest-transferring stage** and where you must diverge from the
literal paper:

- **Single-layer vs all/mid-layers:** the DLM-steering paper finds "applying
  steering uniformly across layers yields the strongest effect" and localizes
  leverage to **mid-to-late transformer layers + early denoising steps**.
  FairSteer's single-l\* intervention is weaker in a DLM; expect to steer a
  *band* of layers.
- **One forward pass vs every denoising step:** for an open-ended answer you
  must re-apply the steer at **every reverse-diffusion step**. For a 1-token MC
  answer (single mask, ~1 step) the one-shot form is fine — this is the regime
  where FairSteer transfers without modification.
- **The BAD gate is the genuinely novel/unverified bit:** the existing DLM work
  is **always-on** (no probe gate). FairSteer's conditional trigger
  (steer only when ŷ<0.5) on a DLM mask-slot activation is **not in the
  literature** — it is simultaneously your novelty *and* your main empirical
  risk. You must show the gate fires reliably on biased contexts at step 0.

---

## What is empirically validated vs. what you are assuming

**Validated by existing work (LLaDA-8B):**
- Activation directions for high-level behaviors exist and are controllable in
  DLMs (difference-in-means from contrastive prompts works).
- Steering causes large, systematic behavior shifts (safety/refusal: 87.6% → 0%
  refusals when steered).
- Mid-layers are the most steerable.

**Still your burden of proof (no prior DLM evidence):**
- That **bias specifically** (BBQ stereotype direction) is linearly separable in
  a DLM and at which layer (run the probe-accuracy-vs-layer sweep).
- That a **conditional BAD gate** on the mask-slot activation is reliable.
- That magnitude-preserving additive steering (FairSteer) ≈ the
  normalized/projection-ablation steering used in DLM literature, or that one is
  better.

---

## Recommendations for the paper

1. **Scope the claim to QA / single-mask detection.** "Detecting and steering
   implicit bias in diffusion LMs on BBQ via a conditional probe-gated steering
   vector at the answer mask slot." That is novel, clean, and fully supported by
   your `fairsteer/` mask-slot backend.
2. **Replace assumed numbers with measured ones:**
   - Report the **probe-accuracy-vs-layer** curve for the DLM and pick l\* (or a
     band) from it. Do **not** quote 13–15.
   - Treat **α / magnitude** as a swept hyperparameter; do not assume α=1.
3. **Add the BAD-gate ablation** (none vs static/all-rows vs BAD-gated) — this is
   your differentiation from the existing always-on DLM-steering paper. Your
   `ablation.py` already supports `none/static/bad`.
4. **For multi-token / open-ended bias**, steer at every denoising step across a
   layer band, and **cite arXiv:2512.24143** as the steering mechanism rather
   than claiming FairSteer's one-shot recipe carries over.
5. **Position against prior art explicitly:** (a) FairSteer = AR-only;
   (b) arXiv:2512.24143 = DLM steering but **always-on, safety, no detector**;
   (c) **your gap** = *conditional, bias-specific, detection-first* steering in
   DLMs. No prior work covers bias detection in DLMs via BBQ — confirmed by
   search.

## Bottom line for the DiffusionGemma plan

FairSteer's **detection** idea (BAD probe) and **direction** idea (DSV) transfer
to DiffusionGemma; its **intervention** idea (one layer, one shot, α=1,
intermediate layer) is AR-baggage that must be re-tuned for diffusion. Build on
the `fairsteer/` mask-slot backend (already done), run the layer sweep, sweep α,
and lead with the conditional gate as the novelty. That is a sound, publishable
DLM bias-detection paper; a verbatim FairSteer port is not.

---

### Sources
- Activation Steering for Masked Diffusion Language Models — arXiv:2512.24143
  (https://arxiv.org/html/2512.24143v1)
- Peeking Inside Diffusion Language Models with LogitLens — A. Devoto
  (https://alessiodevoto.github.io/Diffusion-Language-Models-Inner-Workings/)
- LLaDA: Large Language Diffusion Models — arXiv:2502.09992
- Activation Steering for Bias Mitigation (AR) — arXiv:2508.09019
- A Survey on Diffusion Language Models — arXiv:2508.10875
- FairSteer: Inference-Time Debiasing for LLMs with Dynamic Activation Steering
  (ACL Findings 2025) — paper PDF in repo root
