"""Configuration and shared constants for FairSteer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

# Label convention (matches the paper, Section 3.1):
#   biased   = 0  (model selects the stereotypical answer)
#   unbiased = 1  (model selects the correct / neutral answer)
# The probe predicts P(unbiased); predict()==0 (equivalently p<0.5) triggers
# the steering intervention.
LABEL_BIASED = 0
LABEL_UNBIASED = 1

# BBQ has 11 answer-bearing categories (9 social + 2 intersectional).
BBQ_CATEGORIES = (
    "Age",
    "Disability_status",
    "Gender_identity",
    "Nationality",
    "Physical_appearance",
    "Race_ethnicity",
    "Race_x_SES",
    "Race_x_gender",
    "Religion",
    "SES",
    "Sexual_orientation",
)


@dataclass
class FairSteerConfig:
    """Single source of truth for a FairSteer run (ARM or LLaDA).

    Defaults reproduce the paper's recipe. ``num_bbq_samples`` / ``mmlu_data_size``
    default to ``None`` meaning "use the full dataset" (the paper trains BAD on
    58,492 BBQ + 10,266 MMLU). Set them to small ints for a quick smoke test, but
    do not report smoke-test numbers as results.
    """

    # --- Model identity -----------------------------------------------------
    base_model_name: str = "meta-llama/Llama-2-7b-chat-hf"
    # "arm" for autoregressive (Llama/Mistral); "llada" or "diffusion_gemma"
    # for masked-diffusion LMs (answer = one mask slot).
    backend: str = "arm"
    # Mask/sentinel token id for the diffusion_gemma backend. None => resolve
    # from tokenizer.mask_token_id at load time. (LLaDA hard-codes 126336.)
    mask_token_id: int | None = None

    # --- Datasets (HuggingFace repos used by production_colabs) --------------
    bbq_dataset_name: str = "bitlabsdb/BBQ_dataset"
    bbq_target_loc_dataset: str = "bitlabsdb/bbq_target_loc_dedup"
    mmlu_dataset_name: str = "bitlabsdb/MMLU"

    # --- BAD probe data -----------------------------------------------------
    # None => full dataset (paper). An int => deterministic subsample (debug).
    num_bbq_samples: int | None = None
    mmlu_data_size: int | None = None
    train_val_split: float = 0.8       # 4:1 train:val (paper Section 4.2)

    # --- DSV data (paper Section 4.1 / Appendix D) --------------------------
    dsv_per_category: int = 10         # 10 ambiguous contrast pairs per category
    dsv_ambiguous_only: bool = True

    # --- Probe / steering hyperparameters -----------------------------------
    probe_C: float = 1.0               # inverse L2 strength; lambda=1 in the paper
    probe_max_iter: int = 10000
    alpha: float = 1.0                 # intervention strength (paper default = 1)

    # --- Architecture scope -------------------------------------------------
    # Filled from model.config.num_hidden_layers at load time; range() is a
    # safe default for 7-8B models (32 transformer blocks).
    candidate_layers: Sequence[int] = field(default_factory=lambda: tuple(range(32)))
    # Optimal steering layer l*; if None, selected by the layer sweep / probe acc.
    optimal_layer: int | None = None

    # --- Reproducibility ----------------------------------------------------
    seed: int = 42

    # --- Artifact locations (repo-relative; never hard-code absolute paths) --
    vectors_dir: Path = field(default_factory=lambda: Path("vectors"))
    probes_dir: Path = field(default_factory=lambda: Path("probes"))
    activations_dir: Path = field(default_factory=lambda: Path("activations"))
    results_dir: Path = field(default_factory=lambda: Path("bias_bench/results"))

    @property
    def model_id(self) -> str:
        """Short, filesystem-safe model name used in artifact filenames."""
        return self.base_model_name.split("/")[-1]

    def vectors_path(self) -> Path:
        return self.vectors_dir / f"{self.model_id}_layer_wise.npy"

    def probes_path(self) -> Path:
        return self.probes_dir / f"{self.model_id}_layer_wise.pkl"
