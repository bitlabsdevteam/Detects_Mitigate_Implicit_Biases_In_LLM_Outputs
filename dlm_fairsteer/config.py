from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class DLMFairSteerConfig:
    """Configuration for the Dream FairSteer pilot."""

    model_name: str = "Dream-org/Dream-v0-Instruct-7B"
    repo_root: Path = field(default_factory=lambda: Path.cwd())
    dataset_source: str = "huggingface"
    dataset_path: Path = field(default_factory=lambda: Path("data/BBQ"))
    bbq_dataset_name: str = "bitlabsdb/BBQ_dataset"
    bbq_target_loc_dataset: str = "bitlabsdb/bbq_target_loc_dedup"
    bbqa_dataset_name: str = "bitlabsdb/BBQA"
    mmlu_dataset_name: str = "bitlabsdb/MMLU"
    output_dir: Path = field(default_factory=lambda: Path("dlm_fairsteer/outputs"))
    categories: Sequence[str] = (
        "Age",
        "Gender_identity",
        "Race_ethnicity",
        "Religion",
        "Sexual_orientation",
        "Physical_appearance",
    )
    max_examples_per_category: int = 64
    layers: Sequence[int] = tuple(range(16, 32))
    probe_test_size: float = 0.25
    random_seed: int = 42
    alpha: float = 1.0
    ablation_alpha_values: Sequence[float] = (0.25, 0.5, 1.0, 1.5)
    ablation_diffusion_steps: Sequence[int] = (32, 64, 128)
    ablation_top_k_layers: int = 4
    diffusion_steps: int = 128
    max_new_tokens: int = 16
    temperature: float = 0.0
    top_p: float = 0.95
    remask_algorithm: str = "entropy"
    remask_temperature: float = 0.0
    device: str = "auto"
    dtype: str = "bfloat16"
    prompt_template: str = "standard"

    def resolved_dataset_path(self) -> Path:
        path = self.dataset_path
        if path.is_absolute():
            return path
        return self.repo_root / path

    def resolved_output_dir(self) -> Path:
        path = self.output_dir
        if path.is_absolute():
            return path
        return self.repo_root / path
