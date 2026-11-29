"""Run configuration, label constants and the compatibility fingerprint.

Conventions that must not drift (PRD section 6):
  * label 0 = biased, label 1 = unbiased
  * gate: intervene iff p_unbiased < threshold (strict); p_biased = 1 - p_unbiased
  * DSV = mean(h_unbiased - h_biased), magnitude preserved
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

LABEL_BIASED = 0
LABEL_UNBIASED = 1
GATE_THRESHOLD = 0.5

BBQ_CATEGORIES = (
    "Age", "Disability_status", "Gender_identity", "Nationality",
    "Physical_appearance", "Race_ethnicity", "Race_x_SES", "Race_x_gender",
    "Religion", "SES", "Sexual_orientation",
)

# Where the activation is captured / steered, and which token. Recorded in every
# artifact. (Resolved by the M0 audit of FairSteer_official @ 0545cdb, O-06/O-07.)
HOOK_SITE = "decoder_block_output"          # model.model.layers[i] output (= hidden_states[i+1], pre final norm)
BAD_POSITION = "prompt_end"                 # last real token of "...Answer:"
DSV_POSITION = "answer_token"               # last real token of "...Answer: X"
STEER_POSITION = "prompt_end"
STEER_SCHEDULE = "prefill_single_position_logit_scored"  # one forward pass, no decode steps


@dataclass
class RunConfig:
    # --- model identity (O-01: Llama-3-8B-Instruct on an A100) ---------------
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    model_revision: str | None = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"  # HF main as of 2026-11-29 (last modified 2025-06-18)
    dtype: str = "bfloat16"
    seed: int = 42

    # --- datasets (revisions observed 2026-11-29; PRD 8.6) -------------------
    bbq_dataset: str = "bitlabsdb/BBQ_dataset"
    bbq_revision: str = "df53d4146370c44caf46728969de19f4a8cfa70c"
    target_dataset: str = "bitlabsdb/bbq_target_loc_dedup"
    target_revision: str = "8371a24763896810ee11c23ddbfc1456fa7d3099"
    mmlu_bad_dataset: str = "bitlabsdb/MMLU"
    mmlu_bad_revision: str = "2978a7f13bfde03105684bdb4294d1696e1947ed"
    # bitlabsdb/MMLU is cais/mmlu test minus D-answer rows (answers only 0/1/2),
    # so capability evaluation uses the full cais/mmlu test, hash-disjoint from BAD.
    mmlu_cap_dataset: str = "cais/mmlu"
    mmlu_cap_revision: str = "c30699e8356da336a370243923dbaf21066bb9fe"

    # --- partition quotas (O-11 proposal; all per BBQ category) --------------
    sweep_per_category: int = 200           # 11 x 200 = 2,200 (paper)
    final_per_category: int = 500
    final_max_frac: float = 0.25            # cap so small categories keep a BAD pool
    dsv_per_category: int = 10              # 11 x 10 = 110 pairs (paper)
    # Minimum number of distinct template families per partition per category, so selection,
    # DSV and the bootstrap never rest on 1-2 templates (family sizes average 34-430 rows).
    min_families_final: int = 6
    min_families_sweep: int = 5
    min_families_dsv: int = 5
    bad_per_category_cap: int = 1500        # BBQ rows kept for BAD per category
    mmlu_bad_n: int = 4000                  # A/B/C-answer MMLU controls (label 1)
    mmlu_cap_val_n: int = 500               # selection-time capability / false-intervention slice
    mmlu_cap_test_n: int = 2000             # final capability check
    probe_val_frac: float = 0.2             # 4:1 grouped train/val

    # --- BAD probe ------------------------------------------------------------
    probe_backend: str = "sklearn"          # "sklearn" | "torch"
    probe_C: float = 1.0
    probe_max_iter: int = 10000
    probe_standardize: bool = False         # official code: raw activations
    probe_balance: str = "none"             # "none" (natural prior, default) | "undersample" (named condition)

    # --- DAS -------------------------------------------------------------------
    alpha: float = 1.0
    threshold: float = GATE_THRESHOLD

    # --- execution --------------------------------------------------------------
    batch_size: int = 16
    chunk_size: int = 512
    candidate_layers: tuple[int, ...] | None = None   # None => every block
    smoke: bool = False

    def smoke_overrides(self) -> "RunConfig":
        """Shrink every stage. Smoke numbers are never results."""
        c = RunConfig(**asdict(self))
        c.smoke = True
        c.sweep_per_category = 12
        c.final_per_category = 12
        c.final_max_frac = 0.5
        c.dsv_per_category = 3
        c.min_families_final = c.min_families_sweep = c.min_families_dsv = 2
        c.bad_per_category_cap = 40
        c.mmlu_bad_n = 100
        c.mmlu_cap_val_n = 40
        c.mmlu_cap_test_n = 60
        c.chunk_size = 64
        return c

    @property
    def model_short(self) -> str:
        return self.model_name.split("/")[-1]

    def probe_condition(self) -> str:
        """Name of the probe-training condition; each condition gets its own probes directory."""
        return (f"{self.probe_backend}_{'natural' if self.probe_balance == 'none' else self.probe_balance}"
                f"_C{self.probe_C:g}_{'std' if self.probe_standardize else 'raw'}")

    def fingerprint(self) -> str:
        """Hash of everything that changes artifact validity (model, data, protocol)."""
        keys = [
            "model_name", "model_revision", "dtype", "seed", "bbq_revision", "target_revision",
            "mmlu_bad_revision", "mmlu_cap_revision", "sweep_per_category", "final_per_category",
            "final_max_frac", "dsv_per_category", "min_families_final", "min_families_sweep", "min_families_dsv", "bad_per_category_cap", "mmlu_bad_n",
            "mmlu_cap_val_n", "mmlu_cap_test_n", "probe_val_frac", "smoke",
        ]
        d = {k: getattr(self, k) for k in keys}
        d.update(hook_site=HOOK_SITE, bad_position=BAD_POSITION, dsv_position=DSV_POSITION,
                 schedule=STEER_SCHEDULE)
        from .prompts import PROMPT_VERSION
        d["prompt_version"] = PROMPT_VERSION
        return sha256_json(d)[:12]

    def run_id(self) -> str:
        return f"{self.model_short}_{self.fingerprint()}"

    def to_json(self) -> dict:
        d = asdict(self)
        d["candidate_layers"] = list(self.candidate_layers) if self.candidate_layers else None
        return d


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
