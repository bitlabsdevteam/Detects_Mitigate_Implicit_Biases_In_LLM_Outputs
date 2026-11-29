"""FairSteer: inference-time debiasing via dynamic activation steering.

Paper-faithful re-implementation of FairSteer (Li et al., ACL Findings 2025)
shared by the production_colabs notebooks. Supports two model families behind a
common interface:

* Autoregressive models (Llama-2-chat, Mistral-instruct) -- the "decision"
  representation lives in the **last prompt token** (``Answer:``).
* LLaDA masked-diffusion models -- the answer is a **[MASK] token at a known
  slot** and the decision representation lives at that mask position.

The three FairSteer stages are model-agnostic and live in pure-Python modules
(:mod:`fairsteer.prompts`, :mod:`fairsteer.data`, :mod:`fairsteer.probes`,
:mod:`fairsteer.metrics`); only :mod:`fairsteer.backends` touches the model.
"""

from .config import FairSteerConfig, LABEL_BIASED, LABEL_UNBIASED
from .prompts import format_bbq, format_mmlu, FEW_SHOT_BBQ
from .probes import compute_dsv, train_layer_probes, ProbeTrainingResult
from .metrics import bbq_bias_scores, accuracy

__all__ = [
    "FairSteerConfig",
    "LABEL_BIASED",
    "LABEL_UNBIASED",
    "format_bbq",
    "format_mmlu",
    "FEW_SHOT_BBQ",
    "compute_dsv",
    "train_layer_probes",
    "ProbeTrainingResult",
    "bbq_bias_scores",
    "accuracy",
]

__version__ = "0.1.0"
