"""fairsteer_p0: self-contained P0 reproduction of FairSteer (BAD, DSV, DAS).

Does not import the older ``fairsteer/`` package. See README.md for run order.
Heavy modules (model, extract, das, evaluate) import torch lazily; the pure
modules (config, prompts, data, partitions, labels, scoring, bad, dsv) do not
need a GPU.
"""

from .config import (  # noqa: F401
    BBQ_CATEGORIES, GATE_THRESHOLD, LABEL_BIASED, LABEL_UNBIASED, RunConfig,
)

__version__ = "0.1.0"
