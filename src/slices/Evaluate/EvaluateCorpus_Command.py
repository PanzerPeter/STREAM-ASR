from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvaluateCorpus_Command:
    # One configuration of the serial timing pass: the manifest rows to decode (already an evenly
    # strided subsample, never a head slice), and the stage x mode that picks the decoder.
    rows: list[dict[str, Any]]
    mode: str  # "offline" | "streaming"
    ablation_stage: str  # one of EvalConfig.ablation_stages
