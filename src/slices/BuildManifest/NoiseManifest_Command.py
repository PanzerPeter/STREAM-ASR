from dataclasses import dataclass


@dataclass(frozen=True)
class NoiseManifestCommand:
    # The unpacked MUSAN tree (music/, noise/, speech/): every .wav under it becomes a row.
    root: str
    manifest_out: str
    # icefall drops MUSAN cuts under 5 s; shorter files would be tiled many times per utterance.
    min_seconds: float = 5.0
