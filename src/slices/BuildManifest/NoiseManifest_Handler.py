import json
import os
from pathlib import Path

import soundfile as sf

from src.shared_kernel.Config_Adapter import get_config
from src.slices.BuildManifest.NoiseManifest_Command import NoiseManifestCommand


def build_noise_manifest(cmd: NoiseManifestCommand) -> int:
    """Write one row per noise recording, in sorted path order: the feature cache is indexed by row
    order, so a rebuild must list the same files the same way. Rows carry an empty transcript;
    their audio is never a training target, only an additive background (NoiseMixBatch)."""
    if not os.path.isdir(cmd.root):
        raise FileNotFoundError(cmd.root)
    os.makedirs(os.path.dirname(cmd.manifest_out) or ".", exist_ok=True)
    rate = get_config().audio.sample_rate
    rows = 0
    with open(cmd.manifest_out, "w", encoding="utf-8") as out:
        for path in sorted(Path(cmd.root).rglob("*.wav")):
            info = sf.info(str(path))
            if info.frames < cmd.min_seconds * info.samplerate:
                continue
            uttid = str(path.relative_to(cmd.root).with_suffix("")).replace(os.sep, "/")
            # Length at the config rate, the unit every manifest row uses (decode resamples to it).
            samples = round(info.frames * rate / info.samplerate)
            row = {"uttid": uttid, "audio_filepath": str(path), "text": "", "num_samples": samples}
            out.write(json.dumps(row) + "\n")
            rows += 1
    return rows
