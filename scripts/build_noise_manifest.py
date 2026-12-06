# List the unpacked MUSAN tree (OpenSLR 17: music, noise and speech used as babble) as
# data/manifests/musan.jsonl, the noise source of NoiseMixBatch. Then scripts/precompute_features.py
# builds its mel cache, after which data/musan/ can be deleted.
import sys

from src.shared_kernel.Config_Adapter import get_config
from src.slices.BuildManifest.NoiseManifest_Command import NoiseManifestCommand
from src.slices.BuildManifest.NoiseManifest_Handler import build_noise_manifest


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "data/musan"
    out = get_config().augment.noise_manifest
    rows = build_noise_manifest(NoiseManifestCommand(root=root, manifest_out=out))
    print(f"{out}: {rows} recordings from {root}")


if __name__ == "__main__":
    main()
