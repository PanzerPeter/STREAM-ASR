# Background-noise crops for NoiseMixBatch, cut from the fp16 log-mel cache of the noise manifest
# (MUSAN). It runs in the loader workers, beside the feature reads it mirrors.
import numpy as np
import torch

from src.slices.ExtractFeatures.FeatureCache import FeatureCacheReader, manifest_fingerprint


class NoiseBank:
    def __init__(self, cache_dir: str, split: str, manifest: str) -> None:
        # The fingerprint ties the cache to the manifest it was built from, as for speech caches.
        self._cache = FeatureCacheReader(cache_dir, split, manifest_fingerprint(manifest))

    def crops(self, lengths: list[int]) -> torch.Tensor:
        """[B, max(lengths), n_mels] raw log-mel: per row, a uniformly drawn recording from a
        uniformly drawn frame, tiled when the row is longer (lhotse's CutMix repeats short noise
        the same way). Frames past a row's length are 0 and never mixed."""
        n_mels = self._cache[0].shape[1]
        out = torch.zeros(len(lengths), max(lengths, default=0), n_mels)
        picks = torch.randint(len(self._cache), (len(lengths),)).tolist()
        for row, (length, pick) in enumerate(zip(lengths, picks)):
            noise = self._cache[pick]
            start = int(torch.randint(noise.shape[0], ()))
            out[row, :length] = noise[np.arange(start, start + length) % noise.shape[0]]
        return out
