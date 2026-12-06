import torch
from torch.nn.utils.rnn import pad_sequence

from src.slices.ExtractFeatures.FeatureBatch_Response import FeatureBatch
from src.slices.ExtractFeatures.NoiseBank import NoiseBank


def collate_features(samples: list) -> FeatureBatch:
    mels, token_lists = zip(*samples)
    feat_lengths = torch.tensor([mel.shape[0] for mel in mels], dtype=torch.long)
    tok_lengths = torch.tensor([len(t) for t in token_lists], dtype=torch.long)
    features = pad_sequence(list(mels), batch_first=True).float()
    tokens = pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in token_lists], batch_first=True
    )
    return FeatureBatch(features, feat_lengths, tokens, tok_lengths)


class NoisyCollator:
    """collate_features plus one background crop per row, drawn in the loader worker."""

    def __init__(self, bank: NoiseBank) -> None:
        self._bank = bank

    def __call__(self, samples: list) -> FeatureBatch:
        batch = collate_features(samples)
        batch.noise = self._bank.crops(batch.feature_lengths.tolist())
        return batch
