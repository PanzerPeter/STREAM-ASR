# Additive background noise as a per-batch GPU op on raw log-mel (log of mel POWER, see
# LogMel_Transform), where mixing is exact: log(e^x + g e^n) = logaddexp(x, n + log g), up to the
# 1e-10 floor. lhotse mixes precomputed fbank the same way, and icefall's LibriSpeech recipes train
# with MUSAN at p 0.5 and SNR 10 to 20 dB. The SNR is the ratio of mean mel power over the row's
# valid frames, lhotse's energy rule. Runs before SpecAugment, so masks land on the noisy signal.
import math

import torch

from src.shared_kernel.Config_Adapter import get_config


def mix_noise_batch(
    features: torch.Tensor, lengths: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Mix `noise` [B, T, n_mels] into `features` [B, T, n_mels] for a random noise_prob share of
    the rows, each at an SNR drawn uniformly from noise_snr_db. Padding is never touched."""
    cfg = get_config().augment
    batch, num_frames, n_mels = features.shape
    device = features.device
    valid = (torch.arange(num_frames, device=device)[None] < lengths.to(device)[:, None])[..., None]
    x, n = features.float(), noise.float()

    def log_mean_power(z: torch.Tensor) -> torch.Tensor:
        total = z.masked_fill(~valid, -math.inf).flatten(1).logsumexp(dim=1)
        return total - torch.log(lengths.to(device).clamp(min=1) * n_mels)

    lo, hi = cfg.noise_snr_db
    snr = lo + (hi - lo) * torch.rand(batch, device=device)
    gain = log_mean_power(x) - log_mean_power(n) - snr * (math.log(10) / 10)
    mixed = torch.logaddexp(x, n + gain[:, None, None])
    apply = (torch.rand(batch, device=device) < cfg.noise_prob)[:, None, None] & valid
    return torch.where(apply, mixed, x).to(features.dtype)
