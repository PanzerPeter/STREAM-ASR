# Sequence padding + chunk-visibility masks (pure fns, Shared Kernel eligible)
import torch


def make_pad_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    # True where the position index is >= that row's valid length, i.e. padding.
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)  # [1, max_len]
    return positions >= lengths.unsqueeze(1)  # [B, max_len]


def make_future_mask(
    lengths: torch.Tensor, seq_len: int, chunk_size: int, taps: int
) -> torch.Tensor | None:
    """[B, T, taps] bool: frame t may read frame t + j + 1 iff that frame is real and in t's chunk.

    The conv's look-ahead stops at the attention chunk's right edge, the most a streaming chunk
    holds, so batched forward and streaming see the same frames. chunk_size <= 0 = full context
    (only the row's length bounds it); taps 0 -> None (causal conv only).
    """
    if taps <= 0:
        return None
    t = torch.arange(seq_len, device=lengths.device)
    ahead = t[:, None] + torch.arange(1, taps + 1, device=lengths.device)  # [T, taps]
    ok = ahead[None] < lengths[:, None, None]
    if chunk_size > 0:
        ok &= (ahead < (t // chunk_size + 1)[:, None] * chunk_size)[None]
    return ok


def make_chunk_mask(
    seq_len: int, chunk_size: int, left_context: int, device: torch.device
) -> torch.Tensor | None:
    """Chunk-causal visibility with a CHUNK-granular left window. True = attend.

    Query i in the chunk starting at s(i) sees key j iff s(i) - left <= j < s(i) + chunk. The window
    is anchored at the chunk start, not at i, because that is what a streaming ring buffer holds:
    a per-frame window would give each query of one chunk a different history and break
    streaming == batched. chunk_size <= 0 -> full context (None); left_context < 0 -> unlimited.
    """
    if chunk_size <= 0:
        return None
    idx = torch.arange(seq_len, device=device)
    start = (idx // chunk_size * chunk_size).unsqueeze(1)  # [T, 1] chunk start of each query
    visible = idx.unsqueeze(0) < start + chunk_size
    if left_context >= 0:
        visible &= idx.unsqueeze(0) >= start - left_context
    return visible
