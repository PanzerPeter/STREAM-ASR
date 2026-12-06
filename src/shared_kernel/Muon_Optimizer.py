# pyright: reportPrivateImportUsage=false
#   torch's `_foreach_*` multi-tensor ops are documented public API with private-looking
#   names -- torch's own optimizers call them -- but they are not in `torch.__all__`, so a
#   strict checker flags every use. mypy accepts them; only this rule needs the exemption.
# Muon (Jordan): replace each 2D weight's momentum with its orthogonal polar factor (approximated by
# a fixed Newton-Schulz quintic) before the step, so every weight matrix receives a spectrally
# normalized update. Only 2D hidden weights are passed here; everything else uses AdamW. The NS
# iterate runs in fp32 for numerical stability even under bf16 autocast.
#
# The iteration is batched over same-shaped matrices: it depends on neither the learning rate nor
# weight decay, so every matrix of one shape orthogonalizes in a single bmm chain. The transducer's
# 135 Muon matrices fall into 22 shape classes, turning ~2700 small kernel launches per optimizer
# step into ~440 -- the same arithmetic, issued in bulk. (Running the iteration in bf16 would be
# faster still and is what Jordan's reference does, but measured on this model it moves the update
# direction by ~7% relative to fp64 where fp32/TF32 moves it by 0.09%, so it stays in fp32.)
#
# Optional NorMuon (Li et al. 2025, arXiv 2510.05491): an orthogonalised update still has very
# unequal row norms, so a few output neurons take most of the step. With row_beta2 > 0 each row is
# divided by the root of an EMA of its mean square, then the whole update is scaled back to the
# Frobenius norm the plain Muon update had. The paper rescales to AdamW's RMS instead; keeping
# Muon's norm keeps the step size, and so the learning rate tuned for plain Muon, unchanged: only
# how the step is shared between rows moves. The EMA needs no bias correction for the same reason
# (a uniform factor on every row cancels in the rescale).
from typing import Callable, overload

import torch

# Jordan's quintic coefficients.
_A, _B, _C = 3.4445, -4.7750, 2.0315


def _newton_schulz_batched(g: torch.Tensor, steps: int) -> torch.Tensor:
    # g: [N, rows, cols] -- N matrices of one shape. Returns the same stack, spectrally normalized.
    x = g.float()
    transpose = x.shape[-2] > x.shape[-1]  # iterate on the wide orientation
    if transpose:
        x = x.transpose(-2, -1)
    x = x / (torch.linalg.matrix_norm(x).view(-1, 1, 1) + 1e-7)
    for _ in range(steps):
        aa = x @ x.transpose(-2, -1)
        x = _A * x + (_B * aa + _C * (aa @ aa)) @ x
    return x.transpose(-2, -1) if transpose else x


def newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert g.ndim == 2, "Muon orthogonalization expects a 2D matrix"
    return _newton_schulz_batched(g.unsqueeze(0), steps).squeeze(0)


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        row_beta2: float = 0.0,
    ) -> None:
        if not 0.0 <= row_beta2 < 1.0:
            raise ValueError(f"row_beta2 must be in [0, 1), got {row_beta2}")
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.row_beta2 = row_beta2

    # `Optimizer.step` is declared with these two overloads, and an override has to repeat them
    # or it reads as returning `float | None` where the base promises `float`.
    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = closure() if closure is not None else None
        # Bucket by (shape, ns_steps) -- everything the Newton-Schulz iteration depends on. The
        # per-parameter lr/weight-decay ride along and are applied after, grouped so the writes go
        # through the multi-tensor kernels too.
        buckets: dict[tuple[tuple[int, ...], int], list[tuple[torch.nn.Parameter, float, float]]]
        buckets = {}
        momentum_groups: dict[float, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("Muon only accepts 2D parameters; route others to AdamW")
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = state["momentum_buffer"] = torch.zeros_like(p.grad)
                bufs, grads = momentum_groups.setdefault(group["momentum"], ([], []))
                bufs.append(buf)
                grads.append(p.grad)
                key = (tuple(p.shape), group["ns_steps"])
                buckets.setdefault(key, []).append((p, group["lr"], group["weight_decay"]))

        for momentum, (bufs, grads) in momentum_groups.items():
            torch._foreach_mul_(bufs, momentum)
            torch._foreach_add_(bufs, grads)

        for (shape, ns_steps), items in buckets.items():
            stacked = torch.stack([self.state[p]["momentum_buffer"] for p, _, _ in items])
            updates = _newton_schulz_batched(stacked, ns_steps)
            # Match the update's RMS to the parameter's fan geometry (Jordan's scaling). Shape is
            # constant within a bucket, so this folds into the batched multiply.
            updates = updates.mul_(max(1.0, shape[0] / shape[1]) ** 0.5)
            if self.row_beta2:
                updates = self._normalise_rows([p for p, _, _ in items], updates)
            applies: dict[tuple[float, float], tuple[list, list]] = {}
            for (p, lr, weight_decay), update in zip(items, updates):
                params, deltas = applies.setdefault((lr, weight_decay), ([], []))
                params.append(p)
                deltas.append(update.to(p.dtype))
            for (lr, weight_decay), (params, deltas) in applies.items():
                if weight_decay:
                    torch._foreach_mul_(params, 1.0 - lr * weight_decay)
                torch._foreach_add_(params, deltas, alpha=-lr)
        return loss

    def _normalise_rows(self, params: list[torch.Tensor], updates: torch.Tensor) -> torch.Tensor:
        # updates: [N, rows, cols], one shape class. Rows are output neurons ([out, in] weights).
        row_sq = []
        for p in params:
            state = self.state[p]
            if "row_sq" not in state:
                state["row_sq"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
            row_sq.append(state["row_sq"])
        torch._foreach_lerp_(
            row_sq, list(updates.pow(2).mean(dim=2).unbind(0)), 1.0 - self.row_beta2
        )
        scale = torch.stack(row_sq).add_(1e-12).rsqrt_().unsqueeze(2)  # [N, rows, 1]
        norm = torch.linalg.matrix_norm(updates).view(-1, 1, 1)
        normed = updates * scale
        return normed.mul_(norm / (torch.linalg.matrix_norm(normed).view(-1, 1, 1) + 1e-12))
