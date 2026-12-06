import pytest
import torch

from src.shared_kernel.Muon_Optimizer import Muon, newton_schulz_orthogonalize


def test_newton_schulz_flattens_singular_spectrum():
    # Muon's Newton-Schulz is APPROXIMATE spectral normalization: it collapses a matrix's
    # singular-value spectrum toward 1 (spectrally normalizing every 2D update), not exact
    # orthogonalization: the min singular value floors around 0.68 with the 5-step Jordan
    # quintic. Validate that real contract: the raw matrix's wide, ill-conditioned spectrum is
    # flattened into a tight band near 1 with far better conditioning.
    torch.manual_seed(0)
    g = torch.randn(64, 32)
    sv_g = torch.linalg.svdvals(g.float())
    u = newton_schulz_orthogonalize(g, steps=5)
    sv_u = torch.linalg.svdvals(u)
    assert sv_u.max() < 1.3 and sv_u.min() > 0.5  # flattened into a tight band near 1
    assert sv_u.max() / sv_u.min() < (sv_g.max() / sv_g.min()) / 2  # conditioning sharply improved
    gram = u.t() @ u
    assert (gram - torch.eye(32)).abs().max() < 0.5  # approximately orthonormal (Jordan band)


def test_muon_step_reduces_quadratic_loss():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(16, 16))
    target = torch.randn(16, 16)
    opt = Muon([w], lr=0.05, momentum=0.9, ns_steps=5)
    first = None
    for _ in range(50):
        opt.zero_grad()
        loss = ((w - target) ** 2).mean()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first


def test_muon_rejects_non_2d_params():
    # Lock the 2D-only contract: routing a bias/1D (or any non-matrix) param to Muon must raise,
    # not silently mis-orthogonalize. Non-2D params belong on AdamW, which is what
    # partition_params enforces.
    w = torch.nn.Parameter(torch.randn(8))  # 1D
    (w * 2).sum().backward()  # give it a real gradient so step() reaches the ndim check
    opt = Muon([w], lr=0.01)
    with pytest.raises(ValueError):
        opt.step()


def _one_step(row_beta2: float, grads: list[torch.Tensor]) -> list[torch.Tensor]:
    # Returns each step's update (param before minus after, over lr), from the same start.
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(24, 16))
    opt = Muon([w], lr=0.1, momentum=0.0, row_beta2=row_beta2)
    updates = []
    for g in grads:
        before = w.detach().clone()
        w.grad = g.clone()
        opt.step()
        updates.append((before - w.detach()) / 0.1)
    return updates


def test_normuon_keeps_the_muon_step_size_and_evens_the_rows():
    # NorMuon only redistributes the step between rows: the update's Frobenius norm is plain
    # Muon's, so a learning rate tuned for Muon still applies; the rows' norms become even.
    torch.manual_seed(1)
    g = torch.randn(24, 16) * torch.linspace(0.1, 5.0, 24)[:, None]  # very unequal rows
    plain = _one_step(0.0, [g] * 20)
    rows = _one_step(0.95, [g] * 20)
    for a, b in zip(plain, rows):
        assert torch.allclose(torch.linalg.matrix_norm(a), torch.linalg.matrix_norm(b), rtol=1e-5)
    spread = lambda u: (u.norm(dim=1).max() / u.norm(dim=1).min()).item()  # noqa: E731
    assert spread(rows[-1]) < 1.01 < spread(plain[-1])


def test_row_beta2_zero_is_plain_muon():
    # Momentum 0: the update is the orthogonalised gradient at Jordan's fan scaling, exactly.
    g = torch.randn(24, 16)
    expected = newton_schulz_orthogonalize(g) * (24 / 16) ** 0.5
    assert torch.allclose(_one_step(0.0, [g])[0], expected, atol=1e-6)
    with pytest.raises(ValueError, match="row_beta2"):
        Muon([torch.nn.Parameter(torch.randn(2, 2))], row_beta2=1.0)
