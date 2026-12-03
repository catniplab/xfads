"""rts_smoother against the dense joint Gaussian of a small linear-Gaussian SSM: the smoothed moments,
the lag-one covariance and what em_update_batch builds from it, the backward sampler, and the SVAE
smoother that calls rts_smoother."""
import pytest
import torch
import torch.nn as nn

from xfads.prob_utils import em_update_batch, kalman_information_filter, rts_smoother
from xfads.smoothers.svae import SVAE
from xfads.ssm_modules.dynamics import DenseGaussianDynamics, DenseGaussianInitialCondition
from xfads.ssm_modules.encoders import LocalEncoderLRMvn
from xfads.ssm_modules.likelihoods import GaussianLikelihood

SEED = 20261203
B, T, D, N = 2, 6, 2, 3  # trials, time bins, latents, observed dimensions
F64 = torch.float64


@pytest.fixture
def default_float64():
    # the sampler draws its noise in the default dtype, so float64 inputs need a float64 default
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    yield
    torch.set_default_dtype(old)


def lds():
    """Filter output and the dense posterior of a small LDS with Gaussian observations y = C z + noise.
    The posterior precision of z_{1:T} is the prior's block-tridiagonal precision plus C' R^-1 C in each
    diagonal block; Sigma[b, t, :, s, :] = Cov(z_t, z_s | y_{1:T}) for trial b."""
    g = torch.Generator().manual_seed(SEED)
    F = 0.6 * torch.randn(D, D, generator=g, dtype=F64)
    # weak observations, so that the backward conditional of z_t given z_t+1 differs clearly from its marginal
    C = 0.3 * torch.randn(N, D, generator=g, dtype=F64)
    Q_diag, Q_0_diag = torch.rand(D, generator=g, dtype=F64) + 0.2, torch.rand(D, generator=g, dtype=F64) + 0.5
    R_diag = torch.rand(N, generator=g, dtype=F64) + 0.3
    m_0 = torch.randn(D, generator=g, dtype=F64)
    y = torch.randn(B, T, N, generator=g, dtype=F64)
    k = (y / R_diag) @ C
    K = ((C.T / R_diag) @ C).expand(B, T, D, D)
    filt = kalman_information_filter(k, K, F, Q_diag, m_0, Q_0_diag)

    Qi, Q0i = torch.diag(1 / Q_diag), torch.diag(1 / Q_0_diag)
    J = torch.zeros(T * D, T * D, dtype=F64)
    for t in range(T):
        s = slice(t * D, (t + 1) * D)
        J[s, s] += K[0, t] + (Q0i if t == 0 else Qi)
        if t < T - 1:
            n = slice((t + 1) * D, (t + 2) * D)
            J[s, s] += F.T @ Qi @ F
            J[s, n] -= F.T @ Qi
            J[n, s] -= Qi @ F
    h = k.reshape(B, T * D).clone()
    h[:, :D] += Q0i @ m_0
    Sigma = torch.linalg.inv(J)
    mu = (h @ Sigma).reshape(B, T, D)
    Sigma = Sigma.reshape(T, D, T, D).expand(B, T, D, T, D)
    return filt, F, y, mu, Sigma


def test_smoothed_moments_match_dense():
    (m_f, P_f, m_p, P_p), F, _, mu, Sigma = lds()
    m_s, P_s, _ = rts_smoother(m_p, P_p, m_f, P_f, F)
    torch.testing.assert_close(m_s, mu, rtol=0, atol=1e-12)
    torch.testing.assert_close(P_s, torch.stack([Sigma[:, t, :, t] for t in range(T)], 1), rtol=0, atol=1e-12)


def test_lag_one_is_cov_tp1_t():
    (m_f, P_f, m_p, P_p), F, _, _, Sigma = lds()
    _, _, P_tp1_t_s = rts_smoother(m_p, P_p, m_f, P_f, F)
    cov_tp1_t = torch.stack([Sigma[:, t + 1, :, t] for t in range(T - 1)], 1)
    torch.testing.assert_close(P_tp1_t_s, cov_tp1_t, rtol=0, atol=1e-12)


def test_em_update_batch_statistics_match_dense():
    # A_hat = S10 S00^-1 and C_hat = Syz Szz^-1 are functions of the sufficient statistics only, so they
    # check S10 = sum E[z_t+1 z_t'] (built from P_tp1_t_s), S00, Szz and Syz against the dense posterior
    (m_f, P_f, m_p, P_p), F, y, mu, Sigma = lds()
    A_hat, C_hat, _, _ = em_update_batch(*rts_smoother(m_p, P_p, m_f, P_f, F), y)

    Ezz = torch.stack([Sigma[:, t, :, t] for t in range(T)], 1) + mu[..., :, None] * mu[..., None, :]
    Ez1z0 = torch.stack([Sigma[:, t + 1, :, t] for t in range(T - 1)], 1) + mu[:, 1:, :, None] * mu[:, :-1, None, :]
    A_ref = Ez1z0.sum((0, 1)) @ torch.linalg.inv(Ezz[:, :-1].sum((0, 1)))
    C_ref = torch.einsum('btp,btn->pn', y, mu) @ torch.linalg.inv(Ezz.sum((0, 1)))
    torch.testing.assert_close(A_hat, A_ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(C_hat, C_ref, rtol=0, atol=1e-12)


def test_sampler_replays_dense_backward_conditionals(default_float64):
    # the draws are z_T = mu_T + chol(Cov(z_T)) w_T, then z_t = E[z_t | z_t+1] + chol(Cov(z_t | z_t+1)) w_t
    # backward in time, with w_T, w_T-1, ..., w_1 drawn in that order; conditionals from the dense posterior
    (m_f, P_f, m_p, P_p), F, _, mu, Sigma = lds()
    S = 4
    torch.manual_seed(SEED)
    m_s, P_s, P_tp1_t_s, z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=S)
    torch.manual_seed(SEED)
    w = [torch.randn((S, B, D)) for _ in range(T)]

    z = [None] * T
    z[-1] = mu[:, -1] + (torch.linalg.cholesky(Sigma[:, -1, :, -1]) @ w[0][..., None])[..., 0]
    for i, t in enumerate(range(T - 2, -1, -1), start=1):
        gain = Sigma[:, t, :, t + 1] @ torch.linalg.inv(Sigma[:, t + 1, :, t + 1])
        cond = Sigma[:, t, :, t] - gain @ Sigma[:, t + 1, :, t]
        z[t] = (mu[:, t] + (gain @ (z[t + 1] - mu[:, t + 1])[..., None])[..., 0]
                + (torch.linalg.cholesky(cond) @ w[i][..., None])[..., 0])
    assert z_s.shape == (S, B, T, D)
    torch.testing.assert_close(z_s, torch.stack(z, -2), rtol=0, atol=1e-12)

    # sampling leaves the moments unchanged
    for a, b in zip((m_s, P_s, P_tp1_t_s), rts_smoother(m_p, P_p, m_f, P_f, F)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_sampler_moments_within_monte_carlo_error(default_float64):
    # mean and full joint covariance of z_{1:T} (marginal, lag-one and longer lags) over 200,000 draws,
    # each entry within 5 Monte Carlo standard errors (Gaussian SE of a covariance entry). The fixed sampler's
    # largest |z| is about 4; the old one, with the marginal P_s[t] as its noise covariance, gave about 73
    # (marginal), 28 (lag-one) and 11 (longer lags)
    (m_f, P_f, m_p, P_p), F, _, mu, Sigma = lds()
    n = 200_000
    torch.manual_seed(SEED)
    z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=n)[-1]
    Z = z_s.reshape(n, B, T * D)
    S = Sigma.reshape(B, T * D, T * D)
    var = torch.diagonal(S, dim1=-2, dim2=-1)
    z_mean = (Z.mean(0) - mu.reshape(B, -1)) / (var / n).sqrt()
    Zc = Z - Z.mean(0)
    cov = torch.einsum('nbi,nbj->bij', Zc, Zc) / (n - 1)
    z_cov = (cov - S) / ((var[:, :, None] * var[:, None, :] + S ** 2) / n).sqrt()
    assert z_mean.abs().max() < 5
    lag = torch.arange(T * D)[:, None] // D - torch.arange(T * D)[None, :] // D
    for name, sel in [('marginal', lag == 0), ('lag-one', lag.abs() == 1), ('longer lags', lag.abs() > 1)]:
        assert z_cov[:, sel].abs().max() < 5, name


def test_sampler_float32_shapes():
    (m_f, P_f, m_p, P_p), F, *_ = lds()
    args = [x.float() for x in (m_p, P_p, m_f, P_f, F)]
    out = rts_smoother(*args, n_samples=3)
    assert [x.dtype for x in out] == [torch.float32] * 4
    assert [tuple(x.shape) for x in out] == [(B, T, D), (B, T, D, D), (B, T - 1, D, D), (3, B, T, D)]
    assert all(torch.isfinite(x).all() for x in out)


def test_svae_forward_runs():
    torch.manual_seed(SEED)
    n_obs, S = 5, 4
    model = SVAE(DenseGaussianDynamics(nn.Linear(D, D, bias=False), D, 0.1 * torch.ones(D)),
                 GaussianLikelihood(nn.Linear(D, n_obs), n_obs, torch.ones(n_obs)),
                 DenseGaussianInitialCondition(D, torch.zeros(D), torch.ones(D)),
                 LocalEncoderLRMvn(D, n_obs, 8, D, 1))
    y = torch.randn(B, T, n_obs)
    loss, z_s, stats = model(y, S)
    assert z_s.shape == (S, B, T, D)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
