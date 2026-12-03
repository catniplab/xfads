"""rts_smoother against the dense joint Gaussian of a small linear-Gaussian SSM: the smoothed moments,
the lag-one covariance and what em_update_batch builds from it, the backward sampler, and the SVAE
smoother that calls rts_smoother."""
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


def lds(u=None):
    """Filter output and the dense posterior of a small LDS with Gaussian observations y = C z + noise, and
    the transition z_t+1 = F z_t + u + w when an offset u is given. The posterior precision of z_{1:T} is the
    prior's block-tridiagonal precision plus C' R^-1 C in each diagonal block, and the precision-weighted
    posterior mean is k plus the prior precision times the prior mean;
    Sigma[b, t, :, s, :] = Cov(z_t, z_s | y_{1:T}) for trial b."""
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
    # the offset's part d_t of the prior mean: d_0 = 0, d_t+1 = F d_t + u. kalman_information_filter has no input
    # term, so it filters z_t - d_t (information k_t - K_t d_t) and its means are shifted back by d_t, which gives
    # m_p[t+1] = F m_f[t] + u
    d = torch.zeros(T, D, dtype=F64)
    for t in range(T - 1):
        d[t + 1] = F @ d[t] + (0 if u is None else u)
    m_f, P_f, m_p, P_p = kalman_information_filter(k - (K @ d[:, :, None])[..., 0], K, F, Q_diag, m_0, Q_0_diag)
    filt = m_f + d, P_f, m_p + d, P_p

    Qi, Q0i = torch.diag(1 / Q_diag), torch.diag(1 / Q_0_diag)
    J = torch.zeros(T * D, T * D, dtype=F64)  # prior precision
    for t in range(T):
        s = slice(t * D, (t + 1) * D)
        J[s, s] += Q0i if t == 0 else Qi
        if t < T - 1:
            n = slice((t + 1) * D, (t + 2) * D)
            J[s, s] += F.T @ Qi @ F
            J[s, n] -= F.T @ Qi
            J[n, s] -= Qi @ F
    # the prior mean is F^t m_0 + d_t, and the prior precision times F^t m_0 is Q_0^-1 m_0 in the first block
    h = k.reshape(B, T * D) + J @ d.reshape(-1)
    h[:, :D] += Q0i @ m_0
    J += torch.block_diag(*K[0])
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


def test_em_update_batch_matches_dense_m_step():
    # the M-step of em_update_batch's docstring, built from the dense posterior: A and C check the statistics
    # S10 = sum E[z_t+1 z_t'] (from P_tp1_t_s), S00, Szz and Syz; Q and R check how they are combined
    (m_f, P_f, m_p, P_p), F, y, mu, Sigma = lds()
    A_hat, C_hat, Q_hat, R_hat = em_update_batch(*rts_smoother(m_p, P_p, m_f, P_f, F), y)

    Ezz = torch.stack([Sigma[:, t, :, t] for t in range(T)], 1) + mu[..., :, None] * mu[..., None, :]
    Ez1z0 = torch.stack([Sigma[:, t + 1, :, t] for t in range(T - 1)], 1) + mu[:, 1:, :, None] * mu[:, :-1, None, :]
    S00, S11, S10, Szz = Ezz[:, :-1].sum((0, 1)), Ezz[:, 1:].sum((0, 1)), Ez1z0.sum((0, 1)), Ezz.sum((0, 1))
    Syz, Syy = torch.einsum('btp,btn->pn', y, mu), torch.einsum('btp,btq->pq', y, y)
    A_ref = S10 @ torch.linalg.inv(S00)
    C_ref = Syz @ torch.linalg.inv(Szz)
    Q_ref = (S11 - A_ref @ S10.T - S10 @ A_ref.T + A_ref @ S00 @ A_ref.T) / (B * (T - 1))
    R_ref = (Syy - C_ref @ Syz.T - Syz @ C_ref.T + C_ref @ Szz @ C_ref.T) / (B * T)
    for got, ref in (A_hat, A_ref), (C_hat, C_ref), (Q_hat, Q_ref), (R_hat, R_ref):
        torch.testing.assert_close(got, ref, rtol=0, atol=1e-12)
    for X in Q_hat, R_hat:
        torch.testing.assert_close(X, X.T, rtol=0, atol=1e-12)


def dense_draws(mu, Sigma, w):
    """Backward draws from the dense posterior: z_T = mu_T + chol(Cov(z_T)) w[0], then
    z_t = E[z_t | z_t+1] + chol(Cov(z_t | z_t+1)) w[i] for t = T-1, ..., 1 and i = 1, ..., T-1."""
    z = [None] * T
    z[-1] = mu[:, -1] + (torch.linalg.cholesky(Sigma[:, -1, :, -1]) @ w[0][..., None])[..., 0]
    for i, t in enumerate(range(T - 2, -1, -1), start=1):
        gain = Sigma[:, t, :, t + 1] @ torch.linalg.inv(Sigma[:, t + 1, :, t + 1])
        cond = Sigma[:, t, :, t] - gain @ Sigma[:, t + 1, :, t]
        z[t] = (mu[:, t] + (gain @ (z[t + 1] - mu[:, t + 1])[..., None])[..., 0]
                + (torch.linalg.cholesky(cond) @ w[i][..., None])[..., 0])
    return torch.stack(z, -2)


def test_sampler_replays_dense_backward_conditionals():
    # the draws are z_T = mu_T + chol(Cov(z_T)) w_T, then z_t = E[z_t | z_t+1] + chol(Cov(z_t | z_t+1)) w_t
    # backward in time, with w_T, w_T-1, ..., w_1 drawn in that order in the inputs' dtype (float64 here,
    # under the float32 default); conditionals from the dense posterior
    (m_f, P_f, m_p, P_p), F, _, mu, Sigma = lds()
    S = 4
    torch.manual_seed(SEED)
    m_s, P_s, P_tp1_t_s, z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=S)
    state = torch.get_rng_state()
    torch.manual_seed(SEED)
    w = [torch.randn((S, B, D), dtype=F64) for _ in range(T)]
    # these T draws and no others
    assert torch.equal(torch.get_rng_state(), state)
    assert z_s.shape == (S, B, T, D)
    torch.testing.assert_close(z_s, dense_draws(mu, Sigma, w), rtol=0, atol=1e-12)

    # sampling leaves the moments unchanged
    for a, b in zip((m_s, P_s, P_tp1_t_s), rts_smoother(m_p, P_p, m_f, P_f, F)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_sampler_moments_within_monte_carlo_error():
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


def test_affine_transition_matches_dense():
    # z_t+1 = F z_t + u + w, so the supplied prediction m_p[t+1] = F m_f[t] + u is not F m_f[t]: the smoothed
    # means and the replayed draws must match the dense posterior of the affine model
    u = torch.tensor([1.0, -0.5], dtype=F64)
    (m_f, P_f, m_p, P_p), F, _, mu, Sigma = lds(u)
    torch.testing.assert_close(m_p[:, 1:], m_f[:, :-1] @ F.T + u, rtol=0, atol=1e-12)
    S = 4
    torch.manual_seed(SEED)
    m_s, _, _, z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=S)
    torch.manual_seed(SEED)
    w = [torch.randn((S, B, D), dtype=F64) for _ in range(T)]
    torch.testing.assert_close(m_s, mu, rtol=0, atol=1e-12)
    torch.testing.assert_close(z_s, dense_draws(mu, Sigma, w), rtol=0, atol=1e-12)


def test_sampler_float32_conditional_covariance_small_Q():
    # float32 filter and smoother with |Q| / |P_f| from 9.7 to 37 eps (median 17; spectral norms), so that
    # z_0 is nearly fixed by z_1 (T = 2).
    # Cov(z_0 | z_1, y) is read back from the draws: the draw of z_0 minus its dense conditional mean given the
    # drawn z_1 is chol(P_c) w_0, with w_0 replayed. Against the float64 dense reference J_00^-1 (J the posterior
    # precision of (z_0, z_1)), the median relative error over 64 trials is 0.009 for the Joseph form and
    # 0.061 for the subtraction P_f - G P_p G' it replaced (largest 0.017 and 0.14)
    g = torch.Generator().manual_seed(SEED)
    n_trials, n_lat, S, eps = 64, 3, 8, torch.finfo(torch.float32).eps
    F = 0.9 * torch.linalg.qr(torch.randn(n_lat, n_lat, generator=g, dtype=F64))[0]
    A = torch.randn(n_trials, 2, n_lat, n_lat, generator=g, dtype=F64)
    K = A @ A.mT / n_lat
    k = torch.randn(n_trials, 2, n_lat, generator=g, dtype=F64)
    Q_diag = 10 * eps * (0.5 + 1.5 * torch.rand(n_lat, generator=g, dtype=F64))
    Q_0_diag = 0.5 + 1.5 * torch.rand(n_lat, generator=g, dtype=F64)
    F, K, k, Q_diag, Q_0_diag = (x.float() for x in (F, K, k, Q_diag, Q_0_diag))
    m_f, P_f, m_p, P_p = kalman_information_filter(k, K, F, Q_diag, torch.zeros(n_lat), Q_0_diag)
    torch.manual_seed(SEED)
    z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=S)[-1].double()
    torch.manual_seed(SEED)
    w_0 = [torch.randn((S, n_trials, n_lat)) for _ in range(2)][1].double()

    # J_00 = Q_0^-1 + K_0 + F' Q^-1 F and J_01 = -F' Q^-1, so E[z_0 | z_1, y] = J_00^-1 (k_0 + F' Q^-1 z_1)
    F, K, k, Q_diag, Q_0_diag = (x.double() for x in (F, K, k, Q_diag, Q_0_diag))
    FtQi = F.T / Q_diag
    P_c_ref = torch.linalg.inv(torch.diag(1 / Q_0_diag) + K[:, 0] + FtQi @ F)
    noise = z_s[:, :, 0] - (P_c_ref @ (k[:, 0] + z_s[:, :, 1] @ FtQi.T)[..., None])[..., 0]
    # noise = w_0 L' per trial with L the factor used; least squares over the S >= n_lat draws recovers L'
    L_t = torch.linalg.lstsq(w_0.transpose(0, 1), noise.transpose(0, 1)).solution
    err = torch.linalg.matrix_norm(L_t.mT @ L_t - P_c_ref) / torch.linalg.matrix_norm(P_c_ref)
    assert err.median() < 0.03, err.median()


def test_sampler_float32_large_Q_finite():
    # two scalar bins, F = 0, P_f = 1 and Q = 2e38 in float32: the filter's covariances are finite, and so must
    # the draws be (Q_e + Q_e' overflows; the code keeps entries equal to their transpose). With initial variance
    # 2e38 as well, P_c = P_f[0] is about 2e38 too, so P_c + P_c' overflows
    k, K, F = torch.zeros(1, 2, 1), torch.tensor([0.0, 1.0]).reshape(1, 2, 1, 1), torch.zeros(1, 1)
    for Q_0 in 1.0, 2e38:
        m_f, P_f, m_p, P_p = kalman_information_filter(k, K, F, torch.tensor([2e38]), torch.zeros(1),
                                                       torch.tensor([Q_0]))
        assert torch.isfinite(P_f).all() and P_f[0, 1, 0, 0] == 1 and torch.isfinite(P_p).all()
        torch.manual_seed(SEED)
        z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=4)[-1]
        assert torch.isfinite(z_s).all(), Q_0


def test_sampler_float32_tiny_conditional_variance():
    # two scalar bins, no observations, F = 4096, initial variance 2^-126 and Q = 2^-125 in float32 (all normal
    # numbers): P_f[0] = 2^-126, P_p[1] = 2^-102 (1 + 2^-23), and the conditional variance of z_0 given z_1 is
    # about 2^-149, the smallest subnormal. 0.5 P_c + 0.5 P_c' rounds it to 0 and the factorization raises (the
    # code keeps entries equal to their transpose); the draws must be finite
    k, K, F = torch.zeros(1, 2, 1), torch.zeros(1, 2, 1, 1), torch.tensor([[4096.0]])
    m_f, P_f, m_p, P_p = kalman_information_filter(k, K, F, torch.tensor([2.0 ** -125]), torch.zeros(1),
                                                   torch.tensor([2.0 ** -126]))
    assert P_f[0, 0, 0, 0] == 2.0 ** -126 and P_p[0, 1, 0, 0] == 2.0 ** -102 * (1 + 2.0 ** -23)
    torch.manual_seed(SEED)
    z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=4)[-1]
    assert torch.isfinite(z_s).all()


def test_sampler_float32_large_off_diagonal_finite():
    # hand-built float32 moments with F = 0 and a correlated P_f[0] whose off-diagonal pair, 2e38 and 1.9e38
    # (unequal, as rounding leaves computed covariances), exceeds half the float32 maximum: P_c = P_f[0], so the
    # pair must be averaged without adding the two entries first
    P_f = torch.stack([torch.tensor([[3e38, 2e38], [1.9e38, 3e38]]), torch.eye(2)])[None]
    P_p, m = torch.eye(2).expand(1, 2, 2, 2), torch.zeros(1, 2, 2)
    torch.manual_seed(SEED)
    z_s = rts_smoother(m, P_p, m, P_f, torch.zeros(2, 2), n_samples=4)[-1]
    assert torch.isfinite(z_s).all()


def test_sampler_float32_ill_conditioned_2d():
    # Codex 192136, float32: two bins, Q_0 = I, no information vector, F = [[0.7, 0.3], [0.5, 0.8]],
    # Q = diag(2^-20, 0.35), K_0 = 100 v v' with v = (12, 5) and K_1 = I; alone and batched with a well-conditioned
    # trial (K_0 = I). Cov(z_0 | z_1, y) has eigenvalues 1.6e-6 and 0.29. The computed P_c factorizes when its
    # off-diagonal pair is averaged (smallest eigenvalue 1.57e-6) but not when the lower entry is copied (-2.4e-6).
    # Read back from the draws as in the small-Q test, P_c must be within 10% of the float64 reference P_ref in
    # P_ref's own metric: the largest |eigenvalue of P_ref^-1 P_c - 1| is 0.026 alone, 0.015 and 0.004 batched
    v = torch.tensor([12.0, 5.0], dtype=F64)
    F, Q_diag = torch.tensor([[0.7, 0.3], [0.5, 0.8]]), torch.tensor([2.0 ** -20, 0.35])
    K_bad = torch.stack([100 * torch.outer(v, v), torch.eye(2, dtype=F64)]).float()
    for K in K_bad[None], torch.stack([K_bad, torch.eye(2).expand(2, 2, 2)]):
        n_trials, S = K.shape[0], 16
        m_f, P_f, m_p, P_p = kalman_information_filter(torch.zeros(n_trials, 2, 2), K, F, Q_diag, torch.zeros(2),
                                                       torch.ones(2))
        torch.manual_seed(SEED)
        z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=S)[-1].double()
        assert torch.isfinite(z_s).all()
        torch.manual_seed(SEED)
        w_0 = [torch.randn((S, n_trials, 2)) for _ in range(2)][1].double()
        # J_00 = Q_0^-1 + K_0 + F' Q^-1 F with Q_0 = I, and E[z_0 | z_1, y] = J_00^-1 F' Q^-1 z_1
        FtQi = F.double().T / Q_diag.double()
        P_ref = torch.linalg.inv(torch.eye(2, dtype=F64) + K[:, 0].double() + FtQi @ F.double())
        noise = z_s[:, :, 0] - (P_ref @ (z_s[:, :, 1] @ FtQi.T)[..., None])[..., 0]
        L_t = torch.linalg.lstsq(w_0.transpose(0, 1), noise.transpose(0, 1)).solution
        L_ref = torch.linalg.cholesky(P_ref)
        W = torch.linalg.solve_triangular(L_ref, torch.linalg.solve_triangular(L_ref, L_t.mT @ L_t, upper=False).mT,
                                          upper=False)
        assert (torch.linalg.eigvalsh(W) - 1).abs().max() < 0.1, n_trials


def test_sampler_float32_subnormal_equal_pair():
    # Codex 195147, float32: two bins, no observations, Q_0 = Q = 2^-126 I, F = 1280 [[0, 1], [1, 3]]; one and two
    # trials. In units of 2^-149 the computed P_c is [[51, -15], [-15, 5]] (determinant 30), already symmetric.
    # Halving and adding the equal pair gives -16 (determinant -1) and the factorization raises; the code keeps
    # entries equal to their transpose, and the draws must be finite
    F = 1280 * torch.tensor([[0.0, 1.0], [1.0, 3.0]])
    for n_trials in 1, 2:
        k, K, var = torch.zeros(n_trials, 2, 2), torch.zeros(n_trials, 2, 2, 2), torch.full((2,), 2.0 ** -126)
        m_f, P_f, m_p, P_p = kalman_information_filter(k, K, F, var, torch.zeros(2), var)
        torch.manual_seed(SEED)
        z_s = rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=4)[-1]
        assert torch.isfinite(z_s).all(), n_trials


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
    # the encoder and the dynamics are trained through the smoother's samples and its KL term; every gradient
    # that exists (the likelihood's log_R and readout included) is finite
    for name, p in [*model.local_encoder.named_parameters(), *model.dynamics_mod.named_parameters()]:
        assert p.grad is not None, name
    for name, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), name
