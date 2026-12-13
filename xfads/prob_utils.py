import math
import torch

from scipy.linalg import solve_discrete_lyapunov
from torch.nn.functional import poisson_nll_loss
from xfads.linalg_utils import bip, bop, bmv, bqp, chol_bmv_solve


def estimate_poisson_rate_bias(y, time_delta):
    """Per neuron (the last axis), log(mean count / time_delta) over its observed entries: NaN marks a missing
    entry and is skipped, and a DataLoader's batches weigh by their observed entries (#44). A DataLoader may yield
    tensors or tuples whose first element is y. A neuron with no observed entry, no neurons, or no data at all
    raises ValueError. The result has y's floating dtype for a tensor, and the default dtype for a DataLoader, as
    before; it is computed in at least float32 and that dtype."""
    if isinstance(y, torch.Tensor):
        batches = [y]
        dtype = y.dtype if y.is_floating_point() else torch.get_default_dtype()
    elif isinstance(y, torch.utils.data.DataLoader):
        batches = (y_mb if isinstance(y_mb, torch.Tensor) else y_mb[0] for y_mb in y)
        dtype = torch.get_default_dtype()
    else:
        raise TypeError('pass in tensor or dataloader')

    total = n_obs = None
    for y_b in batches:
        if y_b.dim() == 0 or y_b.shape[-1] == 0:
            raise ValueError('no neurons')
        y_b = y_b if y_b.dim() > 1 else y_b[None]
        dims = tuple(range(y_b.dim() - 1))
        # float16 sums overflow at 65504, and 1e-12 below is 0 in float16 (a silent neuron would get -inf)
        acc = torch.promote_types(torch.promote_types(y_b.dtype, torch.float32), dtype)
        # nansum reduces y in its own layout, as torch.mean did, so a NaN-free tensor gives the old value bit for
        # bit; a reshaped or masked copy can be laid out densely and summed in another order (a slice y[::2])
        t_b, n_b = torch.nansum(y_b, dim=dims, dtype=acc), (~y_b.isnan()).sum(dim=dims)
        total, n_obs = (t_b, n_b) if total is None else (total + t_b, n_obs + n_b)
    if total is None:
        raise ValueError('no data')

    if (n_obs == 0).any():
        raise ValueError(f'no observed entry for neurons {torch.nonzero(n_obs == 0).flatten().tolist()}')

    return torch.log(total / n_obs / time_delta + 1e-12).to(dtype)


def bits_per_spike(preds, targets):
    # source: https://github.com/arsedler9/lfads-torch

    """
    Computes BPS for n_samples x n_timesteps x n_neurons arrays.
    Preds are logrates and targets are binned spike counts.
    Observation-only log-factorial terms cancel between model and null
    likelihoods on the same counts, so neither computation includes them.
    Missing counts (NaN) add no term to either likelihood or to the spike
    count, and each neuron's null rate is its mean over observed bins.
    """
    obs = ~targets.isnan()
    targets = torch.where(obs, targets, 0.)
    null_rates = targets.sum(dim=(0, 1), keepdim=True) / obs.sum(dim=(0, 1), keepdim=True)
    # rates are replaced at missing entries before any arithmetic, so an overflow there cannot turn
    # into NaN (inf * 0); this also covers the 0 / 0 null rate of a neuron that is never observed
    nll_model = poisson_nll_loss(torch.where(obs, preds, 0.), targets, full=False, reduction="none")
    nll_null = poisson_nll_loss(
        torch.where(obs, null_rates, 0.),
        targets,
        log_input=False,
        full=False,
        reduction="none",
    )
    return ((nll_null * obs).sum() - (nll_model * obs).sum()) / targets.sum() / math.log(2)


def rts_smoother(m_p, P_p, m_f, P_f, F, n_samples=None):
    device = m_p.device
    n_trials, n_time_bins, n_latents = m_p.shape

    m_s = [None] * n_time_bins
    P_s = [None] * n_time_bins
    P_tp1_t_s = [None] * (n_time_bins - 1)

    m_s[-1] = m_f[:, -1]
    P_s[-1] = P_f[:, -1]

    if n_samples:
        z_s = [None] * n_time_bins
        w_T = torch.randn((n_samples, n_trials, n_latents), device=m_p.device, dtype=m_p.dtype)
        z_s[-1] = m_s[-1] + bmv(torch.linalg.cholesky(P_s[-1]), w_T)

    for t in range(n_time_bins - 2, -1, -1):
        P_p_chol = torch.linalg.cholesky(P_p[:, t+1])
        G = P_f[:, t] @ torch.cholesky_solve(F, P_p_chol).mT

        m_s[t] = m_f[:, t] + bmv(G, m_s[t+1] - m_p[:, t+1])
        P_s[t] = P_f[:, t] + G @ (P_s[t+1] - P_p[:, t+1]) @ G.mT
        # lag-one covariance Cov(z_{t+1}, z_t | y_{1:T}) = P_s[t+1] G', the transpose of
        # Cov(z_t, z_{t+1} | y_{1:T}) = G P_s[t+1]; em_update_batch adds the outer product of the means
        P_tp1_t_s[t] = P_s[t+1] @ G.mT

        if n_samples:
            # backward draw from p(z_t | z_{t+1}, y_{1:T}) = p(z_t | z_{t+1}, y_{1:t}): mean
            # m_f + G (z_{t+1} - m_p[t+1]) (the supplied prediction, as in m_s), covariance
            # P_c = P_f - G P_p G' = (P_f^-1 + F' Q^-1 F)^-1, the conditional (the marginal P_s[t] equals it
            # only when F = 0). P_c is computed in Joseph form with Q recovered from the inputs,
            # Q_e = P_p[t+1] - F P_f F':
            #   P_c = (I - G F) P_f (I - G F)' + G Q_e G'.
            # For the exact gain G P_p = P_f F', so G F P_f = P_f F' G' = G P_p G' and the expansion
            # P_f - G F P_f - P_f F' G' + G (F P_f F' + Q_e) G' equals P_f - G P_p G'. When Q is small next to
            # F P_f F' (the term the filter adds it to), z_{t+1} can nearly fix z_t: when F is invertible,
            # P_c <= F^-1 Q F^-T, so |P_c| <= |Q| / sigma_min(F)^2 (spectral norm). When F is singular there is
            # no such bound: along its null space z_{t+1} informs z_t only through the correlations in P_f, so
            # P_c can stay of the order of P_f (F = diag(1, 0), P_f = I, Q = q I: P_c = diag(q / (1 + q), 1)).
            # Where P_c is small next to P_f, the subtraction cancels. The Joseph form does not: its terms are
            # positive semidefinite when Q is, and an error E in G changes it by E P_p E' only (no first-order
            # term). Its float32 limits: P_p holds each entry of Q only to about eps times the matching entry of
            # F P_f F', so the relative error of P_c still grows as eps |F P_f F'| / |Q|. The subtraction in Q_e
            # is exact (Sterbenz) on a diagonal entry with Q_ii <= (F P_f F')_ii, whose positive operands are then
            # within a factor of 2, and on an entry where Q is 0, whose operands are equal; that is every
            # off-diagonal entry for the diagonal Q of kalman_information_filter. Elsewhere, signed off-diagonal
            # entries of a full Q included, it can add one rounding, at most eps/2 relative to the entry (scalar
            # F = 1, P_f = 0.38, Q = 1.8: -8.9e-8 from the addition, -3.0e-8 from the subtraction). When Q is
            # tiny, rounding can make Q_e indefinite (F = P_f = I_2, Q with diagonal 2^-25 and off-diagonal
            # 2^-26). An entry of Q below about eps times the matching entry of F P_f F' keeps at most a rounded
            # remnant in P_p and is often lost outright, depending on where the addition rounds, while the
            # others survive (P_f = I, F = diag(1, 2^-10), Q = 2^-30 I: Q_e = diag(0, 2^-30)); scalar
            # F = 16, P_f = 1, Q = 120 eps loses all of it (P_p rounds to 256). The factorization then raises, as
            # for the indefinite Q_e and for F = 16, or succeeds with a badly wrong variance (scalar F = 0.99,
            # P_f = 1, Q = 2^-30: Q_e = 0 and P_c = 3.2e-14, against 9.5e-10).
            # On float32 kalman_information_filter output (D = 3, F with Gaussian entries of variance 1/3, so
            # |F P_f F'| is of the order of |P_f|; 2000 trials per ratio) the median relative error was 1.1%,
            # 0.27% and 0.0038% at |Q| about 3.5, 13 and 1300 eps |P_f| (subtraction: 7.2%, 2.3%, 0.024%),
            # and the factorization failed for 1 trial in 2000 at 3.5 eps and for none from 13 eps up
            # (subtraction: 22% and 3.8%); these describe the measured systems, not a general threshold.
            # Q_e and P_c are made symmetric by keeping every entry that equals its transpose (the diagonal
            # included) and averaging the pairs that differ as 0.5 X + 0.5 X'. In float32, 0.5 (X + X') overflows
            # at Q = 2e38, and halving can round: a variance of 2^-149 becomes 0, and an equal pair of
            # -15 * 2^-149 becomes -16 * 2^-149, which made a positive definite P_c indefinite (two bins,
            # Q_0 = Q = 2^-126 I, F = 1280 [[0, 1], [1, 3]]). Averaging a pair that differs keeps both computed
            # entries; copying the lower one instead made P_c indefinite in a 2-D float32 case where the average
            # factorizes (smallest eigenvalue -2.4e-6 against 1.57e-6, exact 1.60e-6). The limit: halving an
            # entry below about 2^-125 in magnitude can round, so in the subnormal range a differing pair's
            # average can round and the factorization can fail; outside it (all entries and their halves normal)
            # the averaging is exact arithmetic up to the one rounding of the sum
            I_GF = torch.eye(n_latents, device=device, dtype=P_f.dtype) - G @ F
            Q_e = P_p[:, t+1] - F @ P_f[:, t] @ F.mT
            Q_e = torch.where(Q_e == Q_e.mT, Q_e, 0.5 * Q_e + 0.5 * Q_e.mT)
            P_c = I_GF @ P_f[:, t] @ I_GF.mT + G @ Q_e @ G.mT
            P_c_chol = torch.linalg.cholesky(torch.where(P_c == P_c.mT, P_c, 0.5 * P_c + 0.5 * P_c.mT))
            w_t = torch.randn((n_samples, n_trials, n_latents), device=m_p.device, dtype=m_p.dtype)
            z_s[t] = m_f[:, t] + bmv(G, z_s[t+1] - m_p[:, t+1]) + bmv(P_c_chol, w_t)

    m_s = torch.stack(m_s, dim=1)
    P_s = torch.stack(P_s, dim=1)
    P_tp1_t_s = torch.stack(P_tp1_t_s, dim=1)

    if n_samples:
        z_s = torch.stack(z_s, dim=-2)
        return m_s, P_s, P_tp1_t_s, z_s

    return m_s, P_s, P_tp1_t_s


def kalman_information_filter(k, K, F, Q_diag, m_0, Q_0_diag):
    device = k.device
    n_trials, n_time_bins, n_latents = k.shape

    Q_0 = torch.diag(Q_0_diag)
    Q = torch.diag(Q_diag)

    m_p = []
    m_f = []
    P_f = []
    P_p = []

    for t in range(n_time_bins):
        if t == 0:
            m_p.append(m_0 * torch.ones([n_trials, n_latents], device=device))
            P_p.append(Q_0 * torch.ones([n_trials, n_latents, n_latents], device=device))
        else:
            m_p.append(bmv(F, m_f[t-1]))
            P_p.append(F @ P_f[t-1] @ F.T + Q)

        P_p_chol = torch.linalg.cholesky(P_p[t])
        h_p = torch.cholesky_solve(m_p[t].unsqueeze(-1), P_p_chol).squeeze(-1)
        h_f_t = h_p + k[:, t]
        J_f_t = torch.cholesky_inverse(P_p_chol) + K[:, t]
        J_f_t_chol = torch.linalg.cholesky(J_f_t)
        m_f_t = torch.cholesky_solve(h_f_t.unsqueeze(-1), J_f_t_chol).squeeze(-1)
        P_f_t = torch.cholesky_inverse(J_f_t_chol)

        m_f.append(m_f_t)
        P_f.append(P_f_t)

    m_f = torch.stack(m_f, dim=1)
    P_f = torch.stack(P_f, dim=1)
    m_p = torch.stack(m_p, dim=1)
    P_p = torch.stack(P_p, dim=1)

    return m_f, P_f, m_p, P_p


def align_latent_variables(z_1, z_2):
    # Align z_2 onto z_1 by regressing z_1 on z_2. A linear latent model is
    # identifiable only up to an invertible linear map, so we undo that
    # ambiguity (rotation, scale, reflection) with a least-squares fit.
    #
    # lstsq(z_2, z_1) returns W minimizing || z_2 @ W - z_1 ||, so the aligned
    # estimate is z_2 @ W. Per time point z_2 is a row vector v, and
    # v @ W == W^T @ v (as a column vector), so applying the map with bmv (which
    # left-multiplies) needs W^T. Using W directly would apply the transpose map:
    # harmless for a pure reflection/scaling (W diagonal, W == W^T) but wrong
    # whenever the fit is a genuine rotation (off-diagonal W), where it applies
    # the inverse rotation.
    #
    # We return W^T (the bmv-ready map) so a caller can align other latents the
    # same way, e.g. bmv(rot, z_samples); returning the raw lstsq solution would
    # make those bmv calls apply the transpose (buggy) map.

    B, T, L = z_1.shape
    z_1_reshaped = z_1.reshape(B * T, L)
    z_2_reshaped = z_2.reshape(B * T, L)
    lstsq_sol = torch.linalg.lstsq(z_2_reshaped, z_1_reshaped)
    rot = lstsq_sol.solution.mT
    z_2_rot = bmv(rot, z_2)

    return rot, z_2_rot


def construct_hankel(y_batch, m, k):
    """
    Constructs the sample covariance-based Hankel matrix H0 ∈ ℝ^{mp × kp}
    from a multivariate time series y ∈ ℝ^{T × p}, using PyTorch tensors.

    Parameters
    ----------
    y : torch.Tensor of shape (T, p)
        Observed time series.
    m : int
        Number of block rows (time lags).
    k : int
        Number of block columns (time lags).

    Returns
    -------
    H0 : torch.Tensor of shape (m*p, k*p)
        Sample block Hankel matrix constructed from empirical autocovariances.
    """
    y = y_batch.reshape(-1, y_batch.shape[-1])
    T, p = y.shape
    device = y.device
    max_lag = m + k

    # Estimate autocovariances Γₗ = E[y_{t+ℓ} y_tᵀ]
    Gamma = []
    for lag in range(max_lag):
        valid = T - lag
        y_t = y[lag:]         # shape: (T - lag, p)
        y_0 = y[:valid]       # shape: (T - lag, p)
        G = (y_t.T @ y_0) / valid  # shape: (p, p)
        Gamma.append(G)

    # Construct block Hankel matrix H0
    H0 = torch.zeros((m * p, k * p), device=device, dtype=y.dtype)
    for i in range(m):
        for j in range(k):
            G = Gamma[i + j + 1]  # Skip Γ₀, start from Γ₁
            H0[i*p:(i+1)*p, j*p:(j+1)*p] = G

    return H0


def get_kalman_ho_estimates(H, Gamma_0, n_neurons, n_latents):
    """
    Kalman-Ho estimation of LDS parameters, including Q and R.

    Inputs:
        H: Hankel matrix (torch.Tensor)
        Gamma_0: empirical autocovariance at lag 0 (torch.Tensor)
        n_neurons: number of observed variables
        n_latents: desired number of latent states

    Returns:
        A_hat, B_hat, C_hat, Q_hat, R_hat
    """
    U, S, VmT = torch.linalg.svd(H)

    S = S[:n_latents]
    U = U[:, :n_latents]
    VmT = VmT[:n_latents]

    obs_matrix = U * S.sqrt()
    ctr_matrix = VmT.T * S.sqrt()

    C_hat = obs_matrix[:n_neurons, :]
    B_hat = ctr_matrix[:n_latents, :]  # B_hat ≈ B, not P_inf

    # Estimate A using shift-invariance of the observability matrix.
    # obs_matrix_top drops the last block row, obs_matrix_bot the first, so
    # obs_matrix_bot = obs_matrix_top @ A. Solve this least-squares system for A
    # (solving the reverse yields A^{-1}: reciprocal eigenvalues / reversed rotation).
    obs_matrix_top = obs_matrix[:-n_neurons, :]
    obs_matrix_bot = obs_matrix[n_neurons:, :]
    A_hat = torch.linalg.lstsq(obs_matrix_top, obs_matrix_bot).solution

    # Estimate Q from B: Q_hat = B B^T
    Q_hat = B_hat @ B_hat.T
    Q_hat = 0.5 * (Q_hat + Q_hat.T)  # Symmetrize

    # Solve discrete-time Lyapunov equation: P = A P Aᵀ + Q
    # Convert to numpy for scipy
    A_np = A_hat.detach().cpu().numpy()
    Q_np = Q_hat.detach().cpu().numpy()
    P_inf_np = solve_discrete_lyapunov(A_np, Q_np)
    P_inf = torch.from_numpy(P_inf_np).to(H.device, dtype=H.dtype)

    # Estimate R using: Gamma_0 = C P_inf Cᵀ + R ⇒ R = Gamma_0 - C P_inf Cᵀ
    R_hat = Gamma_0 - C_hat @ P_inf @ C_hat.T
    R_hat = 0.5 * (R_hat + R_hat.T)  # Symmetrize

    return A_hat, B_hat, C_hat, Q_hat, R_hat


def compute_gamma_0(Y):
    """
    Computes empirical output autocovariance at lag 0:
    Γ₀ = E[y_t y_tᵀ] from observations shaped (T × trials, n_neurons)

    Args:
        Y (torch.Tensor): Observations of shape (T * trials, n_neurons)

    Returns:
        Gamma_0 (torch.Tensor): (n_neurons, n_neurons)
    """
    # Center data
    Y_centered = Y - Y.mean(dim=0, keepdim=True)  # mean over time
    # Compute sample covariance
    Gamma_0 = (Y_centered.T @ Y_centered) / Y.shape[0]  # (n_neurons, n_neurons)
    return Gamma_0


def em_update_batch(m, P, P_lag, y):
    """
    EM update for A, C, Q, R from batched smoothed statistics.

    The M-step of z_t = A z_{t-1} + w_t, w_t ~ N(0, Q), y_t = C z_t + v_t, v_t ~ N(0, R). With the
    posterior moments E[z_t z_s'] = Cov(z_t, z_s | y) + E[z_t] E[z_s]' and the sums, over trials and
    over t = 2..T,
        S00 = sum E[z_{t-1} z_{t-1}'],  S11 = sum E[z_t z_t'],  S10 = sum E[z_t z_{t-1}'],
    and, over trials and over t = 1..T,
        Szz = sum E[z_t z_t'],  Syz = sum y_t E[z_t]',  Syy = sum y_t y_t',
    it returns
        A = S10 S00^-1
        C = Syz Szz^-1
        Q = (S11 - A S10' - S10 A' + A S00 A') / (B (T-1))
        R = (Syy - C Syz' - Syz C' + C Szz C') / (B T)

    Parameters
    ----------
    m : (B, T, n)
        Smoothed means of latent states
    P : (B, T, n, n)
        Smoothed covariances of latent states
    P_lag : (B, T-1, n, n)
        Smoothed lag-one covariances, P_lag[:, t] = Cov(z_{t+1}, z_t | y) as rts_smoother returns them
    y : (B, T, p)
        Observed outputs

    Returns
    -------
    A_hat : (n, n)
    C_hat : (p, n)
    Q_hat : (n, n)
    R_hat : (p, p)
    """
    B, T, n = m.shape
    p = y.shape[-1]

    # Expected covariances
    Ezzt = P + torch.einsum('btn,btm->btnm', m, m)
    Ezztm1 = P_lag + torch.einsum('btn,btm->btnm', m[:, 1:], m[:, :-1])

    # --- A update ---
    K0 = Ezzt[:, :-1].sum(dim=(0, 1))         # (n, n)
    K1 = Ezztm1.sum(dim=(0, 1))               # (n, n)
    A_hat = K1 @ torch.linalg.inv(K0)

    # --- C update ---
    S_yz = torch.einsum('btp,btn->pn', y, m)  # (p, n)
    K0_full = Ezzt.sum(dim=(0, 1))            # (n, n)
    C_hat = S_yz @ torch.linalg.inv(K0_full)

    # --- Q update ---
    E_ztzt = Ezzt[:, 1:]              # (B, T-1, n, n)
    E_ztztm1 = Ezztm1                 # (B, T-1, n, n)
    E_ztm1ztm1 = Ezzt[:, :-1]         # (B, T-1, n, n)

    term1 = E_ztzt.sum(dim=(0, 1))
    term2 = A_hat @ E_ztztm1.sum(dim=(0, 1)).T    # A S10', with S10 = sum E[z_t z_{t-1}']
    term3 = term2.T
    term4 = A_hat @ E_ztm1ztm1.sum(dim=(0, 1)) @ A_hat.T

    Q_hat = (term1 - term2 - term3 + term4) / ((T - 1) * B)

    # --- R update ---
    # E[yt yt^T]
    E_yyT = torch.einsum('btp,btq->pq', y, y)                   # (p, p)
    # E[zt zt^T]
    E_zzT = Ezzt.sum(dim=(0, 1))                                # (n, n)

    R_hat = (
        E_yyT
        - C_hat @ S_yz.T
        - S_yz @ C_hat.T
        + C_hat @ E_zzT @ C_hat.T
    ) / (T * B)

    return A_hat, C_hat, Q_hat, R_hat



def determine_order(singular_values, threshold=1e-10):
    normalized_sv = singular_values / singular_values[0]
    n = (normalized_sv > threshold).sum()
    return n


def kl_diagonal_gaussian_canon(m_f, P_f_diag, m_p, P_p_diag):
    kl = 0.5 * torch.log(P_p_diag / P_f_diag) + 0.5 * (P_f_diag + (m_f - m_p) ** 2) / P_p_diag - 0.5
    kl = kl.sum(dim=-1)
    return kl


def linear_gaussian_ell(y, C, b, R_diag, m, P):
    R_inv_diag = 1 / R_diag
    diff = y - bmv(C, m) - b

    qp = bip(diff, R_inv_diag * diff)
    logdet = torch.sum(torch.log(R_diag))
    tr = torch.einsum('...ii -> ...', (C.mT * R_inv_diag) @ C @ P)
    const = y.shape[-1] * math.log(2 * math.pi)

    ell = -0.5 * (qp + tr + logdet + const)

    return ell


def kl_dense_gaussian_full_rank(m_f, P_f_chol, m_p, P_p_chol):
    tr = torch.einsum('...ii -> ...', torch.cholesky_solve(P_f_chol @ P_f_chol.mT, P_p_chol))
    logdet1 = 2 * torch.sum(torch.log(torch.diagonal(P_f_chol, dim1=-2, dim2=-1)), dim=-1)
    logdet2 = 2 * torch.sum(torch.log(torch.diagonal(P_p_chol, dim1=-2, dim2=-1)), dim=-1)
    qp = bip(m_f - m_p, chol_bmv_solve(P_p_chol, m_f - m_p))
    kl = 0.5 * (tr + qp + logdet2 - logdet1 - m_f.shape[-1])

    return kl
