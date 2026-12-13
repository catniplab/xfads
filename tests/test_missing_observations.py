"""Missing observations marked as NaN (#37, #44): padding, dropped bins, absent neurons."""
import math

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from xfads.prob_utils import estimate_poisson_rate_bias
from xfads.ssm_modules.prebuilt_models import (create_xfads_poisson_log_link, create_xfads_poisson_log_link_w_input,
                                               create_xfads_bernoulli_log_link_w_input)
from xfads.ssm_modules.likelihoods import GaussianLikelihood, BernoulliLikelihood

SEED = 20261109
N, S = 6, 5  # neurons, samples
NAN = float('nan')
CFG = OmegaConf.create(dict(n_latents=4, n_latents_read=3, rank_local=2, rank_backward=1,
                            n_hidden_dynamics=8, n_hidden_local=8, n_hidden_backward=8,
                            bin_sz=0.02, device='cpu', p_local_dropout=0.0))


def make_model(model_type='n', **overrides):
    torch.manual_seed(SEED)
    return create_xfads_poisson_log_link(OmegaConf.merge(CFG, overrides), N, None, model_type=model_type)


def counts(n_trials, n_bins):
    return torch.poisson(torch.full((n_trials, n_bins, N), 2.0), generator=torch.Generator().manual_seed(SEED))


def seeded(fn, *args, **kwargs):
    torch.manual_seed(SEED)
    with torch.no_grad():
        return fn(*args, **kwargs)


@pytest.fixture
def no_dropout_draws(monkeypatch):
    # With p_mask_* = 0 the coordinated-dropout masks are all ones, but drawing them still
    # consumes RNG in proportion to n_time_bins. Skip the draw so that a padded and an
    # unpadded run share one RNG stream and the filter's samples align bin by bin.
    monkeypatch.setattr(torch, 'bernoulli', torch.ones_like)


@pytest.mark.parametrize('obs_input', [False, True])
def test_trailing_padding_matches_unpadded(no_dropout_draws, obs_input):
    T_i, T = 7, 11
    y = counts(1, T_i)
    y_pad = torch.cat([y, torch.full((1, T - T_i, N), NAN)], dim=1)
    pad_kl = torch.zeros(1, T - T_i)

    # model types share the encoders and the likelihood, where missing entries are handled
    for model_type in ('n', 'c'):
        ssm = make_model(model_type, obs_input=obs_input)

        # smoother: ELBO and posterior over the real bins; padded bins add nothing
        loss, z_s, stats = seeded(ssm, y, S)
        loss_p, z_s_p, stats_p = seeded(ssm, y_pad, S)
        torch.testing.assert_close(loss_p, loss)
        torch.testing.assert_close(z_s_p[:, :, :T_i], z_s)
        torch.testing.assert_close(stats_p['m_f'][:, :T_i], stats['m_f'])
        torch.testing.assert_close(stats_p['kl'][:, T_i:], pad_kl, rtol=0, atol=1e-6)

        # causal filter
        _, stats = seeded(ssm.fast_filter_1_to_T, y, S, get_kl=True)
        _, stats_p = seeded(ssm.fast_filter_1_to_T, y_pad, S, get_kl=True)
        torch.testing.assert_close(stats_p['m_f'][:, :T_i], stats['m_f'])
        torch.testing.assert_close(stats_p['kl'][:, :T_i], stats['kl'])
        torch.testing.assert_close(stats_p['kl'][:, T_i:], pad_kl, rtol=0, atol=1e-6)

        if model_type == 'c':  # filter-only fitting
            torch.testing.assert_close(seeded(ssm.forward_filter, y_pad, S)[0], seeded(ssm.forward_filter, y, S)[0])


@pytest.mark.parametrize('obs_input', [False, True])
def test_interior_gap_carries_backward_state(obs_input):
    ssm = make_model(obs_input=obs_input)
    T = 12
    y = counts(1, T)
    obs_bin = torch.ones(1, T, dtype=torch.bool)
    obs_bin[:, [0, 1, 5, 6, 7]] = False  # a leading and an interior gap

    # the backward GRU holds its state through missing bins: at observed bins its output
    # equals that of the sequence with the missing bins deleted
    k_y, K_y = seeded(ssm.local_encoder, y)
    k_b, K_b = seeded(ssm.backward_encoder, k_y, K_y, obs_bin)
    k_b_del, K_b_del = seeded(ssm.backward_encoder, k_y[obs_bin][None], K_y[obs_bin][None])
    torch.testing.assert_close(k_b[obs_bin][None], k_b_del)
    torch.testing.assert_close(K_b[obs_bin][None], K_b_del)
    torch.testing.assert_close(k_b[:, 5:8], k_b[:, 4:5].expand(-1, 3, -1))  # carried across the gap

    # the causal filter takes a predict-only step at a missing bin: KL(q_t || p_t) = 0
    y_gap = y.clone()
    y_gap[~obs_bin] = NAN
    _, stats = seeded(ssm.fast_filter_1_to_T, y_gap, S, get_kl=True)
    torch.testing.assert_close(stats['kl'][~obs_bin], torch.zeros(5), rtol=0, atol=1e-6)


def test_missing_neuron_drops_only_its_likelihood_term():
    ssm = make_model()
    y = counts(2, 9).clamp(max=1)  # binary, so the Bernoulli likelihood applies too
    t, n = 4, 2
    y_nan, y_zero = y.clone(), y.clone()
    y_nan[0, t, n], y_zero[0, t, n] = NAN, 0.

    readout = ssm.likelihood_pdf.readout_fn
    for lik in (ssm.likelihood_pdf, GaussianLikelihood(readout, N, torch.ones(N)), BernoulliLikelihood(readout, N)):
        ssm.likelihood_pdf = lik
        # the encoders see the same zero-filled input (obs_input off, the default), so only one likelihood term differs
        loss_nan, z_s, _ = seeded(ssm, y_nan, S)
        loss_zero, z_s_zero, _ = seeded(ssm, y_zero, S)
        assert torch.equal(z_s, z_s_zero)
        ell_tn = lik.get_ell(y_zero, z_s, reduce_neuron_dim=False)[:, 0, t, n].mean()
        torch.testing.assert_close(loss_nan, loss_zero + ell_tn / y.shape[0])


FACTORIES = {  # every model the prebuilt factories make: (build, call)
    'poisson n': (lambda cfg: create_xfads_poisson_log_link(cfg, N, None, model_type='n'),
                  lambda ssm, y, kw: ssm(y, S, **kw)),
    'poisson c': (lambda cfg: create_xfads_poisson_log_link(cfg, N, None, model_type='c'),
                  lambda ssm, y, kw: ssm(y, S, **kw)),
    'poisson input c': (lambda cfg: create_xfads_poisson_log_link_w_input(cfg, N, 2, None, model_type='c'),
                        lambda ssm, y, kw: ssm(y, torch.ones(*y.shape[:2], 2), S, **kw)),
    'bernoulli input c': (lambda cfg: create_xfads_bernoulli_log_link_w_input(cfg, N, 2, None, model_type='c'),
                          lambda ssm, y, kw: ssm(y, torch.ones(*y.shape[:2], 2), S, **kw)),
}


@pytest.mark.parametrize('factory', FACTORIES)
@pytest.mark.parametrize('obs_input', [False, True])
def test_masked_entries_get_zero_gradient(factory, obs_input):
    build, call = FACTORIES[factory]
    torch.manual_seed(SEED)
    ssm = build(OmegaConf.merge(CFG, dict(obs_input=obs_input)))
    enc = ssm.local_encoder
    assert enc.obs_input == obs_input and enc.mlp[0].in_features == (2 if obs_input else 1) * N
    y = counts(3, 10)
    if factory.startswith('bernoulli'):  # binary, before the gradient is enabled
        y = y.clamp(max=1)
    y[0, 3:5] = NAN        # missing bins
    y[0, 7, [1, 4]] = NAN  # absent neurons
    y[1, 6:] = NAN         # trailing padding
    y[2] = NAN             # a trial with no data
    y[:, :, 5] = NAN       # a neuron never recorded, whose predicted rate overflows (exp(200) = inf)
    ssm.likelihood_pdf.readout_fn[-1].bias.data[5] = 200.
    missing = y.isnan()
    y.requires_grad_(True)

    torch.manual_seed(SEED)
    loss, _, _ = call(ssm, y, dict(p_mask_y_in=0.2, p_mask_a=0.3, p_mask_b=0.2, p_mask_apb=0.1))
    loss.backward()

    assert torch.isfinite(loss)
    grads = [p.grad for p in ssm.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # the local encoder is trained: every parameter has a gradient, and its first layer a nonzero one
    assert all(p.grad is not None for p in enc.parameters()) and enc.mlp[0].weight.grad.abs().sum() > 0
    assert (y.grad[missing] == 0).all()


# Recorded at d5ccf5d (main before #37) with the call below, torch 2.15.0 on CPU.
MAIN_LOSS, MAIN_NEXT_DRAW = 526.1984252929688, 1.0095324516296387


def test_fully_observed_matches_main():
    # coordinated dropout and local dropout on, so a change in RNG consumption shows up too
    ssm = make_model(p_local_dropout=0.2)
    y = counts(3, 10)
    torch.manual_seed(SEED)
    loss, _, _ = ssm(y, S, p_mask_y_in=0.2, p_mask_a=0.3, p_mask_b=0.2, p_mask_apb=0.1)
    next_draw = torch.randn(()).item()
    # d5ccf5d's loss included Stirling's log(y!) (Poisson full=True), a constant in every parameter
    # that the likelihood now omits; per trial, the loss sums over bins and neurons
    y_safe = torch.where(y > 1, y, 2.)
    stirling = torch.where(y > 1, y_safe * y_safe.log() - y_safe + 0.5 * (2 * math.pi * y_safe).log(), 0.)
    assert loss.item() == pytest.approx(MAIN_LOSS - stirling.sum((1, 2)).mean().item(), rel=1e-6)
    assert next_draw == MAIN_NEXT_DRAW


def test_obs_input_tells_absent_from_silent():
    T, t, n = 9, 4, 2
    y = counts(1, T)
    y[0, t, [n, n + 1]] = 0.   # two silent neurons
    y_nan, y_zero, y_none = y.clone(), y.clone(), y.clone()
    y_nan[0, t, n], y_none[0, t] = NAN, NAN
    other = torch.arange(T) != t

    for obs_input in (False, True):
        enc = make_model(obs_input=obs_input).local_encoder
        assert enc.mlp[0].in_features == (2 if obs_input else 1) * N
        (k_nan, K_nan), (k_zero, K_zero) = seeded(enc, y_nan), seeded(enc, y_zero)
        # the bin is encoded on its own
        assert torch.equal(k_nan[:, other], k_zero[:, other]) and torch.equal(K_nan[:, other], K_zero[:, other])
        # only the indicators tell an absent neuron from a silent one
        assert torch.equal(k_nan[:, t], k_zero[:, t]) != obs_input
        assert torch.equal(K_nan[:, t], K_zero[:, t]) != obs_input
        # the indicators keep the neuron's identity: two silent neurons, one absent, then the other
        y_a, y_b = y_zero.clone(), y_zero.clone()
        y_a[0, t, n + 1], y_b[0, t, n] = NAN, NAN
        assert torch.equal(seeded(enc, y_a)[0], seeded(enc, y_b)[0]) != obs_input
        # a bin with nothing observed gives no update
        k_none, K_none = seeded(enc, y_none)
        assert (k_none[:, t] == 0).all() and (K_none[:, t] == 0).all()


def test_rate_bias_skips_missing_entries():
    y = counts(5, 8)
    y[0, :3, 1] = NAN
    y[2:, :, 4] = NAN
    y[1, 5] = NAN
    expected = torch.log(torch.nanmean(y, dim=(0, 1)) / CFG.bin_sz + 1e-12)
    bias = estimate_poisson_rate_bias(y, CFG.bin_sz)
    assert torch.isfinite(bias).all()
    torch.testing.assert_close(bias, expected)

    # batches of 2, 2 and 1 trials, each with its own number of observed entries, weigh by that number; a
    # DataLoader may yield tuples (TensorDataset), batches of tensors, or single trials (batch_size=None)
    for loader in (DataLoader(TensorDataset(y), batch_size=2), DataLoader(y, batch_size=2),
                   DataLoader(y, batch_size=None)):
        torch.testing.assert_close(estimate_poisson_rate_bias(loader, CFG.bin_sz), expected)

    with pytest.raises(ValueError, match='no data'):
        estimate_poisson_rate_bias(DataLoader(TensorDataset(y[:1]), batch_size=2, drop_last=True), CFG.bin_sz)
    for no_neurons in (torch.empty(2, 3, 0), torch.tensor(2.)):
        with pytest.raises(ValueError, match='no neurons'):
            estimate_poisson_rate_bias(no_neurons, CFG.bin_sz)
    y[:, :, 3] = NAN  # a neuron never observed has no rate to estimate
    with pytest.raises(ValueError, match=r'\[3\]'):
        estimate_poisson_rate_bias(y, CFG.bin_sz)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_rate_bias_without_missing_entries(dtype):
    y = counts(5, 8).to(dtype)
    # a tensor: the earlier formula, bit for bit, in y's dtype (on CPU; CUDA's mean multiplies by a rounded
    # reciprocal)
    bias = estimate_poisson_rate_bias(y, CFG.bin_sz)
    assert torch.equal(bias, torch.log(torch.mean(y, dim=[0, 1]) / CFG.bin_sz + 1e-12))
    # a DataLoader: the default dtype, as before (a float64 bias breaks a float32 readout), and the exact
    # count-weighted mean, which can differ in the last bit from the earlier mean of batch means even when the
    # batches are equal
    bias = estimate_poisson_rate_bias(DataLoader(TensorDataset(y), batch_size=2), CFG.bin_sz)
    assert bias.dtype == torch.get_default_dtype()
    torch.testing.assert_close(bias, torch.log(y.double().mean((0, 1)).float() / CFG.bin_sz + 1e-12))


def test_rate_bias_non_contiguous():
    # a strided y is summed in its own layout, as torch.mean did; a reshaped copy (transposed y) or a masked copy
    # (y[::2]) is laid out densely and summed in another order, which changes the last bit here (Codex's examples)
    torch.manual_seed(20261203)
    y = torch.randint(1, 10, (1024, 8193, 2)).float()
    for view in (y.transpose(0, 1), y[::2]):
        assert torch.equal(estimate_poisson_rate_bias(view, 1.), torch.log(torch.mean(view, dim=[0, 1]) + 1e-12))


def test_rate_bias_float16():
    y = torch.full((128, 256, 2), 2., dtype=torch.float16)  # the count sum, 65536, is beyond float16's 65504
    y[:, :, 1] = 0.
    y[0, 0, 1] = NAN                                         # a silent neuron, partly observed
    bias = estimate_poisson_rate_bias(y, 1.)
    assert bias.dtype == torch.float16
    assert torch.equal(bias, torch.log(torch.tensor([2., 1e-12])).half())   # finite: the log is taken in float32


def test_rate_bias_in_the_default_dtype():
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:   # integer counts from a DataLoader are averaged in the result's dtype, float64 here
        bias = estimate_poisson_rate_bias(DataLoader(torch.tensor([[[0], [0], [1]]]), batch_size=1), 1.)
        assert bias.dtype == torch.float64 and bias.item() == math.log(1 / 3 + 1e-12)
    finally:
        torch.set_default_dtype(default)


def test_bernoulli_factory_without_dataloader():
    torch.manual_seed(SEED)
    ssm = create_xfads_bernoulli_log_link_w_input(CFG, N, 2, None, model_type='c')
    assert torch.isfinite(ssm.likelihood_pdf.readout_fn[-1].bias).all()


# Recorded at 800f63e (main before #44) with the calls below, torch 2.15.0 on CPU, one seed for the whole test, so
# a change in construction's RNG draws shows too: the state_dict's names and shapes (checkpoints load strictly),
# the sum of its initial values, a loss on counts with missing entries, and the next draw. The readout bias comes
# from a tensor, where the estimate is unchanged bit for bit; from a DataLoader it is now the exact count-weighted
# mean (test_rate_bias_without_missing_entries).
MAIN_STATE = [
    ('nl_filter.dynamics_mod.log_Q', (4,)),
    ('nl_filter.dynamics_mod.mean_fn.gru_cell.weight_ih', (24, 0)),
    ('nl_filter.dynamics_mod.mean_fn.gru_cell.weight_hh', (24, 8)),
    ('nl_filter.dynamics_mod.mean_fn.gru_cell.bias_ih', (24,)),
    ('nl_filter.dynamics_mod.mean_fn.gru_cell.bias_hh', (24,)),
    ('nl_filter.dynamics_mod.mean_fn.h_to_z.weight', (4, 8)),
    ('nl_filter.dynamics_mod.mean_fn.h_to_z.bias', (4,)),
    ('nl_filter.dynamics_mod.mean_fn.z_to_h.weight', (8, 4)),
    ('nl_filter.dynamics_mod.mean_fn.z_to_h.bias', (8,)),
    ('nl_filter.initial_c_pdf.m_0', (4,)),
    ('nl_filter.initial_c_pdf.log_Q_0', (4,)),
    ('dynamics_mod.log_Q', (4,)),
    ('dynamics_mod.mean_fn.gru_cell.weight_ih', (24, 0)),
    ('dynamics_mod.mean_fn.gru_cell.weight_hh', (24, 8)),
    ('dynamics_mod.mean_fn.gru_cell.bias_ih', (24,)),
    ('dynamics_mod.mean_fn.gru_cell.bias_hh', (24,)),
    ('dynamics_mod.mean_fn.h_to_z.weight', (4, 8)),
    ('dynamics_mod.mean_fn.h_to_z.bias', (4,)),
    ('dynamics_mod.mean_fn.z_to_h.weight', (8, 4)),
    ('dynamics_mod.mean_fn.z_to_h.bias', (8,)),
    ('local_encoder.mlp.0.weight', (8, 6)),
    ('local_encoder.mlp.0.bias', (8,)),
    ('local_encoder.mlp.3.weight', (12, 8)),
    ('local_encoder.mlp.3.bias', (12,)),
    ('initial_c_pdf.m_0', (4,)),
    ('initial_c_pdf.log_Q_0', (4,)),
    ('likelihood_pdf.readout_fn.1.weight', (6, 3)),
    ('likelihood_pdf.readout_fn.1.bias', (6,)),
    ('backward_encoder.rnn.weight_ih_l0', (24, 12)),
    ('backward_encoder.rnn.weight_hh_l0', (24, 8)),
    ('backward_encoder.rnn.bias_ih_l0', (24,)),
    ('backward_encoder.rnn.bias_hh_l0', (24,)),
    ('backward_encoder.projection.weight', (8, 8)),
    ('backward_encoder.projection.bias', (8,)),
]
MAIN_STATE_SUM, MAIN_LOSS_MISSING, MAIN_NEXT_DRAW_MISSING = 29.361003157537198, 55.411468505859375, -1.0487192869186401


def test_default_matches_800f63e():
    torch.manual_seed(SEED)
    ssm = create_xfads_poisson_log_link(OmegaConf.merge(CFG, dict(p_local_dropout=0.2)), N, counts(4, 10))
    state = ssm.state_dict()
    assert [(k, tuple(v.shape)) for k, v in state.items()] == MAIN_STATE
    assert sum(v.double().sum().item() for v in state.values()) == MAIN_STATE_SUM
    y = counts(3, 10)
    y[0, 3:5] = NAN
    y[1, 7, [1, 4]] = NAN
    y[2, 6:] = NAN
    loss, _, _ = ssm(y, S, p_mask_y_in=0.2, p_mask_a=0.3, p_mask_b=0.2, p_mask_apb=0.1)
    assert loss.item() == MAIN_LOSS_MISSING
    assert torch.randn(()).item() == MAIN_NEXT_DRAW_MISSING
