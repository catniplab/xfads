# Implementation progress

Entries are chronological, and a later entry can reverse an earlier one;
reversed statements are marked [superseded].
Current state: every `get_ell` defaults to `full=False`; Poisson `full=True`
adds the exact `torch.lgamma(y + 1)` (from #39); bits per spike skips the
log-factorial terms, which cancel; a fixed Gaussian variance is the `R_diag`
buffer.

## 2026-11-09: Documented likelihood interface

- Work is isolated on `feature/likelihood-base-class` in a separate worktree.
- Added an abstract `Likelihood(nn.Module, ABC)` base class in
  `xfads/ssm_modules/likelihoods.py`.
- Documented input/output shapes, observation reduction, sample averaging,
  gradient preservation, and subclass initialization.
- Updated all three built-in likelihoods to inherit from the base class.
  Their constructors, parameter names, and likelihood calculations are unchanged.
  [superseded: later entries add `full` and change the defaults]
- Updated the README to explain custom likelihoods and the additional
  requirements of specialized smoothers, including coordinated dropout.
- Documented that all latent- and trainable-parameter-dependent normalization
  terms must be retained; observation-only omissions must be explicit.
  Gaussian and Bernoulli are fully normalized; Poisson includes PyTorch's
  Stirling approximation to the observation-only log-factorial term.
  [superseded: exact `torch.lgamma(y + 1)` since the rebase onto #39]
- The first isolated test exposed a pre-existing circular import between
  `likelihoods.py` and `utils.py`.
  Moved the latter's likelihood import into `get_latent_rotation`, its only
  consumer, so the documented public interface can be imported directly.
- Validation completed with PyTorch 2.14.0 on CPU, using seed 20261109 for
  deterministic readout initialization:
  `uv run --no-project <shared .venv>/bin/python -m pytest -q tests`
  passed all 44 tests, including eight new likelihood tests.
- New tests cover abstract-class enforcement, module parameter registration,
  singleton and batched tensor shapes, values and gradients against
  `torch.distributions`, and the observation-only Poisson approximation offset.
- An AST comparison verified that all existing likelihood methods remain
  identical to the parent revision; `git diff --check` passed.
- Used the shared virtual environment read-only; all source imports resolve
  from this worktree.
- Preparing the PR: rebased only the likelihood commit onto current
  `origin/main`, excluding the separate residual-dynamics change from PR #33.
  Main now includes missing-observation support and per-neuron output for
  Gaussian likelihoods from PR #38.
  Updated the abstract signature, documentation, and contract tests to describe
  this existing behavior, without changing any concrete likelihood methods.
- After rebasing, all 13 tests on current main passed, including the eight new
  likelihood tests and existing missing-observation tests.
  Per-neuron outputs match independent distribution references and sum to the
  default outputs.
  An AST comparison against `origin/main` again confirmed unchanged concrete
  likelihood methods, and `git diff --check origin/main` passed.

## 2026-11-09: Optional observation-only normalization

- Memming approved exposing `full=True` on `get_ell` and emphasized the
  computation saved by skipping normalization work.
- Updated the describing documentation before changing the calculations.
  Default full-mode results are preserved.
  [superseded: the default became `full=False` in the next entry]
  Gaussian drops only the constant half-log-two-pi term in non-full mode,
  Poisson skips its approximate log-factorial work, and Bernoulli is unchanged.
  All latent- and trainable-parameter-dependent terms remain present.
- Implemented the flag on the abstract method and all three concrete classes.
  Appended it after `reduce_neuron_dim` to preserve existing positional calls.
  Poisson forwards it to PyTorch; Gaussian branches before adding its constant.
  [superseded: Poisson adds #39's exact `torch.lgamma(y + 1)` instead]
- All 26 tests passed with the shared environment, including full/non-full
  reference values, latent/readout/variance gradient equivalence, missing
  entries and bins, per-neuron reductions, and fixed Gaussian variance.
  Existing default-mode integration and RNG regression tests also passed.
  `git diff --check` passed.
- Exploratory CPU kernel benchmark at the working changes following 54ad19c:
  `uv run --no-project <shared .venv>/bin/python work/benchmark_normalization.py`
  (an untracked scratch script: `work/` is excluded from git).
  PyTorch 2.14.0, float32, one thread, seed 20261109;
  log rates sampled from a standard normal with shape `(8, 8, 256, 128)`
  (samples, trials, time, neurons); counts drawn from Poisson(2) with shape
  `(8, 256, 128)` and broadcast over samples.
  Used `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=0.5)`
  with identical inputs, changing only `full`.
  Forward median (IQR): True 3.170 (0.060) ms, False 1.757 (0.027) ms.
  Forward/backward median (IQR): True 3.953 (0.130) ms,
  False 2.457 (0.018) ms.
  This isolates `poisson_nll_loss`; it does not measure full-model speedups.

## 2026-11-09: Default to unnormalized training likelihoods

- Memming requested `full=False` by default because optimization and reported
  BPS do not require observation-only normalization terms.
- Verified that `bits_per_spike` subtracts model and null NLLs evaluated on
  the same counts; their log-factorial terms cancel.
- Updated the describing documentation before switching defaults and
  disabling the redundant normalization computation in BPS.
  Raw losses shift by the omitted data-dependent constant; latent and
  parameter gradients, posterior samples, and BPS retain their meaning.
- Switched the abstract and three concrete methods to `full=False` and
  disabled normalization in both model and null BPS computations.
  `full=True` remains available for absolute-likelihood reporting, with the
  existing documented Stirling approximation for Poisson.
  [superseded: exact `torch.lgamma(y + 1)` since the rebase onto #39]
- All 28 tests passed, including float32/float64 BPS value and prediction
  gradient comparisons with the former full-mode calculation, with an
  always-silent neuron included.
- Updated the golden-loss test by subtracting only the omitted, trial-averaged
  observation constant from the original recorded baseline.
  The original RNG expectation and tolerance remain unchanged.
  `git diff --check` passed.

## 2026-11-09: Stack the interface PR on PR #39

- Memming approved making PR #41 build on PR #39, keeping the Poisson
  numerical implementation in #39 and the shared interface work in #41.
- Rebased the interface branch onto `origin/fix/poisson-drop-log-factorial`
  (87c2ea3), retaining its Poisson constructor and `get_ell` implementation,
  both original Poisson regression tests, and golden-loss adjustment.
- Updated the describing documentation and interface tests to use #39's
  exact `torch.lgamma(y + 1)` full-mode normalization rather than Stirling.
- Retained the base class, Gaussian/Bernoulli interface consistency, BPS
  optimization, and circular-import fix as the additional scope of #41.
- All 30 combined tests passed with the shared environment.
  AST comparisons confirmed that both Poisson methods and both inherited
  regression tests match #39 exactly; the golden-loss test has no diff.
  `git diff --check origin/fix/poisson-drop-log-factorial` passed.
- The earlier kernel benchmark is historical: it compared PyTorch's Stirling
  full mode against skipping that work, not #39's exact full-mode implementation.
  Removed that performance claim from the current stacked PR description.

## 2026-11-10: Review fixes

- Code review of #41 found no bug in the new code, but gaps in what it
  documents; Memming asked for these fixes plus the fixed-variance bug.
- `GaussianLikelihood(fix_R=True)` kept `log_R` as a plain tensor, so it
  ignored `.to()`, `.double()` and `load_state_dict`, and never read the
  registered `R_diag` buffer: a checkpoint with `R_diag=4` computed with
  variance 1. The fixed variance is now read from `R_diag` through a new
  `get_R()`, which `utils.get_latent_rotation` also uses. State-dict keys are
  unchanged, so old checkpoints load and now take effect.
  The extended fixed-variance test fails on the previous code.
- README: the custom-likelihood section now gives the full `get_ell`
  signature and points to the `Likelihood` docstring instead of restating it.
- The docstring now lists what specialized smoothers and trainers read
  beyond `get_ell`: `readout_fn[-1].weight`, `delta`, `readout_fn`.
- Marked the reversed statements above [superseded] and added a current-state
  summary at the top.
- Missing-data gaps found in the same review (`bits_per_spike` NaN, Bernoulli
  inf logit at a missing entry) go to a separate PR stacked on this one.
- All 30 tests passed with the shared environment.

## 2026-11-10: Missing counts in bits per spike and Bernoulli

- Branch `fix/missing-data-bps-bernoulli`, stacked on #41, which rewrites the
  same `bits_per_spike` lines.
- `bits_per_spike` summed NaN counts into both likelihoods, so any padded or
  missing bin made every logged BPS NaN. Missing counts now add no term to
  either likelihood or the spike count; each neuron's null rate is its mean
  over observed bins. Rates are replaced at missing entries before arithmetic,
  so an overflow there or a never-observed neuron (0 / 0) cannot produce NaN.
  On fully observed data the result is bitwise identical to before
  (float32 and float64, up to 256 x 35 x 137).
- `BernoulliLikelihood` masked after `binary_cross_entropy_with_logits`, so an
  infinite logit at a missing entry gave inf * 0 = NaN; logits are now
  replaced first, as Gaussian and Poisson already did.
- Two new tests: BPS with trailing padding, a never-observed neuron, and
  infinite rates at every missing entry equals BPS on the unpadded counts, with
  zero gradient at missing entries; an infinite readout at a missing neuron
  stays out of the ell and its gradient for all three likelihoods. Both fail
  on the previous code (Bernoulli only, for the second).
- All 34 tests passed with the shared environment.

## 2026-12-03: Absent neurons in the local encoder, NaN-safe rate bias (#44)

- Branch `fix/missing-neuron-encoder` from main 800f63e, for issue #44
  (gaps left by #38: #37 item 5, and the bias estimate).
- `LocalEncoderLRMvn(..., obs_input=False)`: when True, the MLP reads
  `[where(obs, y, 0), obs]` (2N inputs), so an absent neuron is no longer
  an observed zero. The three factories read `obs_input` from the config
  (`getattr`, default False), so existing configs and checkpoints are
  unchanged. Coordinated input dropout still zeroes observed entries
  without marking them missing; not changed here.
- `estimate_poisson_rate_bias`: per neuron (the last axis), observed counts
  over observed entries, as running sums across all batches. It was NaN
  with any NaN entry, and its DataLoader branch weighed a short last batch
  like a full one. The result keeps the old dtypes (a tensor's own, the
  default dtype for a DataLoader) and is computed in at least float32 and
  that dtype, so float16 sums do not overflow and a silent float16 neuron
  gets log(1e-12), not -inf (the old code gave -inf there too). On a
  NaN-free float32 or float64 tensor on CPU it is the old `torch.mean`
  formula bit for bit, strided tensors included: `torch.nansum` reduces
  the leading axes in y's own layout, as `torch.mean` did, where a
  reshaped or masked copy is summed in another order (CUDA's mean
  multiplies by a rounded reciprocal, so the last bit can differ there).
  From a DataLoader it is the exact
  count-weighted mean, which can differ in the last bit from the old mean
  of batch means even for equal batches; a model built with a train
  dataloader can therefore start from a bias one bit away from before (a
  saved state restores its own). A DataLoader may now yield bare tensors,
  batched or not (the old code took their first trial, or summed over
  neurons). A neuron with no observed entry, no neurons (a zero-size or
  missing last axis), or no data at all raises ValueError.
- The Bernoulli factory estimated the bias even with no dataloader
  (TypeError on None); it now skips it, as the Poisson factories do.
- Tests (52 in `tests/`, all passing, torch 2.15.0 on CPU):
  - the padding and interior-gap tests run with `obs_input` off and on;
    the zero-gradient test runs every factory (Poisson n and c, Poisson
    with input, Bernoulli with input) with it off and on, and checks
    that the option reaches the encoder and that every encoder parameter
    gets a gradient (Bernoulli counts are made binary before the gradient
    is enabled, so a clamp cannot supply the zeros);
  - the indicators tell an absent neuron from an observed 0 (and without
    them the encoder cannot), keep which neuron is absent (one NaN moved
    between two silent neurons changes the output), leave other bins
    unaffected, and a bin with nothing observed gives no update;
  - the bias with NaN, as a tensor and from DataLoaders of tuples, of
    batched tensors in unequal batches and of single trials, equals
    `torch.nanmean`; NaN-free float32 and float64, as above, and
    transposed and sliced (`y[::2]`) float32 tensors bit for bit; float16
    sums beyond 65504 and a partly observed silent float16 neuron stay
    finite;
    integer counts average in a float64 default dtype; no data, no
    neurons and a neuron never observed raise;
  - the Bernoulli factory without a dataloader;
  - a default-path regression recorded at 800f63e with one seed for the
    whole test: state_dict names and shapes, the sum of the initial
    values, a loss on counts with missing entries, the next draw; exact.
    The same script printed identical output at 800f63e and on the branch.
- Mutation checks: the Bernoulli factory dropping `obs_input`, detached
  encoder outputs, one extra RNG draw in the Poisson factory, and one
  shared "some neuron missing" flag in place of the indicators, and a
  reshaped or a masked copy in the bias, each fail at least one test.
  The behavioural tests fail at 800f63e; the regression test passes there
  by construction.
- Review (Codex, exchange 164446): float16 overflow and a float64 bias from
  a float64 loader (both regressions of the first version), bare-tensor
  loaders and an empty loader (old bugs), and the test gaps (factory
  wiring, encoder gradients, construction RNG, state_dict) were reproduced
  and fixed. The last-bit change for equal DataLoader batches is kept and
  documented: it is the exact mean.
- Review (Codex, exchange 165158), all reproduced from the code and fixed:
  a silent float16 neuron got -inf (log taken in float16); integer and
  float16 sums were averaged in float32 even for a float64 result; the
  per-batch sums were kept in lists until the end (memory for streamed
  loaders); `batch_size=None` loaders summed over neurons; the bitwise
  claim does not hold on CUDA (now stated for CPU); the Bernoulli gradient
  check was vacuous (clamp after enabling the gradient); the indicator
  test did not check which neuron is absent.
- Review (Codex, exchange 165848), both reproduced and fixed: reshaping a
  transposed tensor copied it and changed the summation order (last bit,
  Codex's float32 example); `torch.empty(2, 3, 0)` raised RuntimeError
  from the reshape instead of ValueError.
- Review (Codex, exchange 170422): the masked copy was still summed in
  another order for a slice `y[::2]` (fixed with `torch.nansum`), and a
  0-D tensor was accepted as one neuron (now ValueError). Not changed: with
  NaN the result moves by a rounding step between revisions, since the
  summation order is not fixed; no claim is made there.
- Verification (Codex, exchange 170832): no findings; NaN-free float32
  and float64 tensors matched the 800f63e formula bit for bit in 42 more
  layouts (transposed, sliced, permuted, expanded), and the integer,
  float16, DataLoader and error cases matched the documentation.

## 2026-12-03: rts_smoother lag-one covariance and backward sampler, SVAE unpacking (#46)

- Branch `fix/rts-smoother` from main 800f63e, for issue #46 items 1-3.
- Lag-one term: `P_tp1_t_s[t] = P_s[t+1] G'`, which is Cov(z_{t+1}, z_t | y_{1:T}),
  the quantity `em_update_batch` reads (it adds the outer product of the means
  itself). It was `G P_s[t+1] + (m_s[t+1] - m_p[t+1]) m_s[t]'` (dba01fc), which
  matches no moment. The workshop notes' eq. sm-cross, `P_{t,t+1}^s = J_t P_{t+1}^s`,
  is its transpose.
- Backward sampler: the noise at t has the conditional covariance
  `P_f - G P_p G'` (symmetrized), the notes' eq. sm-backcond, in place of the
  marginal `P_s[t]` (since 5ca60b0). The draws are the same in number, shape
  and order, and still use the default dtype. [superseded by the next entry:
  the covariance is now computed in Joseph form, the mean uses `m_p[t+1]` and
  the draws use the inputs' dtype.] Positive definiteness: the matrix
  equals (P_f^-1 + F' Q^-1 F)^-1, but without Q, which `rts_smoother` is not
  given, no form is positive definite by construction. In float32, on random
  LDSs, every equivalent form (`P_f - G P_p G'`, `P_f - W'W` with
  `W = chol(P_p)^-1 F P_f`, `(I - G F) P_f`) failed the Cholesky factorization at
  the same point: 1% of steps when Q is 3e-7 to 1e-6 of P_f, a third at 1e-7 to
  3e-7. [superseded: Codex 180750 found the forms fail on different steps and
  in different numbers, and the subtraction is silently wrong where it does
  factorize; Q can be recovered as `P_p - F P_f F'`. Measurements in the next
  entry.] Main factorized `P_s[t]`, which is larger, so it ran there, but drew
  from the wrong distribution.
- `SVAE.smooth_1_to_T`: `m, P, _ = rts_smoother(...)`. It raised ValueError on
  every forward pass since dba01fc; nothing in the repo constructs `SVAE`.
- Not changed here: `em_update_batch` (#46 item 4). Its Q update uses `A S10` in
  place of `A S10'` (S10 = sum E[z_t z_{t-1}']), and its `E_yyT` sums over the
  neuron axis, so `E_yyT` is a broadcast (p,) vector and the returned
  `R_hat`, shape (p, p), is neither symmetric nor positive definite (corrected
  after Codex 180750). A and C are exact. There is no describing document for these
  formulas, so the change waits for Memming's decision.
- Tests (`tests/test_rts_smoother.py`; the dense joint Gaussian of a small LDS
  with weak Gaussian observations, float64, seed 20261203):
  - smoothed means and covariances, and the lag-one term against
    Cov(z_{t+1}, z_t), to 1e-12;
  - `em_update_batch`'s A and C, which are functions of the sufficient statistics
    only, against the dense M-step, to 1e-12;
  - the sampler replays the dense backward conditionals draw for draw from the
    same seed (this checks the conditional covariance and the RNG order), and
    sampling leaves the moments unchanged;
  - 200,000 draws: mean and the full joint covariance (marginal, lag-one, longer
    lags) within 5 Monte Carlo standard errors; the largest |z| is about 4 with
    the fix and about 73 / 28 / 11 with main's sampler;
  - float32 inputs give float32 outputs of the same shapes;
  - `SVAE` forward and backward run, with finite loss and gradients.
  All 41 tests in `tests/` pass (34 + 7), torch 2.15.0 on CPU.
- Mutation checks, each failing at least one new test: main's lag-one term;
  `G P_s[t+1]` (the untransposed covariance); main's sampler (`P_s[t]`); `P_f[t]`
  as the noise covariance; one extra RNG draw per step; main's two-value unpacking.
- Workshop check (latent_dynamics_workshop, read only; its pinned xfads d5ccf5d
  differs from 800f63e within `prob_utils.py` only in `bits_per_spike`; 14
  files differ repository-wide). Notebooks 02 and 03 (GitHub
  main 2b7e8ef, `master_notebooks/`, seed 20270714) run unmodified against
  800f63e and this branch:
  - means, covariances and the R^2 bars are identical;
  - drawn trajectories: spread around the smoothed mean,
    E|z - m_s|^2 / tr P_s, 1.92 -> 1.00 (02), 1.5-1.6 -> 0.99-1.00 (03, all three
    systems; 1.13 -> 1.00 for Ho-Kalman with seed 1234); mean squared step
    0.318 -> 0.259 in 02 (posterior 0.259, truth 0.258);
  - notebook 03's single EM step: eig(A) 0.928 +/- 0.366i (modulus 0.998) ->
    0.895 +/- 0.371i (0.969), true 0.896 +/- 0.371i (0.970); with seed 1234 the
    modulus was 1.003. C unchanged. Q (0.35 -> 0.40, true 0.03) and R (not
    positive definite) stay wrong through `em_update_batch` item 4;
  - an EM loop (not in the notebooks): with `em_update_batch` it fails at the
    second E-step before and after this change; with this change and an exact
    M-step, the log-likelihood did not decrease by more than 1e-9 at any of 30
    iterations: -64.4382 -> -64.3989 nats per bin from the true parameters,
    -64.6994 -> -64.4009 from Ho-Kalman (fitted and scored on the same data).

## 2026-12-03: Codex review 180750 of 57b3beb: sampler covariance in Joseph form, supplied m_p, draws in the inputs' dtype

- Findings accepted by the coordinating agent (item 4 still waits for Memming):
  the float32 subtraction `P_f - G P_p G'` can be silently wrong, and the PR
  text's "this version raises instead" was false; the sampler mean used
  `F m_f[t]`, not the supplied `m_p[t+1]`; T = 1 raises at `torch.stack`
  (inherited from main, not fixed here, listed in the PR); the replay test did
  not check the generator state after the call, and the SVAE test skipped
  missing gradients; the PR overstated the demo notebook's sameness, the
  identity-system spread (0.990) and the EM result; two statements in the entry
  above (corrected there).
- Conditional covariance in Joseph form with Q recovered from the inputs, no
  signature change: `Q_e = sym(P_p[t+1] - F P_f F')`,
  `P_c = sym((I - G F) P_f (I - G F)' + G Q_e G')`. For the exact gain
  `G P_p = P_f F'`, so `G F P_f = P_f F' G' = G P_p G'` and the expansion equals
  `P_f - G P_p G'` (in the code comment). No float64 upcast (MPS has none).
- End to end on `kalman_information_filter` output (CPU, float32 and float64,
  shapes 1x5x2 to 333x50x2 and 16x20x8; `work/xfads_fa/rts/bitwise_mp.py` in
  coin-collectors-analysis): `m_p[:, t+1]` equals `bmv(F, m_f[:, t])` bit for
  bit, and `F @ P_f[:, t] @ F.mT` recomputed from the stacked `P_f` equals the
  filter's `F @ P_f[t-1] @ F.T` bit for bit, so `Q_e` differs from Q only by the
  rounding of the sum that formed `P_p` (max |Q_e - Q| 2.6e-8 at Q about 0.03
  in float32, 5.6e-17 in float64). Not checked on CUDA or MPS.
- Remaining float32 limit, `precision_e2e.py` (float32 filter output, D = 3,
  T = 2, 40 configurations x 50 trials per row, against the float64 filter's
  `(P_f^-1 + F' Q^-1 F)^-1` on the same inputs; median and 90th-percentile
  relative Frobenius error; trials whose Cholesky fails, of 2,000):

  | norm(Q)/norm(P_f), median | subtraction | Joseph form |
  |---|---|---|
  | 3.5 eps | 0.072, 0.25; 441 | 0.0114, 0.0346; 1 |
  | 13 eps | 0.023, 0.091; 76 | 0.00267, 0.0109; 0 |
  | 120 eps | 0.00275, 0.00855; 5 | 0.000337, 0.00115; 0 |
  | 1,300 eps | 0.000243, 0.00106; 0 | 3.82e-5, 1.53e-4; 0 |
  | 12,500 eps | 1.78e-5, 6.9e-5; 0 | 2.75e-6, 9.8e-6; 0 |

  The coordinator's synthetic version (`precision_limit3.py`, full random Q,
  symmetrized `P_p`) gave 4-5x lower medians for the Joseph form and not-PD
  shares 0.026 against 0.444 at 3 eps, 0 against 0.243 at 10 eps.
- Sampler mean `m_f + G (z_{t+1} - m_p[t+1])`, as the smoothed mean. Noise in
  `m_p.dtype` in both `randn` calls; same number, shape and order. Float64
  inputs under a float32 default raised on main ("expected scalar type Double
  but found Float") and now run.
- Tests: the replay test compares `torch.get_rng_state()` after the call with
  the state after exactly the replayed draws, and replays float64 draws under
  the float32 default (the `default_float64` fixture is gone); the SVAE test
  asserts a non-None, finite gradient for every encoder and dynamics
  parameter; new `test_sampler_mean_uses_supplied_prediction` (z_s - m_s does
  not change when m_p is offset by 0.5); new
  `test_sampler_float32_conditional_covariance_small_Q` (float32 filter and
  smoother, T = 2, D = 3, 64 trials, norm(Q)/norm(P_f) 9.7 to 37 eps; the
  covariance is read back from the replayed draws by least squares and
  compared with the float64 dense `J_00^-1`; median relative error 0.009 for
  the Joseph form, 0.061 for the subtraction; tolerance 0.03). The Monte Carlo
  test's largest |z| is still 3.9. All 43 tests in `tests/` pass.
- Mutation checks (`mutate.py`), the tests that fail for each: main's lag-one
  term and `G P_s[t+1]`: lag-one and em_update_batch tests; `P_s[t]` and
  `P_f[t]` as noise covariance: replay, Monte Carlo, float32 small Q; extra
  draw before `w_t`: replay, float32 small Q; extra draw after the trajectory
  (Codex): replay; the subtraction: float32 small Q; `F m_f[t]` as mean:
  `m_p` offset; noise in the default dtype: replay, Monte Carlo, `m_p` offset;
  SVAE two-value unpacking and SVAE samples and KL detached (Codex):
  `test_svae_forward_runs`.
- Workshop rerun (all 8 runs): the new samples differ from 57b3beb's by at
  most 7.2e-7 (float32, |z| up to 5.3); means and lag-one covariances are
  equal bit for bit; every number in the comparison is unchanged at the
  printed precision.

## 2026-12-03: Codex verify 183422 of 787742a: overflow-safe symmetrization, float32 limits stated, affine and gradient tests

- Codex reproduced the precision table and all 11 mutants. Findings accepted by
  the coordinating agent, each reproduced here (`codex183422_cases.py` in
  coin-collectors-analysis `work/xfads_fa/rts/`):
  - `0.5 * (X + X')` overflows: two scalar bins, F = 0, P_f = 1, Q = 2e38 in
    float32 give finite filter output but Cholesky raises (57b3beb returned
    finite samples);
  - positivity was overstated: `Q_e` is recovered by subtraction and can be
    indefinite when Q is tiny (F = P_f = I_2, Q with diagonal 2^-25 and
    off-diagonal 2^-26: `Q_e` has eigenvalues -2^-26 and 2^-26; raises);
  - the scaling is eps |F P_f F'| / |Q|, not eps |P_f| / |Q|: scalar F = 16,
    P_f = 1, Q = 120 eps gives `P_p` = 256 exactly and the sampler raises
    (exact conditional variance 5.59e-8). The table's ratios hold for F with
    Gaussian entries of variance 1/3 and are not a general threshold;
  - main's `P_s[t]` equals the conditional covariance when F = 0;
  - the m_p-offset test compared draws with the code's own m_s, so ignoring
    m_p in both recursions passed it;
  - the SVAE test no longer checked finiteness of likelihood gradients
    (a NaN `log_R` gradient passed);
  - `bitwise_mp.py` compared rounded sums, which distinct products can pass;
  - `precision_limit3.py` called float64 subtraction on float32 inputs the
    best possible result, though the Joseph form beat it.
- Symmetrization is `0.5 X + 0.5 X'` for `Q_e` and `P_c`. Outputs are bit for
  bit those of 787742a on the tests' inputs and on all 200 precision
  configurations (`sym_bitwise.py`; the one configuration that raises does so
  in both); the precision rows are identical.
- Code comment and PR body: the positivity statement (terms positive
  semidefinite when Q is; `Q_e` can be indefinite), the first-order statement
  (an error E in G changes P_c by E P_p E'), the eps |F P_f F'| / |Q| scaling
  with P_c of order Q / |F|^2, both float32 failure examples, the variance-1/3
  qualification of the measured ratios, and that main's `P_s[t]` is right only
  for F = 0.
- Tests:
  - `lds(u)` takes an affine offset: the filter runs on z_t - d_t (d_0 = 0,
    d_{t+1} = F d_t + u; information k_t - K_t d_t) and its means are shifted
    back, so m_p[t+1] = F m_f[t] + u. The dense reference uses
    h = k + (prior precision)(prior mean). For u = None, d = 0 and the filter
    output is unchanged.
  - `test_affine_transition_matches_dense` replaces the m_p-offset test:
    m_s and the replayed draws against the dense posterior of the affine
    model, to 1e-12. The replay construction is now the helper `dense_draws`,
    shared with the replay test.
  - `test_sampler_float32_large_Q_finite`: Codex's overflow case, finite
    draws.
  - SVAE: encoder and dynamics parameters must have gradients, and every
    gradient that exists must be finite.
- `bitwise_mp.py` now captures the filter's `F P_f F'` as it is passed to
  the addition of Q (a TorchFunctionMode). It equals the smoother's
  recomputation bit for bit at every step, five shapes, float32 and float64
  (`out/bitwise_mp.txt`). `precision_limit3.py` docstring corrected.
- 44 tests pass (10 in `tests/test_rts_smoother.py`). `mutate.py` has 14
  mutants, all caught. The three new ones:
  - ignoring m_p in both recursions: caught by the affine test;
  - symmetrizing as 0.5 (X + X'): caught by the large-Q test;
  - a NaN `log_R` gradient: caught by the SVAE test.
  The sampler-only m_p mutant is now caught by the affine test.

## 2026-12-03: em_update_batch Q and R (#46 item 4)

- Approved by Memming for this PR (it was in #46 but not in the first scope).
- The docstring states the M-step first; the code then follows it:
  - Q used `A S10` where the M-step has `A S10'` (S10 = sum E[z_t z_{t-1}']);
  - `E_yyT` summed over the output index too, so R was built from a (p,)
    vector broadcast across rows;
  - the unused `E_yzT`, with the same summation error, is removed.
- `test_em_update_batch_matches_dense_m_step` (renamed from
  `..._statistics_match_dense`) checks A, C, Q and R against the M-step built
  from the dense posterior to 1e-12, and Q and R for symmetry. Before the code
  change it failed on Q (all 4 entries, up to 0.25). Both old lines are
  caught as mutants; all 16 mutants fail at least one test (coin-collectors
  `work/xfads_fa/rts/out/mutate_item4.txt`). 44 of 44 tests pass.
- Workshop notebook 03 (GitHub `master_notebooks/` and the local copy), single
  M-step from the true-parameter posterior: Q diag 0.398/0.398 before (true
  0.03), 0.0298/0.0302 after; max |R - R_true| 2.39 before (R asymmetric;
  the smallest eigenvalue of its symmetric part -8.9, its eigenvalue with
  the smallest real part -4.8), 0.023 after. Both agree with a separate
  float64 M-step to the displayed precision (largest entrywise difference
  6.6e-6, in R; corrected by Codex verify 185834). A 30-iteration
  EM loop on `em_update_batch` failed at iteration 1 before; it now runs and
  the log-likelihood never decreases (-64.4382 to -64.3989 from the true
  parameters, -64.6994 to -64.4009 from Ho-Kalman). No other line of the
  workshop comparison changed (`out/compare_gh.txt` against
  `out/compare_gh_67cc41a.txt`, and the same for local).

## 2026-12-03: Codex verify 185834 of 67cc41a and 39d3929: mirrored symmetrization, float32 limits restated, M-step cancellation disclosed

- Codex confirmed item 4 and the resolved 183422 findings. Its new findings,
  each reproduced here (coin-collectors-analysis `work/xfads_fa/rts/`:
  `codex185834_cases.py`, `codex185834_mstep.py`, `out/codex185834_cases.txt`):
  - underflow regression from 67cc41a: two scalar bins, no observations,
    F = 4096, initial variance 2^-126, Q = 2^-125 (float32, all normal
    numbers). The conditional variance is 2^-149; `0.5 X + 0.5 X'` makes it
    0 and Cholesky raises. 787742a returned finite draws;
  - Q lost from `P_p` can also pass silently: scalar F = 0.99, P_f = 1,
    Q = 2^-30 gives `Q_e` = 0, and rts_smoother factorizes 3.20e-14
    (captured at the call, also on filter output) against the exact 9.50e-10;
  - "P_c of order Q / |F|^2" needs a condition on F: P_f = I,
    F = diag(1, 0), Q = q I gives P_c = diag(q / (1 + q), 1);
  - `em_update_batch` in float32 (means 4096, variances 1, zero lag
    covariance, y = (4096, +/-1)): Q = 0 and R[0,0] = 0, against 2 and 1 in
    float64. The same M-step in residual form gives 2 and 1 in float32;
  - main's R in notebook 03's single M-step is asymmetric (max |R - R'|
    2.29): its eigenvalue with the smallest real part is -4.7957, and -8.9431
    is the smallest eigenvalue of its symmetric part (local copy: -5.6190
    and -5.6203);
  - the branch's saved M-step agrees with the float64 M-step to the
    displayed precision, not exactly: largest entrywise difference 6.64e-6,
    in R (local copy 7.75e-6);
  - `workshop_compare.py`'s "main rts + em_update_batch" used the branch's
    `em_update_batch`.
- `Q_e` and `P_c` are made symmetric by mirroring the lower triangle,
  `torch.tril(X) + torch.tril(X, -1).mT`, which adds only zeros: no value is
  rounded, and nothing can overflow or underflow.
  - Against 67cc41a on the 202 inputs of `sym_bitwise.py` (the tests' LDS in
    float64 and float32, the 200 precision configurations): m_s, P_s and
    P_tp1_t_s are equal bit for bit; the draws differ in 179 of the 201 calls
    that run, by at most 2.98e-6 (7.0e-7 of the largest |z| in that call);
    the one configuration that raises does so in both. The same against
    787742a (`out/sym_bitwise_185834.txt`).
  - `precision_e2e.py` (Joseph column now mirrored): every printed number is
    unchanged, so the table stands.
  - Workshop, all 8 runs: only the branch's samples change, by at most
    4.8e-7 (float32, |z| up to 5.3); every other saved value is equal bit for
    bit, and the main runs entirely (`out/pt_diff_185834.txt`). Every number
    in the comparison is unchanged at the printed precision.
- Code comment: for invertible F, P_c <= F^-1 Q F^-T, so |P_c| <=
  |Q| / sigma_min(F)^2, while along a null direction of F P_c stays of the
  order of P_f; when Q is lost from `P_p` the factorization raises or gives a
  badly wrong variance (the F = 0.99 example); the mirror and why;
  "halving is exact" removed.
- Tests: `test_sampler_float32_tiny_conditional_variance` (Codex's underflow
  case: finite draws, and the filter's P_f[0] and P_p[1] as stated);
  `test_sampler_float32_large_Q_finite` adds initial variance 2e38, so that
  `P_c` is about 2e38 too.
- 45 tests pass (11 in `tests/test_rts_smoother.py`). `mutate.py` has 18
  mutants, all caught (`out/mutate_185834.txt`): `0.5 X + 0.5 X'` (67cc41a)
  by the tiny-variance test; `0.5 (X + X')` (787742a) and `P_c` alone as
  `0.5 (X + X')` by the large-Q test; the subtraction now also by the
  tiny-variance test.
- `workshop_compare.py` labels the EM-loop variants by the smoother and the
  M-step they use: main's or the branch's `rts_smoother`, with main's or the
  branch's `em_update_batch` or the reference float64 M-step (six variants,
  all-main among them). The PR's EM-loop sentences and their logs:
  - all-main fails at the second E-step: current `main rts + main M-step`,
    and archived `compare_*_67cc41a.txt` `main rts + em_update_batch` (all
    main at 67cc41a);
  - the branch never decreases the log-likelihood (-64.4382 to -64.3989,
    -64.6994 to -64.4009): current `branch rts + branch M-step`;
  - main's smoother with the corrected M-step fails within two iterations:
    current `main rts + branch M-step` (iteration 2 only for the local
    Ho-Kalman start);
  - the branch's smoother with main's M-step fails at the second E-step:
    current `branch rts + main M-step`, and archived `fix rts +
    em_update_batch`.
- PR body (coin-collectors-analysis `work/xfads_fa/rts/pr_body.md`): the
  wording above, the -8.9 attribution, "agree to the displayed precision",
  and the `em_update_batch` float32 cancellation under "Not changed here".
  The remedy is named as the residual form (each statistic centered at its
  fitted prediction); centering at the sample means would change the
  estimator of this model, which has no offset. Corrected issue reply:
  `work/xfads_fa/rts/issue_reply_joseph_v2.md` (also 0.00028% to 0.00027%).

## 2026-12-03: Codex verify 192136 of 5bfa046: diagonal kept, off-diagonal averaged; float32 claims narrowed

- Codex confirmed the scalar overflow and underflow fixes, the residual-form
  remedy and the EM-loop and eigenvalue corrections. Its findings, each
  reproduced here (coin-collectors-analysis `work/xfads_fa/rts/`:
  `codex192136_cases.py`, `out/codex192136_cases_before.txt` at 5bfa046 and
  `out/codex192136_cases.txt` after):
  - the mirror is a regression. Float32, two bins, Q_0 = I, k = 0,
    F = [[0.7, 0.3], [0.5, 0.8]], Q = diag(2^-20, 0.35), K_0 = 100 v v'
    (v = (12, 5)), K_1 = I: the exact smallest eigenvalue of P_c is 1.600e-6,
    both averages give 1.565e-6, and the mirror gives -2.44e-6 and raises,
    alone and batched with a well-conditioned trial (67cc41a samples);
  - "along a null direction of F z_{t+1} says nothing" ignores correlations
    in P_f: F = diag(1, 0), Q = 1e-6 I and P_f with unit diagonal and
    correlation 0.999 give P_c[1,1] = 0.001999998; uncorrelated P_f = I
    gives diag(q / (1 + q), 1);
  - Q is lost per entry: P_f = I, F = diag(1, 2^-10), Q = 2^-30 I gives
    Q_e = diag(0, 2^-30) through the filter;
  - Q_e can carry a second rounding: scalar F = 1, Q_0 = 0.38, Q = 1.8 gives
    -8.94e-8 from the addition and -2.98e-8 from the subtraction (P_p / F P_f
    F' = 5.7). With Q = 1e-3 (ratio 1.003) the subtraction is exact. Over the
    200 precision configurations (90,000 entries of Q_e) every entry met the
    Sterbenz condition (same sign, within a factor of 2) and was exact: the
    30,000 diagonal entries, where Q <= (F P_f F')_ii, and the 60,000
    off-diagonal ones, where Q = 0 and Q_e is exactly 0 (the filter forms
    P_p = F P_f F' + Q with no later symmetrization);
  - the M-step example needs its zero lag covariance: with 0.5, Q = 1.
- Symmetrization (decided by the coordinating agent):
  `torch.where(eye, X, 0.5 * X + 0.5 * X.mT)` for Q_e and P_c, `eye` a
  boolean identity made once per call. The diagonal is untouched, so the
  scalar 2e38 and 2^-149 cases stay fixed; off the diagonal it equals
  67cc41a's form, so outside the subnormal range it is that form bit for bit.
  - Against 67cc41a on the 202 inputs of `sym_bitwise.py`: every output
    equal bit for bit (the one configuration that raises does so in both).
    Against 5bfa046: the draws differ in 179 of 201 calls, by at most
    2.98e-6 (`out/sym_bitwise_192136.txt`).
  - `precision_e2e.py` (Joseph column now the where-form): output identical
    to 5bfa046's and 67cc41a's; the table stands.
  - Workshop, all 8 runs: the branch runs are equal bit for bit to 39d3929's
    (67cc41a's sampler) and differ from 5bfa046's samples by at most 4.8e-7;
    main runs unchanged; both comparison logs identical to 5bfa046's
    (`out/pt_diff_192136.txt`).
  - Randomized float32 stress (`stress_sym.py`, `out/stress_sym.txt`), the
    four forms on the same filter output against the float64 conditional
    covariance; errors over the trials where all four factorize (Frobenius
    relative; own metric = max |eig(P_ref^-1 P) - 1|):

    | inputs | trials | fails half / avg / mirror / where | Frobenius median, p90 | own metric median, p90 |
    |---|---|---|---|---|
    | precision_e2e, D = 3 | 10,000 | 1 / 1 / 1 / 1 | 3.11e-4, 0.0139 (all four) | 1.25e-3, 0.0644 (all four) |
    | ill-conditioned, D = 2 | 9,980 | 565 / 565 / 667 / 565 | 2.02e-5, 6.67e-3 (mirror 2.01e-5, 6.67e-3) | 4.69e-3, 0.995 (mirror 5.35e-3, 0.992) |
    | ill-conditioned, D = 3 | 10,000 | 926 / 926 / 1,168 / 926 | 2.13e-5, 2.31e-3 (mirror 2.16e-5, 2.32e-3) | 0.0257, 0.998 (mirror 0.0308, 0.998) |

    The ill-conditioned systems: F with Gaussian entries of variance 1/D,
    process variances 10^U(-9, 0), initial variances 10^U(-1, 1), first
    observation precision 1 or 2 rank-one terms c v v' with c = 10^U(0, 5),
    second A A' / D; 500 configurations of 20 trials each (one 2-D
    configuration skipped: its float32 filter failed). The where-form fails
    exactly where both averages fail. It fails where the mirror does not in
    141 (2-D) and 268 (3-D) trials, and the reverse holds in 243 and 510.
    In every one of the 409, some entry of Q is at most 0.71 eps times the
    matching entry of F P_f F' (lost from P_p), and the mirror's P_c there
    has own-metric error above 0.5 in 89% and 91% of them (medians 0.95 and
    0.97). So the where-form does fail where another form succeeds, but
    only where Q is already lost and the other form's covariance is mostly
    wrong anyway. rts_smoother raised for a configuration exactly when the
    inline where-form failed for one of its trials.
- Code comment: no bound for singular F, P_c can stay of the order of P_f
  through the correlations in P_f; the per-entry cutoff with Codex's
  example; the Sterbenz statement with the F = 1 example; the symmetrization
  and the 2-D case.
- Tests: `test_sampler_float32_ill_conditioned_2d` (Codex's case, alone and
  batched: finite draws, and the conditional covariance read back from the
  draws within 10% of the float64 reference in its own metric; 0.026 alone,
  0.015 and 0.004 batched); `test_sampler_float32_large_off_diagonal_finite`
  (hand-built F = 0 and P_f[0] = [[3e38, 2e38], [2e38, 3e38]] in float32:
  finite draws). The large-Q and tiny-variance scalar tests stay.
- 47 tests pass (13 in `tests/test_rts_smoother.py`). `mutate.py` has 20
  mutants, all caught (`out/mutate_192136.txt`): the mirror by the 2-D test;
  `0.5 (X + X')` everywhere by large Q and large off-diagonal; `0.5 X +
  0.5 X'` everywhere by the tiny-variance test; `0.5 (X + X')` off the
  diagonal only by large off-diagonal; the marginal and filtered noise
  covariances and the extra draw before w_t now also by the 2-D test.
- PR body and the corrected issue reply (coin-collectors-analysis
  `work/xfads_fa/rts/pr_body.md`, `issue_reply_joseph_v2.md`; 5bfa046 copies
  in `out/*_5bfa046.md`): the null-space, per-entry and Sterbenz wording, the
  symmetrization with the stress summary, the M-step example's zero lag,
  the new tests and mutants.

## 2026-12-03: Codex verify 195147 of c8b2565: equal pairs kept; subnormal limit, Sterbenz scope and stress wording corrected

- Codex confirmed the 2-D fix, the scalar extremes, the null-space wording,
  the M-step example, the eigenvalue and EM-loop findings and the precision
  rows. Its findings, each reproduced here (coin-collectors-analysis
  `work/xfads_fa/rts/`: `codex195147_cases.py`,
  `out/codex195147_cases_before.txt` at c8b2565 and
  `out/codex195147_cases.txt` after):
  - subnormal regression: two bins, no observations, Q_0 = Q = 2^-126 I,
    F = 1280 [[0, 1], [1, 3]] in float32. The filter recovers Q exactly; P_c
    is already symmetric, [[51, -15], [-15, 5]] in units of 2^-149
    (determinant 30). c8b2565 averages the equal pair to -16 (determinant
    -1) and raises, with one and two trials; 5bfa046 samples;
  - the stress sentence that every one of the 409 trials lost an entry of Q
    was false: configuration 248, trial 9 (D = 3) has ratio 0.705 eps and
    recovers that variance as 3.7253e-9, every diagonal entry nonzero.
    Counted now: 407 of the 409 lose an entry outright (recovered as 0; all
    141 in 2-D, 266 of 268 in 3-D); the other two recover their worst entry
    with relative errors 0.176 and 0.805;
  - the Sterbenz statement was too broad: F = I, P_f = [[2, 1], [1, 2]],
    Q = [[1, -0.75], [-0.75, 1]] gives off-diagonal operands 0.25 and 1, a
    factor 4 apart (that subtraction happens to be exact). It now covers
    only diagonal entries with Q_ii <= (F P_f F')_ii and entries where
    Q = 0;
  - the float32 value 2^-126 + 2^-149 is normal, but its half is not:
    halving it twice and adding gives 2^-126. The bit-for-bit claim now
    requires every entry and its half to be normal.
- Symmetrization (decided by the coordinating agent):
  `torch.where(X == X.mT, X, 0.5 * X + 0.5 * X.mT)` for Q_e and P_c. Entries
  equal to their transpose (the diagonal included) are kept as computed;
  only pairs that differ are averaged. The boolean identity is gone.
  - Against c8b2565 and 67cc41a on the 202 inputs of `sym_bitwise.py`: every
    output equal bit for bit (`out/sym_bitwise_195147.txt`).
  - `precision_e2e.py` (Joseph column now this form): output identical.
  - Workshop, all 8 runs: every saved value equal bit for bit to c8b2565's;
    both comparison logs identical (`out/pt_diff_195147.txt`).
  - Stress (`stress_sym.py`, `out/stress_sym.txt`; c8b2565's log in
    `out/stress_sym_c8b2565.txt`), now five forms; "eye" is c8b2565's,
    "pairs" this commit's. Fails half / avg / mirror / eye / pairs; errors
    over the trials where all five factorize:

    | inputs | trials | fails | Frobenius median, p90 | own metric median, p90 |
    |---|---|---|---|---|
    | precision_e2e, D = 3 | 10,000 | 1 / 1 / 1 / 1 / 1 | 3.11e-4, 0.0139 (all five) | 1.25e-3, 0.0644 (all five) |
    | ill-conditioned, D = 2 | 9,980 | 565 / 565 / 667 / 565 / 565 | 2.02e-5, 6.67e-3 (mirror 2.01e-5, 6.67e-3) | 4.69e-3, 0.995 (mirror 5.35e-3, 0.992) |
    | ill-conditioned, D = 3 | 10,000 | 926 / 926 / 1,168 / 926 / 926 | 2.13e-5, 2.31e-3 (mirror 2.16e-5, 2.32e-3) | 0.0257, 0.998 (mirror 0.0308, 0.998) |

    "pairs" fails exactly where "eye" and both averages fail; the 141 and
    268 trials where it fails and the mirror factorizes are the same as for
    "eye". rts_smoother raised exactly when the inline "pairs" form failed.
- Code comment, PR body and the corrected issue reply: the Sterbenz scope
  (diagonal entries with Q_ii <= (F P_f F')_ii, entries with Q = 0, which
  is every off-diagonal entry for kalman_information_filter; one rounding
  elsewhere, signed off-diagonal entries of a full Q included); the
  symmetrization with the subnormal pair case; the subnormal limit, stated
  once (halving below about 2^-125 can round, so a differing pair's average
  can round and the factorization can fail; with all entries and their
  halves normal the averaging is exact up to the rounding of the sum and,
  in the PR, bit for bit 0.5 X + 0.5 X'); in the PR, the stress sentence as
  measured (held to within tens of percent or lost; 407 of 409 lost
  outright).
- Tests: `test_sampler_float32_subnormal_equal_pair` (Codex's case, one and
  two trials: finite draws). `test_sampler_float32_large_off_diagonal_finite`
  now has an unequal pair, 2e38 and 1.9e38, since an equal pair is kept and
  would not be averaged.
- 48 tests pass (14 in `tests/test_rts_smoother.py`). `mutate.py` has 21
  mutants, all caught (`out/mutate_195147.txt`): c8b2565's eye-only form by
  the subnormal-pair test; `0.5 X + 0.5 X'` everywhere and the subtraction
  now also by it; `0.5 (X + X')` for the differing pairs only (replacing
  "off the diagonal only") by the large off-diagonal test.
