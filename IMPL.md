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
