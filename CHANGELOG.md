# Changelog

## 2.4.3

- Rewrote 24 user-facing documents in plain language, following the approach used for the README in 2.4.2.
- Rewrote the top-level guides, `docs/` quickstarts, `entrant/` submission documents, and example READMEs, preserving all commands, paths, field names, numbers, and requirements.

## 2.4.2

- Rewrote the README in plain language, starting with the quickstart and results before covering datasets, model and policy submission, OPE, credentialed MIMIC-IV sections, known-effect simulators, and tests.
- Explained technical terms where they first appear.
- Clarified that each score is compared with one reference rule, the fixed rule with the highest average score. This is the minimum-action rule in controlled environments and the behavior policy in fitted simulators.
- Left the code, environments, and results unchanged.

## 2.4.1

- Rewrote the README opening for new readers. It now leads with installation from PyPI, a Gymnasium example, and results.
- Made README links absolute so they work on PyPI.
- Updated the notebook to install from PyPI.
- Added a GitHub Actions workflow that publishes releases to PyPI.
- Code, environments, and results are unchanged.

## 2.4.0

- Register five Gymnasium IDs for the 40 public controlled environments.
- Export public train, validation, and OPE behavior logs to NPZ or Minari.
  The `datasets` extra installs Minari with HDF5 support and Pillow.
- Add a CPU quickstart notebook with an offline behavior cloning example.
- Add package metadata for wheel and source distribution builds.

## 2.3.0

The EHR-fitted simulators now offer a known-effect variant in `kdd2027_benchmark.fitted.known_effect`. It replaces every action input to the frozen transition model and reward/outcome head, including action history, with the calibrated action marginal. Natural history and rewards therefore carry no action association. The only action pathway is a specified effect added to the standardized state update. This effect is a benchmark specification, not an estimate of a clinical treatment effect.

`KnownEffectSimulator` subclasses `LearnedSourceSimulator`. The factory is `known_effect_simulator(simulator, task_name, gamma=0.3, delay=0, weights="upper")`. The effect is `gamma * g(a_{t-L}, x_t) * d`, where `d` is the unit direction of increasing reward-head mean, excluding binary features. For state index `s`, the target action intensity is `tau(s) = clip(0.5 - s/4, 0, 1)`, and `g = 1 - 2 |intensity(a) - tau(s)|` lies in [-1, 1]. The innovation weight is reduced to keep the variance budget at 1. The optional delay `L` defaults to 0.

The variant defaults to `upper` state-update weights and an effect strength of 0.3. The `default` weights use persistence 0.55 and learned change 0.20, matching the paper's reference. The `upper` weights use persistence 0.85 and learned change 0.40, or 0.30 for AKI, as the pooled data-informed calibration bracket. The variant supports `terminal_once` and `per_step_head` in the observed regime only.

`oracle_policy` selects the supported action closest to the target intensity, and `anti_oracle_policy` selects the farthest. Both are privileged references. `mixture_policy` is also available. At gamma = 0, every policy returns identical episodes under common random numbers, and rewards do not depend on the action taken.

`kdd2027_benchmark.fitted.known_effect_diagnostics` adds `null_check` for the gamma = 0 identity, plus `designed_policy_test` and `summarize_designed_policy_test`. The designed-policy test evaluates mixtures of behavior toward the oracle, whose true value rises, or toward the anti-oracle, whose true value falls. It uses direct-rollout truth and fresh logged datasets under each off-policy evaluation (OPE) denominator. The summary reports the slope of signed error on the true value difference from behavior, a dataset-bootstrap interval, and errors at the two extreme mixtures.

`fitted-simulator` and `fitted-synthetic-smoke` now accept `--known-effect-gamma`, `--known-effect-delay`, `--state-update-weights {default,upper}`, `--ope-denominator {crossfit_stronger,exact_behavior}`, and `--ope-episodes N`. The denominator selects re-estimated logging probabilities as in the paper or the simulator's known logging probabilities. The paper uses 256 OPE episodes. Receipts record the known-effect settings, denominator, and dataset size. Without `--known-effect-gamma`, the paper's simulator is used unchanged.

`ehrdyn-icu controlled-dynamics-headroom [--returns CSV]` and `kdd2027_benchmark.controlled_headroom.dynamics_headroom` report planner headroom from `release/v2.3.0/controlled_planner_returns.csv`. This aggregate table contains per-environment mean returns for the four controls, the history-only true-model planner, and seven transition-model planners across the 40 public development environments. On the control-scaled return, the true-model planner minus persistence and the best learned planner minus persistence are respectively 0.792 / 0.159 for AKI, 0.172 / 0.000 for HF, 0.170 / 0.030 for sepsis, 0.003 / 0.007 for respiratory, and -0.003 / -0.001 for shock. In heart failure, every transition-model planner, including persistence, returned the same value, so the learned gap is 0.

Existing command defaults, the paper's simulators, reward modes, and reported tables remain unchanged. The 2.2.0 reward-contract tests still pass.

## 2.2.0

The EHR-fitted simulator sampled its reward head at every active step, including
for sepsis, AKI, and heart failure. Those heads are trained only on terminal
reward cells. Repeated Gaussian samples summed terminal-outcome proxies,
allowing discounted returns outside [-1, 1] and dependence on episode length.
Release v2.1.1 and the submitted paper used this `per_step_head` behavior.

The packaged reward-channel configuration now selects `terminal_once` for
sepsis, AKI, and heart failure. After the unchanged rollout, the final valid
current context supplies the reward-head mean. The simulator clips
`(1 + mean) / 2` to [0, 1] and draws one -1 or +1 outcome using an independent
NumPy uniform stream seeded by `[seed, 277003]`. Earlier valid rewards are zero;
post-termination rewards remain NaN. Fitted discounted returns under
`terminal_once` lie in [-1, 1] for discounts in (0, 1]. The outcome is a sampled
model-implied proxy, not a newly observed death or a causal treatment effect.

All response regimes use the rollout's `_condition_action` rule for the final
reward context. Observed-association behavior matches the authors' reference
rule exactly. The Gaussian head scale remains a head diagnostic in the batch's
uncertainty arrays; it is not the uncertainty of the binary emitted reward.

Respiratory support and shock retain `per_step_head`. Their fitted rewards are
learned Gaussian samples on current values, masks, recency, and conditioned
action, not the stated physiological formulas evaluated on simulated next
states. Those formulas define the recorded training targets.

Users can explicitly select `per_step_head` for any task through configuration
or `--reward-emission-mode per_step_head`. This preserves the v2.1.1 sampler for
submitted-number reproduction and sensitivity analysis; full numerical
reproduction still requires the original credentialed inputs and run budgets.
Frozen historical release receipts and paper identities remain unchanged.

API change: `LearnedSourceSimulator` now requires the keyword-only argument
`reward_emission_mode` (`"terminal_once"` or `"per_step_head"`). Code that
constructs the simulator directly must pass it; omitting it raises a
`TypeError`. `resolve_reward_emission_mode(config, task_name, override)` returns
the explicit override, then any per-task `reward_emission_overrides` entry, then
the mode configured for the task's reward channel.
