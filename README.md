# EHRDyn

EHRDyn is a benchmark for offline reinforcement learning (RL) from electronic health records (EHRs). It measures the returns of policies learned from logged intensive care data by running them in simulators, since the records contain no outcomes for policies that were never tried.

[Website and leaderboard](https://ehrdyn.github.io) · [Colab quickstart](https://colab.research.google.com/github/cys1102/ehrdyn/blob/main/notebooks/quickstart.ipynb) · [PyPI](https://pypi.org/project/ehrdyn-icu/)

## What's inside

- Five MIMIC-IV intensive care tasks cover sepsis, respiratory support, shock, acute kidney injury, and heart-failure decongestion. Each has a simulator fitted to the records and requires credentialed MIMIC-IV access.
- The 40 public controlled environments have known dynamics and require no credentials.
- The benchmark evaluates 21 policy specifications and six OPE estimators. It reports measured returns, forecast accuracy, and off-policy evaluation (OPE) estimates side by side.

## Who it's for

- **Offline RL researchers** can compare methods by measured return.
- **World-model and forecasting researchers** can check whether better forecasts lead to better planning.
- **OPE researchers** can compare estimated returns with measured returns.
- **Healthcare ML researchers** can see what evaluation based on records can and cannot tell them about a policy.

## Quickstart

Install EHRDyn with Gymnasium support from PyPI.

```bash
pip install "ehrdyn-icu[gym]"
```

Run one step in the public sepsis environment.

```python
import ehrdyn
import gymnasium as gym

env = gym.make("ehrdyn/sepsis-v0", environment_seed=171901)
obs, info = env.reset(seed=0)
action = int(info["action_mask"].nonzero()[0][0])  # first supported action
obs, reward, terminated, truncated, info = env.step(action)
```

Export offline datasets with `ehrdyn-icu export-offline-datasets` and load them with `ehrdyn.load_dataset` as described in [Gymnasium environments and offline datasets](#gymnasium-environments-and-offline-datasets). You can also train a small behavior-cloning policy on CPU in seconds with the [Colab notebook](https://colab.research.google.com/github/cys1102/ehrdyn/blob/main/notebooks/quickstart.ipynb).

## Main results

These results come from simulations. In each environment, we rescale returns so the worst of the four fixed rules has a rescaled return of 0 and the best has 1. The paper calls this rescaled return `R_fix`. We average rescaled returns over the 40 public controlled environments or over the five fitted simulators. Each method’s score is its average rescaled return minus the average rescaled return of one reference rule. The reference is the fixed rule with the highest average in that set.

In the controlled environments, the reference always chooses the lowest treatment intensity (minimum action, average 0.998). In the fitted simulators, it copies the clinicians’ logged choices (behavior policy, average 0.629). A score of 0 means the method ties its reference rule on average.

- Across 40 public controlled environments, planners using the six learned world models scored +0.070 to +0.095. The persistence planner assumes the patient state stays the same and scored +0.091. The same planner scored +0.318 when given the true simulator dynamics.
- Discrete BCQ scored -0.178 in the controlled environments. The other model-free methods and Dreamer V3 also scored below 0.
- We ran the simulators fitted to MIMIC-IV in two settings. One used the standard setup. In the other, actions were given a stronger, specified effect on the simulated state. A method counts as clearly above the reference rule if its 95% interval lies entirely above zero. In the standard setting, no method met that criterion. The persistence planner had the highest score at +0.147 [-0.003, +0.297]. In the stronger-effect setting, 7 methods met the criterion. The single-Gaussian GRU-D planner led at +0.448 [0.364, 0.533].
- No off-policy evaluation (OPE) estimator was best at all three tasks at once. The tasks were keeping error low, producing intervals that contain the true value, and ranking policies correctly.

The 21 policy specifications were:

- **Four fixed rules:** behavior policy, supported random, minimum action, and maximum action.
- **Seven model-free methods:** behavior cloning, Decision Transformer, Discrete BCQ, Discrete CQL, Discrete IQL, a count-blend adapter, and XQL.
- **Seven world-model planners:** persistence and six learned models (HGB residual, deterministic GRU-D, Causal Transformer, categorical RSSM, single-Gaussian GRU-D, and Gaussian ensemble).
- **Three Dreamer versions:** Dreamer V1 to V3.

EHRDyn reports each metric separately and uses no combined score. See the [full leaderboard](https://ehrdyn.github.io).

The package and command-line tool are named `ehrdyn-icu`, and the import names are `ehrdyn` and `kdd2027_benchmark`. Some modules inside `kdd2027_benchmark`, such as `kdd267_controlled`, keep internal names from development versions.

## Gymnasium environments and offline datasets

The 40 controlled environments are public and intended for development. There is no hidden test service. You can run the public workflows and quick tests on synthetic data without MIMIC-IV access.

Install the Gymnasium extra and export logs for one environment.

```bash
python -m pip install 'ehrdyn-icu[gym]==2.4.3'
ehrdyn-icu export-offline-datasets --output offline-datasets --format npz \
  --profiles sepsis --environment-seeds 171901
```

```python
import ehrdyn
import gymnasium as gym
import numpy as np

env = gym.make("ehrdyn/sepsis-v0", environment_seed=171901)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
dataset = ehrdyn.load_dataset("sepsis", 171901, path="offline-datasets")
```

The five environment IDs follow the pattern `ehrdyn/<profile>-v0`. The profiles are `sepsis`, `respiratory`, `shock`, `aki`, and `heart_failure`. Public environment seeds range from 171901 to 171908. The default is 171901.

- The observation dictionary contains `observations`, `mask`, `recency`, `previous_action`, and `step`. Observations and recency use float32.
- Actions come from the environment’s discrete action space. `info["action_mask"]` shows which actions are supported. An unsupported action raises `ValueError`.
- Both an early ending and reaching the benchmark’s step limit set `terminated=True`. The final observation contains zero values, an empty mask, incremented recency, and the last action.

The export command defaults to NPZ and includes all 40 environments. Each environment has a 128-episode training log, a 64-episode validation log, and eight 256-episode OPE logs. Use `--episodes` to limit each dataset for a quick test. Setting a limit of N episodes draws a different random sample from the first N episodes of the full export. Use the full export for comparisons.

NPZ arrays keep padded rows and include a `valid` mask that identifies real rows. `load_dataset` defaults to `role="train"`. Use `role="validation"` for the validation log. For an OPE log, use `role="ope"` and set `dataset_index` from `0` through `7`.

For `--format minari`, install `ehrdyn-icu[datasets]`. It includes Minari with HDF5 support and Pillow. The loader returns a `MinariDataset`. Minari episodes store valid transitions and a final observation with an empty mask. For action `t`, look in `episode.infos` at index `t + 1` for the generator’s stand-ins for the next observation and the probabilities used to log the actions.

Training and validation seeds come from [`kdd267_controlled._build_groups`](https://github.com/cys1102/ehrdyn/blob/main/src/kdd2027_benchmark/kdd267_controlled.py). OPE seeds come from [`full_suite.dataset_seed`](https://github.com/cys1102/ehrdyn/blob/main/src/kdd2027_benchmark/full_suite.py), which `run_full_ope` uses.

The quickstart notebook uses NumPy and Gymnasium. Install notebook tools separately. [Quickstart notebook](https://github.com/cys1102/ehrdyn/blob/main/notebooks/quickstart.ipynb)

## Submit a model or policy

The code calls a submitted model or policy an **entrant**. A policy chooses an action. A transition model predicts what happens next. Transition models, policies, and world models submitted for evaluation run in separate subprocesses.

### Evaluate a policy or world model in public environments

The benchmark measures return by running the policy in a fixed synthetic simulator. The public workflow uses released synthetic simulators and example data. Run a short test with the following command.

```bash
ehrdyn-icu evaluate-world-model-smoke \
  --output build/world-model-smoke \
  --episodes 8
```

By default, the command runs three installed examples that make point, Gaussian, and ensemble predictions. Pass one or more `--entrant` arguments to use your own submissions in place of all three examples. The examples show how to submit a model and are excluded from the scientific leaderboard. See the guide for the full 40-environment workflow. [RECURSIVE_WORLD_MODEL_ENTRANT.md](https://github.com/cys1102/ehrdyn/blob/main/RECURSIVE_WORLD_MODEL_ENTRANT.md)

### Score next-observation predictions

For the credentialed MIMIC-IV v3.1 tasks, the component scorer checks next-observation predictions against recorded next observations and logged trajectories. It accepts point predictions, independent-Gaussian predictions, and Gaussian-ensemble predictions.

Where defined, the scorer summarizes forecast accuracy, calibration, prediction intervals, episode endings, action support, effective sample size (ESS), and whether the data allow evaluation.

```bash
ehrdyn-icu score-ehr-components \
  --output build/ehr-component-score.json
```

The command uses an installed synthetic submission by default. An explicit `--submission` path always overrides that example. [EHR_COMPONENT_SCORER.md](https://github.com/cys1102/ehrdyn/blob/main/EHR_COMPONENT_SCORER.md), [SCHEMA_VALIDATION.md](https://github.com/cys1102/ehrdyn/blob/main/SCHEMA_VALIDATION.md), [CANONICAL_SERIALIZATION.md](https://github.com/cys1102/ehrdyn/blob/main/CANONICAL_SERIALIZATION.md)

## Off-policy evaluation

Off-policy evaluation (OPE) estimates a policy’s return from logged experience. For each fixed policy, EHRDyn compares that estimate with the return measured by running the policy directly in the simulator.

You can run OPE in the public controlled environments or run a quick test on synthetic data. The full workflow for simulators fitted to MIMIC-IV requires credentials. EHRDyn includes six versioned, built-in Python estimators. The current release has no public interface for submitting an estimator or running one through an isolated subprocess with a defined input and output format. [OPE_CONTRACT.md](https://github.com/cys1102/ehrdyn/blob/main/OPE_CONTRACT.md)

### Try all 21 policies and six OPE estimators

Install the fitted dependency group and run these short public checks.

```bash
python -m pip install '.[fitted]'
ehrdyn-icu method-inventory
ehrdyn-icu fitted-synthetic-smoke \
  --output build/ehrdyn-fitted-smoke.json
ehrdyn-icu controlled-21-method-smoke \
  --profile aki \
  --environment-seed 171901 \
  --output build/ehrdyn-controlled-smoke.json
```

Each check runs all 21 named methods in a fixed order and runs all six OPE estimators. The controlled OPE workflow uses exactly those same 21 methods, with no exception for a severity rule.

These nonclinical capability checks show that the methods run. Their outputs cannot establish returns, rankings, or whether one family of algorithms performs better than another. Reproducing the paper’s full numerical summaries of returns and OPE requires the full evaluation across 21 methods and 40 environments. `generate-full-suite` lists the controlled environment definitions, and `evaluate-world-model-full` evaluates one external submission. The bundled paper result tables require more than either command performs. [21-method quickstart](https://github.com/cys1102/ehrdyn/blob/main/docs/21_method_quickstart.md)

## Build the MIMIC-IV tasks locally

With authorized access to MIMIC-IV v3.1, you can rebuild the five EHR tasks from the official flat files. Run the credentialed workflow only in an authorized environment you control. Keep all restricted inputs and outputs local. Set the data path through the required environment variable to keep the path out of shell history.

```bash
python -m pip install '.[credentialed]'
export AUTHORIZED_MIMICIV_3_1_ROOT='<authorized MIMIC-IV v3.1 directory>'
ehrdyn-icu construct-ehr --output '<new private output directory>'
```

The command checks all 14 required input tables and rebuilds the five patient cohorts. It assigns patients to data splits in a repeatable way, fits preprocessing on training data only, and writes separate modeling arrays for each split to a restricted local directory. Use `--aggregate-only` to check that the tasks build without writing the modeling arrays.

The authors’ reference run took about 2 hours 8 minutes, reached a peak of 81.3 GiB of resident memory, and used 32.3 GiB of temporary disk space. [CREDENTIALED_CONSTRUCTOR.md](https://github.com/cys1102/ehrdyn/blob/main/CREDENTIALED_CONSTRUCTOR.md), [MIMIC_ACCESS.md](https://github.com/cys1102/ehrdyn/blob/main/MIMIC_ACCESS.md)

### Evaluate in simulators fitted to MIMIC-IV

The full workflow measures return by running a named policy or a submitted implementation that predicts the next state in a fixed simulator fitted to observational records. The quick public test uses synthetic data. The paper artifact guide describes how to run the workflow used for the paper. [PAPER_ARTIFACT.md](https://github.com/cys1102/ehrdyn/blob/main/PAPER_ARTIFACT.md)

### How the fitted simulators give rewards

- **Sepsis, acute kidney injury (AKI), and heart failure** default to `terminal_once`. The simulator gives zero reward before the last valid transition. On that transition, it samples a single -1 or +1 as a stand-in for the terminal outcome. Discounted returns are in [-1, 1].
- **Respiratory support and shock** use `per_step_head`. At each step, a learned reward model samples from a Gaussian distribution using the current values, masks, recency, and the action it is conditioned on. It uses no formula based on the simulated next state.

Release v2.1.1 and the submitted paper used `per_step_head` for all fitted tasks. To select that behavior, pass `--reward-emission-mode per_step_head` to `fitted-simulator --mode evaluate` or `fitted-synthetic-smoke`. [Fitted simulator quickstart](https://github.com/cys1102/ehrdyn/blob/main/docs/fitted_simulator_quickstart.md), [CHANGELOG.md](https://github.com/cys1102/ehrdyn/blob/main/CHANGELOG.md)

## Known-effect simulators and checks (2.3.0)

This simulator variant removes learned associations with actions from the fixed transition model and from the part of the model that predicts rewards or outcomes. It replaces action inputs, including past actions, with the calibrated overall action distribution. It then adds a specified effect through the state update, which uses standardized values. The effect is synthetic. The results describe what happens under the chosen effect strength and cannot estimate clinical treatment effects.

You need credentialed checkpoints to run this variant on simulators fitted to MIMIC-IV.

```bash
ehrdyn-icu fitted-simulator \
  --mode evaluate \
  --constructor-root CONSTRUCTOR_ROOT \
  --restricted-root RESTRICTED_ROOT \
  --output OUTPUT_DIR \
  --known-effect-gamma 0.3 \
  --state-update-weights upper \
  --ope-denominator exact_behavior \
  --ope-episodes 1024
```

The public quick test uses synthetic example data.

```bash
ehrdyn-icu fitted-synthetic-smoke \
  --output OUTPUT_DIR \
  --known-effect-gamma 0.3 \
  --ope-denominator exact_behavior \
  --ope-episodes 64
```

Set the effect strength to zero to check the no-effect case.

```bash
ehrdyn-icu fitted-synthetic-smoke \
  --output OUTPUT_DIR \
  --known-effect-gamma 0
```

- `--known-effect-gamma` turns on the variant and sets the effect strength. Omitting it runs the paper’s simulator unchanged. The default delay is 0.
- `upper` and `default` are two named options for `--state-update-weights`. If you leave out the flag, the variant uses `upper`. This option gives the previous state a weight of 0.85 and the learned change a weight of 0.40, or 0.30 for AKI. The option named `default` reproduces the weights of the paper’s reference simulator, with 0.55 for the previous state and 0.20 for the learned change.
- Both `terminal_once` and `per_step_head` are supported only in the observed regime, the setting referred to as “observed” in the benchmark.
- The OPE denominator uses the probabilities of actions in the logs. `crossfit_stronger` re-estimates those probabilities as in the paper. `exact_behavior` uses the simulator’s known logging probabilities. `--ope-episodes` sets the number of episodes in the logged dataset. The paper uses 256. The run records save the known-effect settings, the denominator choice, and the dataset size.

The Python function is `known_effect_simulator(simulator, task_name, gamma=0.3, delay=0, weights="upper")` in `kdd2027_benchmark.fitted.known_effect`. Its `oracle_policy` chooses the supported action closest to the target treatment intensity for the current state. Its `anti_oracle_policy` chooses the farthest. Both serve as reference policies with access to the simulator’s target. `mixture_policy` lets you combine policies.

The module `kdd2027_benchmark.fitted.known_effect_diagnostics` provides three checks.

- `null_check` verifies that gamma = 0 gives identical episodes for every policy when the runs share the same random draws.
- `designed_policy_test` mixes the behavior policy with the oracle or anti-oracle policy. For each OPE denominator, it uses fresh logged datasets and compares the estimates with returns measured by running the policies directly.
- `summarize_designed_policy_test` reports how signed estimation error changes with the true return difference from the behavior policy, expressed as a slope. It also reports an interval from resampling datasets and the errors at the two extreme mixtures.

### Compare planners with persistence in controlled environments

Use the released aggregate returns to see how much planners improve on the persistence planner.

```bash
ehrdyn-icu controlled-dynamics-headroom
```

For each profile, the command reports two differences in return on the scale set by the fixed rules. It subtracts persistence from the true-model planner that uses only history, and it subtracts persistence from the best learned planner. The table covers the four fixed rules, the true-model planner, and seven transition-model planners across all 40 public development environments. Recomputing planner returns requires the full controlled pipeline.

## Install from source and run the tests

EHRDyn requires Python 3.11, 3.12, or 3.13. `uv.lock` fixes the dependency versions. The base install supports the public command-line tool, component scorer, controlled environments, and quick tests for model or policy submissions. The default files are included in the installed package, so the command-line examples in the first block can run outside the repository once installation finishes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .

ehrdyn-icu --help
ehrdyn-icu --version
ehrdyn-icu validate-paper-tasks
ehrdyn-icu validate-schemas
ehrdyn-icu method-inventory
ehrdyn-icu score-ehr-components \
  --output build/ehr-component-score.json
ehrdyn-icu generate-full-suite \
  --output build/controlled-suite.csv
ehrdyn-icu evaluate-world-model-smoke \
  --output build/world-model-smoke \
  --episodes 8
```

`ehrdyn-icu --version` and the package metadata report `2.4.3`.

`validate-paper-tasks` checks the five task definitions used by default for the paper. The seven JSON files in `configs/tasks/` preserve older definitions of how actions are grouped for compatibility. Check them explicitly with the following command.

```bash
ehrdyn-icu validate-config --config-dir configs/tasks
```

Install the test extra before running the complete test suite from a source checkout. It includes `pandas` for tests that build the five tasks from synthetic data, along with the fitted simulator dependencies for regression tests covering all 21 methods.

```bash
python -m pip install '.[test]'
python -m unittest discover -s tests
ehrdyn-icu scan-release --root .
ehrdyn-icu verify-checksums --root .
git diff --check
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Code for the benchmark, task builder, scorer, input and output formats, submission interfaces, planners, and evaluation. |
| `configs/` | Fixed definitions for tasks and synthetic environments. |
| `schemas/` | Draft 2020-12 schemas that define valid inputs and outputs. |
| `fixtures/` and `invalid_entrant_fixtures/` | Synthetic examples of valid and invalid inputs. |
| `dictionaries/`, `task_cards/`, and `submission/` | Public descriptions of the benchmark’s formats and requirements. |
| `tests/` | Tests of formats, scoring, submissions, privacy, and replay. They use only synthetic data. |

## Data use and limits

Access to MIMIC-IV requires PhysioNet credentials. EHRDyn does not redistribute MIMIC-IV. The task builder runs only in an authorized local environment and publishes no scientific results derived from MIMIC-IV. [MIMIC_ACCESS.md](https://github.com/cys1102/ehrdyn/blob/main/MIMIC_ACCESS.md), [KNOWN_LIMITATIONS.md](https://github.com/cys1102/ehrdyn/blob/main/KNOWN_LIMITATIONS.md), [ETHICS_AND_MISUSE.md](https://github.com/cys1102/ehrdyn/blob/main/ETHICS_AND_MISUSE.md)

Use EHRDyn for nonclinical research on forecasting, building policies in simulators, measuring returns directly in simulators, and checking how well OPE recovers those returns.

Do not use EHRDyn to recommend treatment, estimate causal effects, or claim that a patient would have benefited from a different treatment. Do not use it for clinical deployment or autonomous decisions.

## Citation

Citation details are in [CITATION.cff](https://github.com/cys1102/ehrdyn/blob/main/CITATION.cff). The repository is <https://github.com/cys1102/ehrdyn>.
