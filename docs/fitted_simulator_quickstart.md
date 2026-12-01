# Fitted simulator quickstart

This guide is for ML researchers who want to train or evaluate EHRDyn’s fitted simulators. It explains how the simulators give rewards and how to use the reward settings from the submitted paper.

## Train and evaluate locally

Run `ehrdyn-icu fitted-simulator --mode train` with a restricted directory you own. The command trains candidate models with different seeds on `source_model_train`, calibrates them only on `source_model_calibration`, and uses `validation` to select among them. It saves checkpoints and profiles in the restricted directory.

You must run `--mode evaluate` only against that same local restricted directory.

## How the fitted simulators give rewards

In version 2.2.0, each task’s configured reward channel determines how the fitted simulator gives rewards by default.

| Tasks | Reward channel | Default reward mode |
| --- | --- | --- |
| Sepsis, acute kidney injury (AKI), heart failure | `terminal_discharge_origin_90d_proxy` | `terminal_once` |
| Respiratory support | `resp_meddreamer_spo2_mbp` | `per_step_head` |
| Shock | `shock_next_mbp_component` | `per_step_head` |

### One reward at the end of an episode

The recorded target is -1 when the fixed rule identifies a recorded death in the 90-day window measured from discharge. It is +1 otherwise. The simulator samples a stand-in for that outcome from the learned reward model. Use that sample only as a model-generated proxy for the recorded outcome.

In `terminal_once` mode, the simulator runs the episode as usual and assigns rewards after it finishes.

1. At the last valid transition, it computes the mean from the reward head, the part of the model that predicts rewards. It uses the current values, masks, recency, and the action input for the chosen setting.
2. It computes the probability of +1 by clipping `(1 + mean) / 2` to [0, 1].
3. It draws a uniform random number with NumPy, seeded by `[seed, 277003]`. The reward is +1 if the draw is below that probability and -1 otherwise.

Earlier valid transitions have reward zero. Rewards after termination are `NaN`. Discounted returns lie in [-1, 1] for discount factors in (0, 1]. Policies that use the same seed for external randomness and the same number of episodes share the terminal random draws, even if their episodes have different lengths.

In the observed-association setting, reward sampling matches the authors’ reference exactly. Other settings use `_condition_action` to prepare the action input, just as they do when simulating the episode. The null-response setting uses zeros. The perturbed-control setting rolls the action’s one-hot vector by one position. The observed and bounded settings use the action’s one-hot vector. Use these settings to compare simulated scenarios only. They cannot estimate causal effects.

The batch field `uncertainty.reward_scale` still reports the scale from the Gaussian reward head. It does not measure uncertainty in the sampled binary reward.

### A reward at each step

In `per_step_head` mode, the learned reward head samples a Gaussian reward at each step using the current values, masks, recency, and the action input for the chosen setting. For respiratory support and shock, the physiological formulas define the recorded targets used for training. The fitted simulator does not apply those formulas to simulated next states.

## Use the reward settings from the submitted paper

The submitted paper and v2.1.1 used `per_step_head` for all fitted tasks, including those that now default to a single reward at the end. The first command runs a quick test on synthetic data with the original sampling settings. The second uses those settings for fitted evaluation.

```bash
ehrdyn-icu fitted-synthetic-smoke \
  --reward-emission-mode per_step_head \
  --output /tmp/ehrdyn-legacy-fitted-smoke.json

ehrdyn-icu fitted-simulator --mode evaluate \
  --constructor-root /private/ehrdyn \
  --restricted-root /private/ehrdyn-fit \
  --reward-emission-mode per_step_head \
  --output /private/ehrdyn-legacy-results --device cpu
```

`--constructor-root` points to the task builder’s output directory. `--reward-emission-mode` overrides the mode for every task evaluated and also applies to `--mode all`.

With the original settings, returns for tasks that now give a single reward at the end can fall outside [-1, 1] and scale with episode length. To reproduce the numbers in the submitted paper, you still need the original credentialed inputs, checkpoints, profiles, seeds, and full run budgets.

## Set the reward mode in Python or JSON

In Python, pass `reward_emission_mode="per_step_head"` to `run_synthetic_smoke` for the quick test on synthetic data or to `evaluate_credentialed` for evaluation with credentialed inputs. When you create a `LearnedSourceSimulator` directly, you must pass `reward_emission_mode` explicitly. It has no default.

The JSON configuration files included for the paper workflow and KDD262 contain `reward_channels`, `reward_emission_modes` keyed by reward channel, and `reward_emission_overrides` keyed by task.

In a copy of the KDD262 configuration, set `"reward_emission_overrides": {"sepsis": "per_step_head"}` to change the mode for sepsis alone. To change it for all three tasks that default to a single reward at the end, map `terminal_discharge_origin_90d_proxy` to `per_step_head` in `reward_emission_modes`.

An unknown mode raises `ValueError`. KDD262 fixes the selected modes in its run specification. The paper workflow saves them in its run records. Policy extensions use the configured simulator for both training and validation.
