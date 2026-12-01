# Paper artifact and benchmark workflows

This repository is the executable artifact for EHRDyn. This guide is for ML researchers who want to run the workflows used for the paper or understand what the public tests verify.

The repository includes a task builder and component scorer for researchers with authorized data access, a workflow for five simulators fitted to electronic health records (EHRs), 40 controlled environments, a shared list of 21 policy specifications, and six off-policy evaluation (OPE) estimators.

## Check the task definitions and methods

```bash
ehrdyn-icu validate-paper-tasks
ehrdyn-icu method-inventory
```

The first command checks the definitions of the five EHR tasks submitted with the paper. These are the default task definitions. The seven files under `configs/tasks/` are available only for compatibility with older versions.

The method lists for the fitted, controlled, and controlled OPE workflows contain exactly 21 methods in the same order. Discrete XQL and compact Dreamer V1 through V3 are adaptations for the benchmark based on source implementations. Dreamer uses sampled actor probabilities as its primary target policy. The Dreamer V2 actor mode is used only during development to check how results depend on that choice. It does not count as an additional method. All three lists exclude the severity rule.

## Run quick public tests on synthetic data

```bash
python -m pip install '.[fitted]'
ehrdyn-icu method-inventory
ehrdyn-icu fitted-synthetic-smoke --output /tmp/ehrdyn-fitted-smoke.json
ehrdyn-icu controlled-21-method-smoke \
  --profile aki \
  --environment-seed 171901 \
  --output /tmp/ehrdyn-controlled-smoke.json
```

The synthetic tests show that the workflow runs end to end. They check that the source simulator can be fitted and run after calibration, that the same methods run in the expected order, that policy probabilities are valid, and that all six OPE estimators are available.

The public 21-method test uses limited run budgets and writes records of whether the checks passed. Reproducing the paper’s full numerical results requires return and OPE tables for all 21 methods across all 40 environments. The synthetic tests do not reproduce the MIMIC-derived results, establish that one family of algorithms performs better than another, or validate a clinical policy.

`generate-full-suite` checks and lists all 40 controlled environment definitions. `evaluate-world-model-full` evaluates one external recursive submission. The code calls a submitted model or policy an *entrant*. The release makes no claim that either command regenerates the paper’s figures or scientific summary tables.

Submitted transition models, policies, and world models each have an isolated interface. The six OPE estimators are built in. There is no isolated interface for submitting an OPE estimator.

## Build and evaluate the MIMIC-IV tasks locally

With authorized access to MIMIC-IV v3.1, you can build the five tasks and get separate data splits for training (`source_model_train`) and calibration (`source_model_calibration`). These splits must have no overlap. Train and calibrate the Gaussian recurrent source simulator, freeze the selected checkpoint, and run the shared policy and OPE workflows. The `--constructor-root` flag points to the task builder’s output directory.

You must keep all outputs in locations you own and outside Git. You must keep all MIMIC-derived outputs in restricted locations. The fitted workflow never publishes MIMIC rows, identifiers, timestamps, arrays, checkpoints, trajectories, or result tables.

```bash
ehrdyn-icu construct-ehr --output /private/ehrdyn
ehrdyn-icu fitted-simulator --mode dry-run --constructor-root /private/ehrdyn --output /tmp/ehrdyn-dry-run.json
ehrdyn-icu fitted-simulator --mode train --constructor-root /private/ehrdyn --restricted-root /private/ehrdyn-fit --output /tmp/ehrdyn-training.json --device cpu
ehrdyn-icu fitted-simulator --mode evaluate --constructor-root /private/ehrdyn --restricted-root /private/ehrdyn-fit --output /private/ehrdyn-results --device cpu
```

## How the fitted simulators give rewards

Release v2.2.0 changes how the fitted simulators give rewards.

- **Sepsis, acute kidney injury (AKI), and heart failure** default to `terminal_once`. The simulator gives zero reward before the last valid transition and NaN after termination. On the last valid transition, it samples a single -1 or +1 as a stand-in for the terminal outcome. Discounted returns lie in [-1, 1] for discounts in (0, 1]. The simulator takes the mean predicted by the reward model for the inputs at the final step and computes the probability of +1 as `clip((1 + mean) / 2, 0, 1)`. It draws the outcome from a uniform random stream seeded by `[seed, 277003]`. In each response setting, the reward model uses the same action conditioning as the simulated trajectory. The observed setting matches the authors’ oracle.
- **Respiratory support and shock** continue to use `per_step_head`. At each step, the learned reward model samples from a Gaussian distribution using the current values, masks, recency, and the action it is conditioned on. The reward formulas based on recorded physiological values provide training targets. The simulator must not apply those formulas to simulated next states.

The submitted paper and release v2.1.1 used `per_step_head` for all fitted tasks. To reproduce that reward behavior with the original inputs and run budgets, append `--reward-emission-mode per_step_head` to the evaluate command above. The same flag works with `--mode all` and `fitted-synthetic-smoke`.

The corrected default neither regenerates nor revises the submitted numerical results. Run records, called *receipts*, save the reward mode selected for each task. The historical paper and release records remain frozen. See [the fitted quickstart](docs/fitted_simulator_quickstart.md).

## Release records

The `release/` directory keeps versioned records of the artifact’s origins and audit checks so researchers can verify the artifact. These records sit outside the benchmark’s public list of tasks and evaluation workflows.
