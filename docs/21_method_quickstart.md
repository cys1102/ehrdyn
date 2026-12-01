# Shared 21-method quickstart

This guide shows ML researchers how to list EHRDyn’s 21 methods and run quick tests on synthetic or constructed nonclinical data.

## List the 21 methods

You can get the official method list without MIMIC-IV access.

```bash
ehrdyn-icu method-inventory
```

The command returns four arrays: `method_ids`, `fitted_method_ids`, `controlled_method_ids`, and `controlled_ope_policy_ids`. Each contains the same 21 entries in the same order. The checks must stop with an error if any entry is missing, duplicated, out of order, or unknown, or if any entry is a severity method.

## Run the quick tests

You must install the fitted dependency group before running the code for XQL and Dreamer.

```bash
python -m pip install '.[fitted]'
ehrdyn-icu fitted-synthetic-smoke \
  --output build/ehrdyn-fitted-smoke.json
ehrdyn-icu controlled-21-method-smoke \
  --profile aki \
  --environment-seed 171901 \
  --output build/ehrdyn-controlled-smoke.json
```

Both tests run discrete XQL and compact versions of Dreamer V1 to V3 with training seeds 3408, 3411, and 3414. The main Dreamer interface outputs sampled action probabilities from the actor. The tests run and report Dreamer V2 mode only to check how that setting affects results during development. It must be kept out of the method count.

## What the controlled test runs

The controlled test runs the released implementations of the model-free methods, fits transition models, and runs the HGB and policy support code.

All seven transition-model specifications use the same planner. It uses the cross-entropy method (CEM) to search over action sequences. The planning horizon is 4 steps. The planner uses 64 candidates, three iterations, and the eight best candidates as elites. It uses 0.2 smoothing and masks out unsupported actions at every step. It executes only the first action in the chosen sequence.

## What the tests can show

The tests use synthetic or constructed nonclinical data. They check that the code runs, the methods appear in the required order, the probabilities are valid, all six off-policy evaluation (OPE) estimators are covered, and the same source gets the same identifier each time.

The outputs omit scientific return and OPE tables. Do not use these tests to claim that one family of algorithms is better than another, assess clinical policy value, draw conclusions about treatment effects, or claim external validation.
