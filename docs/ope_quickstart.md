# OPE quickstart

This guide is for ML researchers who want to try off-policy evaluation (OPE) in EHRDyn. OPE estimates a policy’s return from logged experience.

## Run quick tests on synthetic data

The quick test in a public controlled environment and the quick test for the fitted simulator both use synthetic data. Each runs all six built-in OPE estimators on the same set of 21 policies.

```bash
python -m pip install '.[fitted]'
ehrdyn-icu fitted-synthetic-smoke \
  --output build/ehrdyn-fitted-smoke.json
ehrdyn-icu controlled-21-method-smoke \
  --profile aki \
  --environment-seed 171901 \
  --output build/ehrdyn-controlled-smoke.json
```

## Estimators and data

The six versioned estimators are IS, WIS, CWPDIS, DR, WDR, and FQE. They follow fixed rules for refitting and bootstrap resampling that use complete episodes. The fitted simulator workflow that requires credentials uses the same six estimators with generated data owned by whoever runs the workflow.

The current release has no interface for running an external estimator in a separate, isolated process.

## Interpret the returns

A return from a fitted simulator shows what the fitted model predicts under the simulated scenario. A return from a controlled environment serves as a synthetic reference. Do not interpret either return as a clinical policy value or a causal effect.
