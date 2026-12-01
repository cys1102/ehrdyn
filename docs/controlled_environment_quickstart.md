# Controlled-environment quickstart

This guide is for ML researchers who want to list EHRDyn’s controlled environment definitions and run a quick test on synthetic data.

Use `ehrdyn-icu generate-full-suite` with the released manifest, which lists the environment definitions. Save the generated results in an output directory you control.

The quick test runs the 21 methods in the same fixed order used by the benchmark and runs all six off-policy evaluation (OPE) estimators.

```bash
ehrdyn-icu controlled-21-method-smoke \
  --profile aki \
  --environment-seed 171901 \
  --output build/ehrdyn-controlled-smoke.json
```

OPE in the controlled environments uses the same 21 methods and excludes the severity policy. The quick test only checks that the methods and estimators run.
