# Matched methods and off-policy evaluation (OPE) quickstart

This guide is for ML researchers who want to run the same benchmark methods in a quick test on synthetic data or in a simulator fitted to local records.

`ehrdyn-icu fitted-synthetic-smoke` runs the full workflow on a small scale using synthetic data.

With credentialed access, `fitted-simulator --mode evaluate` runs the same 21 methods and six OPE estimators in the locally fitted simulator. The fitted simulators and the controlled environments use exactly the same list of methods. The benchmark excludes severity as a method.

Keep result tables from credentialed runs local for audit use. Do not include them in releases.
