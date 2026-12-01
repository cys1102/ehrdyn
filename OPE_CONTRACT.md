# Off-policy evaluation in EHRDyn

This guide is for researchers who use or interpret off-policy evaluation (OPE) in EHRDyn. OPE estimates a policy’s return from logged experience.

## What EHRDyn checks

- **Real electronic health records (EHRs).** OPE checks how well the logged actions support the policy being evaluated over a sequence of decisions. It also checks whether estimators agree. The return of a policy that was never run is unknown.
- **Fitted and controlled simulators.** EHRDyn runs each fixed policy directly in the simulator. The measured return serves as a reference for checking how closely the estimators recover it.

Neither use estimates what would have happened to patients under a different policy.

## Checks on real EHR data

The workflow that requires credentials fits a behavior policy on training data to estimate the probabilities of the logged actions. It uses a separate set of historical data for development to check how well those actions support the policy being evaluated.

The workflow reports calibration, trajectory importance weights, effective sample size (ESS), whether the estimators can produce numerical results, and how closely they agree. Treat disagreement as a warning. The correct policy value remains unknown when estimators disagree.

In the calculation below, `a_it` is the logged action, `h_it` is the history, `pi_e` is the policy being evaluated, and `pi_b` is the fitted behavior policy.

```text
rho_it = pi_e(a_it | h_it) / max(pi_b(a_it | h_it), 1e-12)
w_i,t  = product_{j=0}^t rho_ij
ESS    = (sum_i w_i,H)^2 / sum_i w_i,H^2
```

The full report includes the task, the rules for actions and rewards, and the policy being evaluated. It identifies the behavior probabilities used in the denominator, the evaluation horizon, any clipping, the estimator, and what unit the bootstrap resamples. It also reports ESS, how concentrated the weights are, and whether a numerical result was available.

## How well estimates match measured simulator returns

The benchmark evaluates the same 21 fixed target policies that it compares by measured return. It uses six estimators.

- Importance sampling (IS)
- Weighted importance sampling (WIS)
- Consistent weighted per-decision importance sampling (CWPDIS)
- Doubly robust estimation (DR)
- Weighted doubly robust estimation (WDR)
- Fitted Q evaluation (FQE)

Each estimator uses logged simulator datasets that are separate from the data used to develop the policies and from the runs used to measure returns directly. The benchmark refits the behavior and nuisance models for each dataset and each bootstrap replicate. The target value is the return measured by running the fixed policy for full episodes in the simulator.

The main metrics are:

- Mean absolute error (MAE) in estimated policy values.
- Empirical coverage of nominal 90% intervals, or how often those intervals contain the measured return.
- How well the estimates recover the policy ranking based on measured returns.
- Effective sample size (ESS).
- How well the logged data support the policy.
- Whether the estimators can produce numerical results.

The fitted and controlled simulators use different natural ranges to rescale errors. You must not compare their errors as if they shared a clinical scale.

## What simulator results can show

Low OPE error shows that the estimator can recover measured returns only under the stated rules of the simulator and the stated way the data were generated. It cannot establish accuracy on historical EHR data, causal treatment benefit, or suitability for clinical deployment.

EHRDyn designates no single OPE estimator as the best across the benchmark.
