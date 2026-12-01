# Canonical-v2 credentialed EHR component scorer

The EHRDyn v2.0.0 component scorer evaluates predictions locally without sending credentialed electronic health record (EHR) data. This guide is for ML researchers who want to run the scorer and understand its results.

## Run the scorer locally

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .

ehrdyn-icu score-ehr-components \
  --output /tmp/ehrdyn_ehr_component_score.json
```

Without `--submission`, the command uses the released synthetic example. Pass `--submission <local-document>` to score your own local document. The document must follow `schemas/ehr_component_submission.schema.json`.

The scorer checks the full 33-feature record, the task’s allowed action range, the number of steps in the forecast, and the prediction format. It also checks the probability that the episode ends (termination probability), the probability used in the denominator for the logged action (behavior denominator), and the probability under the policy being evaluated (target probability).

The scorer writes only the aggregate result defined by `schemas/ehr_component_result.schema.json`.

## Keep data private

Run the scorer inside the authorized environment. Share only the aggregate result, and only after it passes privacy review and meets the result schema.

Do not include identifiers, exact times, free text, data split membership, trajectories, raw rows, credentials, or local paths in any submission you intend to share.

## Read the results

| Prediction type | What the scorer reports |
| --- | --- |
| Point predictions | The scorer marks CRPS, prediction intervals, calibration, and risk-coverage as `Structural N/A` because these metrics do not apply to point predictions. |
| Independent-Gaussian and Gaussian-ensemble predictions | The scorer reports Gaussian CRPS, empirical coverage at 50%, 80%, 90%, and 95%, interval width, MACE, and area under the risk-coverage curve. |

For an ensemble, the scorer combines the average variance within each member with the variance across the members’ predicted means.

To score episode endings, the scorer uses the fixed local termination labels and the submitted termination probabilities.

The following metrics are only for diagnosing the logged data after the fact:

- Action support and overlap
- Negative log-likelihood (NLL) for the behavior denominator
- Effective sample size (ESS) of the importance weights
- Total probability the policy being evaluated assigns to unsupported actions (unsupported target mass)

For each group of results based on real EHRs, the scorer withholds these diagnostics if the group has fewer than 100 distinct patients or fewer than 100 episodes.

Use the results for component scoring only. The scorer provides no planning, direct measurement of return, or known policy value. Its results cannot establish causal effects, treatment benefit, or clinical utility, or support deployment.

## Fixed benchmark settings

- The benchmark is `ehrdyn-icu-canonical-v2.0.0`.
- The evaluator is `ehr-component-scorer-v2.0.0`.
- Each record contains 33 SAFE forecasting features in a fixed order.
- The five tasks are sepsis, respiratory support, shock, acute kidney injury (AKI), and heart failure.
- Decisions occur every four hours. When predictions are fed back in to forecast later steps, the task limits the forecast to at most 10 or 11 steps.
