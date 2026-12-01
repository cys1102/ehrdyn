# Ethics and Misuse Boundary

This document explains what EHRDyn is designed to evaluate and which uses are prohibited or unsupported. It is for researchers who build the intensive care tasks or use the benchmark to evaluate models, policies, or off-policy evaluation methods.

## Intended use

- Rebuild the five intensive care task interfaces in a repeatable way using credentialed access.
- Evaluate how well models predict what happens next, how well their predictions are calibrated, which measurements are missing, and how much support the data provide for evaluation over time.
- Evaluate policies and world models for nonclinical research by running them directly through the released interfaces for fitted or controlled simulators.
- Check off-policy evaluation (OPE) estimators against reference returns measured by running policies directly in the simulators.
- Compare named implementations under the benchmark’s fixed requirements to understand how they behave.

## Prohibited or unsupported use

- Recommending treatments or supporting clinical decisions.
- Estimating causal treatment effects or whether a patient would have benefited from a different treatment.
- Presenting a policy optimized in a simulator as evidence of patient benefit or as a treatment recommendation.
- Using the benchmark for autonomous treatment selection, triage, or deployment.
- Re-identifying people, carrying out linkage attacks, inferring whether someone is in the dataset, or reconstructing data.
- Redistributing MIMIC-IV rows, credentials, or restricted materials derived from the data.

## Limits on interpreting results

The benchmark treats clinical actions as exposures observed in the records. The actions it observes reflect illness severity, clinician judgment, what was documented, and which actions the data cover. You must not interpret better forecasts as evidence that an action improves an outcome.

Returns from fitted simulators reflect what the model predicts based on observational records. Returns from controlled environments come from synthetic simulations. Neither type of return measures what would have happened to patients under a different treatment policy.
