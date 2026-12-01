# Public entrant method cards

These cards describe EHRDyn’s public reference implementations for ML researchers who want to check how the benchmark’s public interfaces work. The code calls a submitted model or policy an **entrant**.

All implementations below are marked `smoke_only`, meaning they are for quick checks. The paper’s evidence comes from separate models that use restricted data.

## Behavior cloning

`behavior_cloning` counts how often each action was logged in each context in synthetic data. It adds one pseudocount for each supported action and uses the resulting counts to estimate a categorical action distribution. It sees only the values emitted by the environment, masks, recency, and the preceding action.

## Tabular component model with H4 planning

`tabular_component_plus_h4` uses synthetic logged data to estimate rewards and next contexts for each context and action. Its H4 planner uses the categorical cross-entropy method (CEM).

- It makes three updates and considers 64 candidate action sequences per update.
- It uses the eight highest-scoring candidates to update the distribution, with a smoothing value of 0.2.
- It applies a mask at every step to limit choices to supported actions.
- It takes only the first action from the plan, then plans again.

This method serves as a baseline for the public interface. It must not be treated as a clinical policy or as the official implementation of a named external simulator method.

## Quick off-policy evaluation test on repeated synthetic datasets

The bounded scorer provides six off-policy evaluation (OPE) estimators: IS, WIS, CWPDIS, DR, WDR, and FQE. It refits the tables used to estimate behavior and returns for every independent synthetic dataset and within every bootstrap resample. Use this test only to check the implementation. Its output cannot support scientific claims.

## Policy and transition model checks

`history_softmax_reference` and `locf_gaussian_reference` check whether the implementations follow the required input and output rules. Neither serves as a baseline for the paper or as an authoritative reproduction of an external method.

### History-softmax policy

`history_softmax_reference` receives inputs through the isolated JSON Lines (JSONL) interface. It uses only values, masks, recency, past action, and step. It returns a categorical probability distribution over all supported actions. The policy is deterministic and requires no fitting. Its purpose is to check the interface. It does not reconstruct a saved behavior-cloning model.

### LOCF Gaussian transition model

`locf_gaussian_reference` uses observable history to return a point estimate of the mean and a positive predictive scale. It provides no reward or episode-ending predictions, so planning at horizons H1, H4, and H8 is inapplicable by design (NA). The evaluator does not attach arbitrary prediction components for transitions, rewards, or episode endings (`P/R/T`).
