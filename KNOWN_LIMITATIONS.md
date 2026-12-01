# Known Limitations

This document explains what EHRDyn results can tell you and where their limits are. It is for researchers who use the benchmark or interpret its results.

## Access to MIMIC-IV and limits of the records

- Access to MIMIC-IV requires credentials. EHRDyn does not redistribute row-level data, information about which records belong to each data split, checkpoints, or arrays derived from MIMIC-IV.
- The analyses of real electronic health records (EHRs) use one database. The data serve development purposes. There is no untouched test set for confirming the findings.
- Each recorded action captures treatment exposure over a time interval. It may reflect changes made during that interval. It does not identify what intervention was assigned or what causal effect it had.
- The records contain no outcomes for policies that were never tried, so they cannot reveal those policies’ returns. Off-policy evaluation (OPE) on recorded trajectories can check whether the data support evaluating a policy and whether estimates agree. The records cannot establish how accurate those estimates are.

## What benchmark results can support

- Returns in simulators fitted to EHRs depend on how the models learned to represent changes in observational records. Those returns may reflect model errors, shifts in the data distribution, and the influence of unmeasured factors on both treatment and outcomes.
- Returns in the controlled environments can be measured directly and are synthetic. Matching selected summary statistics from EHRs does not show that the environments are clinically realistic or that they reproduce how variables are distributed together.
- All 40 controlled environments are public and intended for development. There is no protected final evaluation service.
- Comparisons under a fixed budget apply only to the named implementations that were released. They cannot establish how entire method families perform or how performance behaves as the budget grows without bound.
- Rewards that stand in for outcomes and the short task definitions need further independent clinical review.
- The benchmark does not establish clinical utility, causal benefit, readiness for deployment, fairness, or whether results generalize across sites.

## How simulators fitted to EHRs give rewards

- **Sepsis, acute kidney injury (AKI), and heart failure.** In v2.2.0, the default is `terminal_once`. The simulator gives zero reward before the last valid transition. On that transition, the model gives a single -1 or +1 as a stand-in for the terminal outcome. Discounted returns are in [-1, 1].
- **Rewards in the submitted paper and v2.1.1 for those three tasks.** Both used `per_step_head`. The simulator repeatedly sampled from a Gaussian reward model trained on terminal outcomes. Those returns can fall outside [-1, 1] and depend on episode length.
- **Respiratory support and shock.** These tasks still use `per_step_head`. At each step, the learned reward model samples from a Gaussian distribution using the current values, masks, recency, and the action it is conditioned on. The physiological formulas define the training targets from the recorded data. The simulator does not calculate rollout rewards from the simulated next state.

## Known-effect scenarios and planner comparisons (2.3.0)

The known-effect variant uses a synthetic effect. Its results describe what happens at the stated effect strength. They cannot estimate clinical treatment effects. The variant supports only the setting called the observed regime. Running it on simulators fitted to real EHRs requires credentialed checkpoints. Public tests use synthetic example data.

The benchmark uses released aggregate returns to measure how much planners improve on the persistence planner in the controlled environments. This comparison is called controlled headroom. Recomputing returns for the planner that uses the true simulator dynamics and for the planners that use learned models requires the full controlled evaluation workflow.
