# Migration from v1.3.0 to v2.0.0

This guide explains what changes in EHRDyn v2.0.0. It is for researchers moving from v1.3.0 or submitting results for v2.0.0.

## What changed

Version 1.3.0 remains a fixed release for evaluating submitted models or policies in environments built for the benchmark. The code calls a submitted model or policy an **entrant**. The evaluation is recursive, meaning each step feeds into the next. Version 1.3.0 and its results stay unchanged.

Version 2.0.0 adds a separate component scorer for electronic health records (EHRs) that require credentialed access. It also adopts `canonical-v2`, the explicitly versioned tool for building the five tasks.

The new version sets fixed identifiers for patient cohorts, actions, rewards, data schemas, and metrics. Earlier results keep the definitions from their own version. The audit history for each version remains under `release/`.

## What v2 results must declare

Every v2 result must declare both `ehrdyn-icu-canonical-v2.0.0` and `ehr-component-scorer-v2.0.0`. EHRDyn rejects submissions that mix v1 and v2.

## What the results can tell you

The limits on claims based on real EHRs stay the same in v2.0.0. You can measure returns directly only in the fitted and controlled simulators. Those returns are for nonclinical research.

The component scorer for credentialed EHRs provides no known policy values or estimates of causal effects. It provides no treatment recommendations or evidence of clinical utility.
