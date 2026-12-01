# Entrant failure semantics

This guide is for researchers who submit a model or policy to EHRDyn or interpret its evaluation results. The code calls a submitted model or policy an **entrant**.

## When evaluation stops or reports a problem

- An invalid schema, task hash, benchmark version, action index, probability normalization, or bundle hash stops the run with exit code 2.
- An unsupported method or a missing probability distribution or other probabilistic object is recorded as not applicable (NA) because the quantity is unavailable. These entries must not be replaced with zero uncertainty or with probabilities obtained by smoothing deterministic actions.
- Full evaluations keep nonfinite off-policy evaluation (OPE) values, zero denominators, low effective sample size (ESS), and probability assigned to unsupported actions (unsupported mass) visible in the results.

## What public results can establish

- Passing the public test examples does not show that the results match those from rebuilding the tasks with credentialed MIMIC access. It also does not authorize claims about a policy’s value based on past data.
- If a file or other artifact is marked as restricted or omitted, it cannot be reproduced from the public bundle. A synthetic substitute must never be used to establish a match.

## How submission failures are recorded

The rules for exchanging data with a submission distinguish these failures:

- The submission takes too long (`entrant_timeout`).
- The submission crashes or returns an empty response.
- The response contains malformed JSON.
- The protocol version does not match.
- The action dimensions are incorrect.
- Probabilities are nonfinite or negative.
- Probabilities fail the normalization check.
- The submission assigns probability to unsupported actions.
- The submission behaves nondeterministically.
- A component’s mean or scale fails to meet the requirements.

The combined failure log keeps all of these failures. EHRDyn must not score a fallback policy under the submission’s name.
