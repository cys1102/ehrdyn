# Recursive world-model entrant example

This example shows ML researchers how to submit a world model to EHRDyn and run a quick test on synthetic data. The code calls a submitted model or policy an **entrant**.

## Run the quick test

From a clean install, run this test on two profiles.

```bash
ehrdyn-icu evaluate-world-model-smoke \
  --entrant world_model_entrant_example/point.json \
  --entrant world_model_entrant_example/gaussian.json \
  --output build/ehrdyn-world-model-smoke --episodes 8
```

## Prediction types and metrics

Three JSON files show the supported prediction types.

| File | Prediction type |
| --- | --- |
| `point.json` | Point predictions |
| `gaussian.json` | Gaussian predictions |
| `ensemble.json` | Ensemble predictions |

Models that make point predictions are eligible for RMSE and planning. CRPS, coverage, interval width, MACE, and risk-coverage area are marked as not applicable for this prediction type (structural NA).

## How the model communicates with EHRDyn

The submitter owns the example code. It imports no benchmark model. It exchanges messages using `kdd235a.runtime.v1` in JSON Lines (JSONL) format, with one JSON object per line.

The example initializes the model and acknowledges load or fit requests. It predicts one step ahead and uses its own predictions to continue a rollout, taking the action at each step into account. It also returns the full set of action probabilities for the policy.

## What the evaluator shares and records

The evaluator passes only observable history, masks, recency, previous actions, public task metadata, supported actions, and deterministic seeds. Submissions never receive latent state, subtype, future observations, true value, or final returns.

The submitter keeps ownership of the checkpoints. The evaluator records only their declared identity.

## How EHRDyn isolates submitted code

EHRDyn runs submitted code in its existing subprocess sandbox. If the sandbox cannot start, EHRDyn blocks execution by default. Submissions on Linux require `bubblewrap`. Use `EHRDYN_ALLOW_UNSANDBOXED_ENTRANT=1` only for controlled local tests. Public runs require sandbox isolation.
