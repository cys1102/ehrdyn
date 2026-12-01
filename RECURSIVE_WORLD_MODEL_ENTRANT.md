# Recursive world-model submissions for controlled environments

This guide shows ML researchers how to test a world model in EHRDyn’s public controlled environments and read the results. The code calls a submitted model an **entrant**.

## What models can receive and predict

A recursive transition model predicts what happens next and uses its predictions to look further ahead. EHRDyn runs submitted models in separate subprocesses and defines the data types for inputs and outputs. It supports point predictions, independent-Gaussian predictions, and Gaussian-ensemble predictions.

Models receive only observations, masks, recency, previous actions, proposed action sequences, and public task metadata.

All 40 simulation mechanisms were created for public development use. Use this workflow only for nonclinical simulation research. Do not use it to reconstruct EHRs, analyze treatment effects, or evaluate clinical policies.

## Run a quick test on synthetic data

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

ehrdyn-icu evaluate-world-model-smoke \
  --entrant world_model_entrant_example/point.json \
  --entrant world_model_entrant_example/gaussian.json \
  --entrant world_model_entrant_example/ensemble.json \
  --output build/world-model-smoke --episodes 8
```

## Run the full validation across 40 environments

```bash
ehrdyn-icu evaluate-world-model-full \
  --entrant recursive_world_model_entrant/entrant.json \
  --output build/world-model-full \
  --forecast-episodes 32 \
  --direct-episodes 512 \
  --ope-datasets 64 \
  --ope-episodes 256 \
  --workers 4
```

The full run writes the following outputs.

- 40 checkpoint records.
- 440 rows for recursive forecasts at different horizons that share a starting point.
- 40 rows for returns measured directly over full simulator episodes.
- 240 summary rows for off-policy evaluation (OPE), grouped by environment and estimator.

## How forecast metrics are calculated

- RMSE and MAE use only observed target values.
- Gaussian NLL and CRPS use the predictive scale reported by the submitted model.
- Cov50/80/90/95 and their corresponding widths use central Gaussian prediction intervals.
- MACE is the mean absolute coverage error across the four fixed nominal coverage levels.
- The area under the risk-coverage curve uses fixed retention levels from 0.1 through 1.0.

## How planning and return evaluation work

`H4` means the planner looks ahead four steps. The benchmark evaluates every selected first action over the full simulator episode.

H4 uses 64 sequences of categorical actions, three iterations, eight top-ranked sequences per iteration, and a smoothing value of 0.2. It masks unsupported actions and executes only the first action of the selected sequence.

The main OPE procedure refits the cross-fitted action-probability denominator and the auxiliary dynamics model separately within each of the 64 independent datasets. Each dataset contains 256 episodes. OPE reports IS, WIS, CWPDIS, DR, WDR, and FQE. It keeps extreme estimates as long as they are finite.
