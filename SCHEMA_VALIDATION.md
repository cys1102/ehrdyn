# Released schema validation

This guide explains how EHRDyn checks JSON inputs and outputs. Use it when preparing a submission, generating an aggregate report, or working with the EHR component scorer.

## What EHRDyn checks

All released schemas use JSON Schema Draft 2020-12. EHRDyn validates them with `jsonschema==4.26.0` before use.

EHRDyn checks the entire JSON document against its schema before checking what the values mean. The schema is the authority on which fields are required, what types they must have, which values are allowed from a list (`enum`), and which values must match a fixed value (`const`). It also sets patterns, bounds, and rules for extra fields.

EHRDyn then checks that the task identifiers, task configuration hashes, hashes of the features in order, and representations of actions and timing match the task. It also checks that tracks are allowed, metric identifiers are unique, and observed counts are consistent.

## Which command or function uses each schema

| Released schema | Command-line command or check | Python function |
| --- | --- | --- |
| `schemas/leaderboard_submission.schema.json` | `validate-submission` | `validate_submission` |
| `schemas/transition_submission.schema.json` | `validate-transition-submission` | `validate_transition_submission` |
| `schemas/aggregate_metrics.schema.json` | `aggregate-report` | `write_aggregate_report` |
| `schemas/ehr_component_submission.schema.json` | `score-ehr-components` | `score_submission` |
| `schemas/ehr_component_result.schema.json` | Check of the scorer's output | `validate_instance` |

## Run the checks

If validation fails, EHRDyn reports the location in the JSON document, the schema keyword for the rule that failed, and a short message. The format is `JSON pointer [failed keyword]: concise message`.

```bash
uv sync --frozen
uv run ehrdyn-icu validate-schemas --schema-dir schemas
uv run ehrdyn-icu validate-submission \
  --submission submission/leaderboard_submission_template.json \
  --config-dir configs/tasks
uv run ehrdyn-icu validate-transition-submission \
  --submission fixtures/transition_submission_small.json \
  --config-dir configs/tasks
uv run ehrdyn-icu score-ehr-components \
  --output /tmp/ehrdyn_ehr_component_score.json
```
