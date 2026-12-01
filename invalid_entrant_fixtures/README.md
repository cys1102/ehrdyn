# Invalid entrant fixtures

This guide is for researchers running tests that check how EHRDyn handles invalid submissions. The code calls a submitted model or policy an **entrant**.

Set `INVALID_MODE` to choose which case `invalid.py` tests.

- `malformed`
- `nonfinite`
- `unsupported`
- `negative`
- `nonnormalized`
- `wrong_dimension`
- `slow`
- `crash`
- `nondeterministic`

Use these examples only for tests. EHRDyn never scores them as submissions.
