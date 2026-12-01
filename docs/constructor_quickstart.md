# Constructor quickstart: Build the EHR tasks locally

This guide is for ML researchers with authorized access to MIMIC-IV v3.1 who want to build the EHRDyn tasks locally.

1. Set `AUTHORIZED_MIMICIV_3_1_ROOT` to an authorized local MIMIC-IV v3.1 directory.
2. Run `ehrdyn-icu construct-ehr --output <private-dir>`.

Use `--aggregate-only` to get a summary that is safe to share.

To use simulators fitted to MIMIC-IV, you need the private data archives for each role and `simulator_role_receipt.json`.
