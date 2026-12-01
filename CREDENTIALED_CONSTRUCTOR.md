# Build the five EHRDyn tasks with authorized MIMIC-IV access

This guide is for researchers who need to rebuild EHRDyn’s five electronic health record (EHR) benchmark tasks. You must run the build command in an authorized MIMIC-IV v3.1 environment.

## Run the build

```bash
export AUTHORIZED_MIMICIV_3_1_ROOT='<authorized MIMIC-IV v3.1 directory>'
ehrdyn-icu construct-ehr --output '<new private output directory>'
```

## Output files and privacy

The command creates the new output directory with permission mode `0700`. A receipt is a report that the command writes during the build. The directory contains these outputs by default.

- `aggregate_receipt.json`
- Aggregate reports on streaming, resource use, exclusions, and respiratory filtering
- `source_encoding_view.json`
- `private_arrays/<task>.<role>.restricted.npz`

Use `--aggregate-only` to write only the aggregate reports and skip the private array archives. The command never checks the build against hidden counts from the paper.

The private archives contain no subject or stay identifiers. You must still keep data split membership and row-level trajectories restricted. Each private archive contains the following.

- State values, observation masks, and recency
- Histories with missing values filled using only past observations and training medians, and normalized histories
- Actions, rewards, and reward masks
- Termination flags, continuation flags, and valid-step masks
- Next-state targets and target-observation masks
- Episode order and transition order
- Preprocessing statistics fitted only on training data and the feature index

## Runtime and storage

The authors’ MIMIC-IV v3.1 build took 2 hours 8 minutes on the tested workstation. It reached a peak of 81.3 GiB of resident memory and used 32.3 GiB of temporary disk space. Runtime varies with storage and available memory. Allow extra disk space for the private output archives.

## Fixed task and data-processing rules

### Episode timing and data splits

The build uses MIMIC-IV v3.1. Each time step is four hours. Each episode covers the 24 hours before and the 48 hours after the event that defines its timing, called the task anchor.

The three data splits are train, validation, and historical evaluation. The output path uses `<role>` for the split. The command assigns patients to splits with one of two fixed rules.

- Sepsis and heart failure use the first eight bytes of `SHA-256("KDD-RV-SUBJECT-ROLE-v1|" + subject_id)` modulo 10,000.
- Respiratory support, shock, and acute kidney injury (AKI) keep the fixed rule from the compact task definitions, `(subject_id * 1103515245 + 12345) mod 100`.

For both rules, the resulting value ranges assign 70% to train, 15% to validation, and 15% to historical evaluation.

### Preprocessing and state features

To fill missing values, carry the last observed value forward using only past observations. Use the training median until a past observation is available. Then scale the values using means and standard deviations calculated only on training data.

The 33 state features appear in this order.

```text
heart_rate, sbp, mbp, dbp, respiratory_rate, temperature_c, spo2,
shock_index, gcs_proxy, fio2, sirs_proxy, lactate, pao2, paco2, ph,
base_excess, co2_bicarbonate, pao2_fio2, wbc, platelet, bun, creatinine,
ptt, pt, inr, ast, alt, total_bilirubin, magnesium, ionized_calcium,
calcium, urine_output, mechanical_ventilation
```

### Actions and their integer codes

| Task | Number of actions | What defines an action |
| --- | ---: | --- |
| Sepsis | 25 | Fluid and vasopressor exposure |
| Respiratory support | 25 | Directly observed PEEP and FiO2 |
| Shock | 25 | Fluid and vasopressor exposure |
| Acute kidney injury (AKI) | 4 | The combination of binary indicators for diuretics and renal replacement therapy |
| Heart failure | 2 | A binary indicator for diuretics |

Each 25-action task combines two treatment measures with five levels each. Each measure has one level for no exposure and four positive levels based on quartiles from the training split.

The same levels or indicators always give the same integer action code.

- For each 25-action task, use `action = 5 * first_axis_level + second_axis_level`.
- For AKI, use `action = diuretic + 2 * renal_replacement_therapy`.
- For heart failure, use `action = diuretic`.

`aggregate_receipt.json` records every action cutoff fitted on training data and the resulting histogram of action counts.

The exact rules for choosing each cohort’s anchor, mapping data item codes, applying exclusions in order, defining exposure, setting action cutoffs using only training data, defining rewards, and ending episodes are in `src/kdd2027_benchmark/current_five_task/`.

## What an exact rebuild verifies

An exact rebuild verifies the task definitions and data-processing rules. It cannot establish clinical validity, causal treatment effects, policy value, or whether results generalize to another hospital.
