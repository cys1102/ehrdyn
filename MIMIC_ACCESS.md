# MIMIC-IV access and data use

This guide is for researchers who want to rebuild EHRDyn’s five electronic health record (EHR) tasks locally. It explains what access you need, what the build produces, and which files you must keep private.

## Access and data use

Access to MIMIC-IV v3.1 requires credentials. EHRDyn does not redistribute the data. The public package includes the code needed to rebuild the interfaces for all five EHR tasks locally. It contains no MIMIC rows, derived result tables, checkpoints, or records of which patients belong to each data split.

For official access information, see:

- [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)
- [Data use agreement for credentialed access (DUA)](https://physionet.org/content/mimiciv/view-dua/3.1/)
- [Training instructions](https://physionet.org/about/citi-course/)
- [Credentialing FAQ](https://physionet.org/about/faqs/)

Do not upload MIMIC-IV rows or restricted data derived from them to public repositories, third-party APIs, shared prompts, or unapproved online services.

## Build the tasks locally

Install the dependency group for credentialed access. Set the path to the authorized data directory without printing it. Choose a new private output directory.

```bash
python -m pip install '.[credentialed]'
export AUTHORIZED_MIMICIV_3_1_ROOT='<authorized MIMIC-IV v3.1 directory>'
ehrdyn-icu construct-ehr --output '<new private output directory>'
```

The command requires the official MIMIC-IV v3.1 flat-file layout. If both `.csv` and `.csv.gz` versions of an official table are present, the command creates a temporary view that selects `.csv.gz`. It leaves the source directory unchanged. The task builder sees exactly one file format per required table. The output records only aggregate counts of the file formats.

The command checks the required tables and columns before building the patient groups defined in advance for sepsis, respiratory support, shock, acute kidney injury (AKI), and heart failure.

Each task uses its own fixed hash rule to assign patients to splits. The rule gives the same assignment each time, and each patient belongs to only one split per task. The splits are 70% training, 15% validation, and 15% historical evaluation. The task builder fits preprocessing statistics using only training patients.

## Private output files

The private output contains one restricted archive of modeling data per task and split. It also contains aggregate summaries of the build and its resource use.

Files in `private_arrays/` include normalized histories, observation masks, recency, actions, rewards, episode endings (termination), valid-step masks, and observed targets. These files must stay within the authorized environment.

Use `--aggregate-only` to skip writing the restricted archives and still save the aggregate build summary.

## What rebuilding the tasks can show

Rebuilding the tasks reproducibly does not establish clinical validity, the causal effects of actions, or the value of a policy that was never run.
