# Multi-Objective Operator Guide

This runbook covers `src/08_multi_objective`.

## Confirmation Rounds

The optimization campaign is complete. Confirmation Rounds 1 and 2 collect
diagnostic and evaluation evidence on fixed recipes. Use the
[Confirmation Rounds worksheets and commands](Confirmation%20Rounds/README.md)
with [`run_confirmation.py`](../src/08_multi_objective/03_run_round/run_confirmation.py).
The Confirmation Rounds archive lives in `results/confirmation_v2/`. Its pooled
scores cover only Confirmation Rounds 1 and 2.

## Historical optimization workflow through Round 22

- `data/processed_v2/formulations.csv` stores canonical formulations.
- `data/processed_v2/observations.csv` stores endpoint evidence.
- Stage 02 selects a 12-row slate and freezes its pre-bench proposal.
- For optimization rounds the operator edited the worksheet under `next_round/`.
- Stage 03 validates, ingests, archives, reports and invokes Stage 02 for the
  following slate.

## Policy Schedule

| Round | Feasibility policy |
|---|---|
| `ROUND_001` | Stored proposal behavior |
| `ROUND_002`–`ROUND_004` | `round2_candidate_feasibility_v1` |
| `ROUND_005` and higher | `round5_solubility_viscosity_v2` |

Temporary availability restrictions affect sampling only. All registered
active and temporarily unavailable ingredients remain subject to individual,
aggregate, saturation-burden and preparation checks.

## Files

Persistent database:

```text
data/processed_v2/formulations.csv
data/processed_v2/observations.csv
```

Operator workspace:

```text
results/multi_objective_v2/next_round/next_round_candidates.csv
results/multi_objective_v2/next_round/next_round_summary.txt
results/multi_objective_v2/next_round/next_round_metadata.json
```

Only `next_round_candidates.csv` is editable. The summary and metadata are
read-only references.

Round archive:

```text
results/multi_objective_v2/rounds/ROUND_###/
├── proposal/
│   ├── proposal.csv
│   ├── summary.txt
│   ├── selection_metadata.json
│   └── plots/next_round_candidate_screen.png
├── completed/
│   └── completed.csv
└── reports/
    ├── report_summary.txt
    ├── best_performers_summary.txt
    ├── tables/
    └── plots/
```

Do not edit archived proposal or completed files.

Campaign reports:

```text
results/multi_objective_v2/reports/
```

Mutable audit artifacts:

```text
results/multi_objective_v2/total_candidate_pool.csv
results/multi_objective_v2/current_round_status.json
```

The candidate pool is overwritten by selection and is not a result-entry file.

## Stage 01: Build Database

```bash
python3 src/08_multi_objective/01_build_database/build_database.py
```

Stage 01 transfers viability evidence into the v2 database without creating
mechanical labels.

## Stage 02: Select Candidates

```bash
python3 src/08_multi_objective/02_select_candidates/select_candidates.py
```

Stage 02:

- reads the database and configuration
- applies ingredient availability to sampling
- applies the round-resolved feasibility policy to every candidate path
- resolves `screening_only`, `mechanics_bootstrap`, `mechanics_hybrid`, or
  `mechanics_enabled` from completed-screening and paired-mechanics evidence
- enforces support, similarity and slate-diversity controls
- writes the `next_round/` files
- freezes proposal copies under `rounds/ROUND_###/proposal/`
- writes the full candidate audit pool

An identical selector rerun is idempotent. Stage 02 refuses to replace a
different frozen proposal for the same round.

For Group 10 and later, Stage 02 also hard-stops before writing unless the
reviewed Group 10 settings/protocol are complete, activation is fixed at Group
10, and the immediately preceding round has validated observations.

## Stage 03: Enter Results and Advance

### Result entry

Edit:

```text
results/multi_objective_v2/next_round/next_round_candidates.csv
```

Fill as applicable:

- `viability_percent`
- `intact_patch_formation_pass`
- `no_slurry`, `no_collapse`, `intact_tip_count`, `total_tip_count`
- optional preparation fields
- mechanical or Instron fields
- `replicate_id`
- `notes`

Leave unmeasured fields blank. Duplicate a proposal row for technical
replicates and use distinct `replicate_id` values. Row reordering is allowed.

Enter mechanical results only for rows with a numeric
`mechanical_selection_rank` that actually pass intact. Follow numeric rank
order until four passing rows have been tested. Leave unused capacity blank
when fewer than four ranked rows pass; do not substitute an unranked row.
Remeasure viability, intact formation, and mechanics for a screened-hit follow-up
under the worksheet batch ID. Group 10 retains its already-planned reference
mechanical test. From Group 11 the reference is viability-only: it has no mechanical
rank or backup position, and all four mechanical positions are experimental candidates.
Earlier frozen proposals may instead use the one-time `mechanics_anchor` role.

Do not change:

- `batch_id`, `candidate_id` or `formulation_id`
- ingredient concentrations
- predictions or uncertainties
- recommendations, ranks or selection diagnostics
- CSV columns

### Instron input by frozen endpoint policy

For Group 9 under its endpoint addendum and for Group 10+, enter each specimen's raw path in `instron_file` and its actual
`needles_compressed` when known. Leave the compatibility force and old stiffness
input columns blank or enter values that reproduce from the raw trace. The normal round update extracts force at +0.8 mm after the
sustained 1 N trigger using the proposal's frozen settings. Missing loaded count
permits total-force reporting only; short traces supply no force training label.

The helper command below computes **legacy maximum-force metrics**. Use it only
to reproduce earlier historical contracts, not for Group 9+ terminal-force
worksheets. For an optional standalone Group 10 plot/JSON review, use the
[terminal-force analysis CLI](group10/mechanical_sop.md#round-csv-and-automatic-extraction).

Store raw files under a batch directory such as:

```text
data/raw/instron/ROUND_###/
```

Use:

```bash
python3 src/08_multi_objective/helper/instron.py \
  data/raw/instron/ROUND_###/example.csv \
  --formulation-id v2_example \
  --batch-id ROUND_### \
  --replicate-id rep_001 \
  --needles-compressed 100
```

The helper updates only `next_round_candidates.csv`.

### Ingest, report and select

```bash
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv --finalize
```

`--finalize` attests that the planned measurements, including the intended
replicates, are finished. Without it, a worksheet containing results cannot be
archived or advance the campaign. Use `--validate-only` while editing; that mode
parses the available measurements without writing canonical files. It does not
certify that the experiment is complete.

The finalization check lists candidates missing viability or an intact outcome,
and actual-intact priority candidates lacking a mechanical attempt. It does not
require force from every screen, infer replicate quotas, or invent values for
lost attempts. If the listed outcomes will intentionally remain unmeasured, add
`--unmeasured-reason "reason for the listed missing outcomes"`; the exact list and
reason are frozen in `completed/finalization.json`. A recorded lost mechanical
attempt is a resolved attempt even without a force value. An entirely unmeasured
round cannot automatically advance; that remains an explicit campaign decision.

Numeric blanks remain valid. Nonblank strings such as `NaN`, `NA`, `fifty`, and
infinities are rejected with CSV row, candidate and column information.

The command order is:

1. validate the worksheet against the frozen proposal
2. parse observations and formulations and check explicit finalization
3. commit both tables, the exact source bytes as `completed/completed.csv`, and their receipts together
4. generate replicate-aggregated descriptive and formulation-grouped
   cross-validation reports
5. evaluate frozen proposal-time predictions
6. refresh the cumulative prospective report
7. generate and freeze the following proposal
8. replace the operator workspace with the editable slate

Proposal generation occurs only if reporting succeeds. A reporting failure
retains the database update and completed worksheet. Regenerate reporting with
Stage 04, or rerun Stage 03 with the identical completed worksheet and ingestion
settings. A committed round now has an `ingestion_commit.json` receipt: Stage 03
checks its source hashes and recorded batch observations, then resumes reporting
and selection without re-ingestion. Changed inputs remain conflicts. Historical
archives without a receipt are not retroactively assumed to have committed;
use Stage 04 for those reports.

To omit proposal generation:

```bash
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv \
  --finalize --skip-generate
```

## Reports

`model_evaluation_*` artifacts are formulation-grouped cross-validation
diagnostics. All batches of one formulation stay in the same fold.

`prospective_*` artifacts compare frozen proposal-time predictions with
measurements without retraining. Round summaries report eligible, passed,
failed and missing measurements explicitly. For viability, the 95% lab interval
describes the observed formulation mean in the next biological batch.
`viability_std_latent` measures uncertainty about the expected recipe response.
`viability_std_acquisition` is the SD used to score candidates.
`viability_std_future` includes next-batch and residual uncertainty. The lab bounds are
`viability_pi95_lower` and `viability_pi95_upper` in percent.

The 4 December 2026 correction replaced the historical scoring SD in prospective
viability coverage. Reports give the number of verified intervals separately from
the number of point forecasts. Round 21's issued worksheet is frozen. Read its
corrected bounds in the working summary or the round's
`reports/tables/lab_viability_forecasts.csv`.

To regenerate reports without ingestion or candidate selection:

```bash
python3 src/08_multi_objective/04_report_campaign/report_campaign.py \
  --all-rounds
```

## Archive Rules

- `proposal/proposal.csv` is the immutable pre-bench slate.
- `completed/completed.csv` is the exact ingested worksheet.
- `reports/` contains outputs derived from the database.
- `next_round/next_round_candidates.csv` was the optimization result-entry file through Round 22.
- `total_candidate_pool.csv` is an audit pool and must not receive results.

The four-phase gates and ordinary mechanical scoring are defined in the
[canonical mechanics policy](../src/08_multi_objective/README.md#evidence-gated-mechanics-transition).
The Group 10 additions below supersede the earlier one-time anchor reservation.

## Group 10 workflow additions

See the [current Group 10 guide](group10/README.md), [settings register](group10/settings_register.md),
[terminal-force SOP](group10/mechanical_sop.md), and [Group 9 transition instructions](group10/transition_group9_to_10.md).

Group 9 validation/ingestion is the first use of force at +0.8 mm after the sustained 1 N trigger, bound by an addendum that hashes its frozen proposal artifacts. Group 10 keeps this endpoint under its configured activation. The existing mechanical output column is a compatibility name for nominal terminal force per loaded needle, not a fracture-strength claim. Raw whole-patch total force and apparent secant stiffness are also stored. Force drops do not select the endpoint.

The exact DMSO/sucrose reference is configured for Group 10 without preset replicate counts; actual counts come from completed CSV rows. Control viability is monitoring-only and excluded from viability GP training. From Group 11 the reference receives no mechanical rank; valid mechanical measurements already collected on that recipe remain ordinary endpoint evidence without control-based normalization. Stage 03 hard-stops if the Group 9 addendum hashes/settings fail or, from Group 10 onward, if the frozen effective configuration is missing, incomplete, or different from the reviewed configuration for that round (Group 10 v4; Group 11+ v5).

The [offline model audit](group10/audit/explained_comparison.md) does not promote a model. GP methodology changes remain deferred until a user decision before the first full-mechanics proposal. The mechanical endpoint revision is authorized separately and starts when Group 9 results are validated.


### Group 10 mechanical evidence clarification

The DMSO/sucrose row is a viability control only. Its valid Group 10 mechanical
result and measured same-batch viability/intact companions count as an ordinary
mechanical pair for phase progression, paired acquisition and observed trade-offs.
Control viability remains outside standalone viability-GP training/ordinary viability
metrics. Four valid Group 10 pairs plus four Group 9 pairs yield **8 pairs / 8
formulations / 2 batches**, meeting the unchanged hybrid gate for Group 11.
Group 10's planned tests stay unchanged; Group 11+ allocates no mechanical rank
to the recurring viability reference. Technical replicates still aggregate within
formulation/batch and do not inflate gate counts.


## Initialization, interruption and retries

Stage 01 refuses either existing nonempty canonical table. For an intentional
rebuild, pass `--output-dir /path/to/separate/empty/directory`, validate that
rebuild, and review any replacement as a separate operation. There is no force
flag that can silently erase the live campaign.

Stage 01, Stage 02, Stage 03 and the supported artifact writers share a process
lock for this checkout. Normal selection and ingestion first recover any prepared
commit under the database's `.v2-transactions/` directory. A commit records input
hashes, before/after output hashes, and durable payloads; recovery completes that
recorded write set. If an operator edit or corrupted payload prevents recovery,
the command stops instead of mixing snapshots. Keep the journal with the tables;
do not delete prepared manifests or edit their payloads. `--validate-only` refuses
pending recovery rather than writing during a read-only check. Single CSV files
remain ordinary CSVs; unrelated tools and manual file edits do not take this lock.
Avoid editing campaign files while a workflow is running.

After all outputs are durably committed and their hashes verified, the workflow
removes the duplicate `.payload` files automatically. Small transaction manifests
remain for the local audit trail; permanent ingestion, selection and evaluation
receipts remain with their campaign artifacts. Normal writable recovery also
cleans leftover payloads from completed transactions. Prepared transactions,
corrupt payloads and committed transactions with missing or changed outputs are
preserved for recovery or review. Read-only validation never performs cleanup.
The local `.v2-transactions/` directories and Python/test caches are ignored by Git.

Stage 02 records its input/configuration/decision hashes and saved selection state
in the proposal. An identical rerun reuses those artifacts, restores missing
working exports, and preserves any entered values in the active worksheet. A
changed input or altered frozen artifact is a conflict. Pre-journal proposals
are adopted only if reproducing their selection and challenger snapshots agrees
with the frozen evidence; creation timestamps alone are ignored. Ambiguous
historical mismatches remain untouched. Derived plots may still be redrawn.
