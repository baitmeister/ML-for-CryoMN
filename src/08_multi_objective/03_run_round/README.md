# Stage 03: Run Round

## Confirmation Rounds

Round 22 closed the optimization campaign. Use [`run_confirmation.py`](run_confirmation.py)
for both Confirmation Rounds. It checks the fixed selections and the Round 22
snapshot, expands the 12 worksheet rows into individual measurements, and
uses the existing v2 ingestion and reporting helpers. It writes only to
`results/confirmation_v2/` during finalization and never calls the selector.

From the repository root, validate the appropriate worksheet before finalizing.

```sh
python3 src/08_multi_objective/03_run_round/run_confirmation.py 1 "docs/Confirmation Rounds/Confirmation Round 1/Results.csv" --validate-only
python3 src/08_multi_objective/03_run_round/run_confirmation.py 2 "docs/Confirmation Rounds/Confirmation Round 2/Results.csv" --validate-only
```

See the [Confirmation Rounds guide](../../../docs/Confirmation%20Rounds/README.md)
for finalization and report regeneration. The `run_round.py` instructions below
describe the historical optimization loop.

## Purpose

Stage 03 validates the filled worksheet against the frozen proposal, enforces
actual-intact mechanical execution, ingests same-batch measurements, archives
the exact completed sheet, generates reports, and freezes the following
proposal.

The canonical mechanics policy is documented in
[Evidence-gated mechanics transition](../README.md#evidence-gated-mechanics-transition).

## Command and phase controls

```bash
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv --finalize
```

`--finalize` explicitly confirms that the planned measurements and replicates
are finished. If the preflight lists intentionally missing outcomes, document
why with `--unmeasured-reason "reason for those outcomes"`. Leave their CSV cells
blank. The check does not require a force value for every screen or lost attempt.
Use `--validate-only` during data entry.

An identical retry of a round with an `ingestion_commit.json` receipt resumes
reporting/selection without duplicate observations. Changed inputs remain conflicts.
See the [operator guide](../../../docs/multi_objective_operator_guide.md#initialization-interruption-and-retries)
for database protection, commit recovery and historical-artifact handling.

Optional controls:

```bash
# Parse and validate results without ingesting or advancing the round
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv \
  --validate-only

# Stop after validation, ingestion, archival, and reporting
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv \
  --finalize --skip-generate

# Override the phase used for the following proposal for audit/debugging
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv \
  --finalize --phase-mode mechanics_hybrid
```

`--phase-mode` accepts `auto`, `screening_only`, `mechanics_bootstrap`,
`mechanics_hybrid`, and `mechanics_enabled`. Explicit values are recorded as
manual overrides; `auto` evaluates the configured screening, hybrid, and full
evidence gates.

For pre-ingestion staging, use `--validate-only` without
`--validation-output-dir`. This parses prospective observations in memory and
prints QC counts without writing files, archiving a completed worksheet,
updating canonical tables, generating candidates, or advancing campaign status.
Generate mechanical graphs and their source/metadata bundles through
completed-round reporting after ingestion is authorized.

## Worksheet entry

Edit only:

```text
results/multi_objective_v2/next_round/next_round_candidates.csv
```

Fill the result fields that were measured:

| Column | Operator action |
|---|---|
| `replicate_id` | Give every endpoint-specific row an explicit ID; duplicate endpoint keys are rejected. |
| `viability_percent` | Enter post-thaw viability from `0` to `100`. |
| `intact_patch_formation_pass` | Enter `yes/no`, `pass/fail`, `true/false`, or `1/0`. |
| `no_slurry`, `no_collapse` | Optional formation details used by the intact gate. |
| `intact_tip_count`, `total_tip_count` | Optional quantitative formation details. |
| preparation fields | Record preparation, homogeneity, fillability, and failure reason when assessed. |
| `instron_file` | Enter the raw Bluehill CSV path on a mechanical row for an eligible formulation-level actual-intact pass. |
| `needles_compressed` | Required with an Instron file or total-load entry. |
| critical-load fields | Enter per-needle load, or total load with needle count. |
| initial-stiffness field | Compatibility column: under the terminal protocol this is `(F_terminal-F_trigger)/0.8 mm` per loaded needle. |
| `notes` | Record handling, deviations, or test context. |

Leave unmeasured fields blank. Duplicate a proposal row for technical
replicates; do not replace the original candidate or create another formulation
identity. Row reordering is allowed.

Do not change candidate/formulation/batch IDs, ingredient concentrations,
recommendation type, screening or mechanical rank, transition role,
predictions, uncertainties, repeat status, diagnostics, or CSV columns.

## Same-batch paired measurements

A mechanics training pair requires `viability_percent` and
`critical_axial_load_N_per_needle` for the same `formulation_id` and
`batch_id`. An intact pass for that batch is required before the load can be
accepted. Measurements copied from another batch do not form a same-batch
pair.

Technical replicates and endpoint-specific measurements may supply multiple
worksheet rows. Mechanical eligibility uses the formulation/batch all-pass
intact result, so the intact gate need not be duplicated on each mechanical row.
Continuous endpoints aggregate by mean and intact replicates use the
conservative all-pass rule.
The database therefore creates one formulation–batch training row, not one
paired observation per technical replicate.

A `mechanics_anchor` is deliberately measured in another batch. Its viability,
intact, and mechanical fields must all be filled from the repeated experiment;
never copy the source-batch values. Ingestion creates a second
formulation–batch pair and preserves the source pair.

## Actual-intact execution for partially ranked slates

Every proposal contains 12 viability/intact rows, but only rows with a numeric
`mechanical_selection_rank` belong to the mechanical priority list. A slate may
therefore be partially ranked when retests, mechanically observed formulations,
or other screening-only rows are present.

The execution sequence is:

1. Fabricate and record viability/intact results for all 12 rows.
2. Ignore every row whose mechanical rank is blank.
3. Read numeric mechanical ranks in ascending order.
4. Run Instron on the first four ranked rows that actually pass intact.
   From Group 11 the viability reference is unranked and cannot consume a mechanical
   position. Group 10 retains its original frozen ranks.
5. Skip a failed or blank-intact primary and promote the next ranked
   actual-intact backup.
6. If fewer than four ranked rows pass intact, test every ranked passing row and
   leave the unused capacity blank.

`mechanical_test_recommended=true` identifies the proposal-time primaries; it
does not authorize a failed patch. Actual intact outcome and numeric rank define
the executable set. The empirical or classifier pass probability is never a
substitute for the measured intact gate.

## Rejection and shortfall rules

Stage 03 rejects the worksheet before database mutation when it contains:

- unknown or missing proposal candidates;
- changed identity, composition, rank, role, prediction, or diagnostics;
- mechanical data on an unranked row;
- mechanical data on a failed-intact or blank-intact row;
- a later passing backup tested while an earlier passing rank is skipped;
- more than four formulations with mechanical results;
- carried mechanical values on an anchor instead of same-batch remeasurement;
- changed or missing CSV columns.

A lack of four passing ranked patches is not a validation error. It is an
execution shortfall: record the available ranked passing tests, leave all other
mechanical fields blank, and let the completion manifest report the unused
capacity. Do not fill a failed, unranked, or disallowed-repeat formulation to
reach the nominal capacity.

If the operator intentionally measured additional passing backups and authorizes
their inclusion, add `--additional-mechanical-candidate CANDIDATE_ID` for each
extra formulation and `--additional-mechanical-reason "documented reason"`.
Every normally required test must have been attempted, and the extra tests must
continue in actual-intact rank order. Failed, unconfirmed, unranked, skipped-rank
and unnamed extra tests remain rejected. The execution manifest retains the
original four-formulation allocation and original violations alongside the
explicit authorization. The receipt binds these arguments to the completed
worksheet; identical retries require the same arguments. This does not change
future-round capacity or the frozen proposal. These arguments also work with
`--validate-only`.

## Instron import and terminal endpoint

Store raw files under a batch directory:

```text
data/raw/instron/ROUND_###/
```

Group 9 is bound to the reviewed Group 10 terminal endpoint by
`proposal/mechanical_endpoint_addendum.json`. The addendum hashes the original
proposal CSV and selection metadata; either original file changing makes
validation fail closed. It does not change the global Group 10 activation rule.

For Group 9 and later, enter the raw path and loaded-needle count in the
worksheet. Validation calculates force at +0.8 mm after the sustained 1 N
trigger and the apparent secant stiffness. Filled calculated fields are accepted
only when they reproduce from the raw trace within tolerance.

`helper/instron.py` retains the robust Bluehill reader. Its whole-curve maximum
and early-linear slope are legacy metrics and require an explicit historical-use
flag:

```bash
python3 src/08_multi_objective/helper/instron.py \
  data/raw/instron/ROUND_###/example.csv \
  --formulation-id v2_example \
  --batch-id ROUND_### \
  --replicate-id rep_001 \
  --needles-compressed 100 \
  --allow-legacy-maximum
```

Do not use that legacy calculation for Group 9+ terminal-method evidence.

## Validation and progression order

Stage 03 performs these operations in order:

1. compare the working worksheet with the frozen proposal;
2. validate actual-intact mechanics rank promotion and capacity;
3. reproduce raw mechanical files and calculate terminal force and secant stiffness;
4. ingest formulations and endpoint observations;
5. archive the exact worksheet bytes as `completed/completed.csv`;
6. freeze `completed/mechanical_execution_manifest.json`;
7. generate replicate-aggregated descriptive, formulation-grouped
   cross-validation, and frozen-proposal prospective reports with interval scores;
8. refresh cumulative prospective reports;
9. run Stage 02 for the following proposal unless `--skip-generate` is set.

If reporting fails after ingestion, the database update and completed archive
remain available and proposal generation does not proceed. Regenerate the
report with Stage 04; duplicate observation IDs are rejected rather than
silently overwritten by a second ingestion attempt.

## Completion manifest

`mechanical_execution_manifest.json` records:

- resolved phase and proposal selection policy;
- configured capacity and proposal primary/backup counts;
- transition role, rank, prior-mechanics count, and repeat status for each
  mechanically ranked candidate;
- anchor decision, source batch, and selection score from proposal metadata;
- qLogNEHVI availability/errors and optimizer fallback mode;
- measured intact pass/fail counts;
- expected and recorded mechanical test IDs;
- promoted backup IDs and promotion count;
- unranked, failed-intact, and unconfirmed-intact mechanical IDs;
- actual-intact shortfall and validation violations.

The manifest should be interpreted with the frozen proposal. A nonzero
`actual_pass_shortfall` means the batch had fewer than four ranked actual-intact
patches; it does not authorize a replacement outside the numeric rank list.

## Outputs

```text
results/multi_objective_v2/rounds/ROUND_###/
├── proposal/
│   ├── proposal.csv
│   ├── summary.txt
│   ├── selection_metadata.json
│   └── plots/
├── completed/
│   ├── completed.csv
│   └── mechanical_execution_manifest.json
└── reports/
    ├── report_summary.txt
    ├── best_performers_summary.txt
    ├── prospective_evaluation_summary.txt
    ├── tables/
    │   └── interval_scores.csv
    └── plots/
```

Completed-round plots include one terminal-method QC trace per mechanical
replicate plus a formulation summary for terminal force and apparent secant
stiffness. Each transparent 300 dpi PNG has a source CSV and hash-bearing
metadata JSON. Sample SD is shown only for formulations with at least two
recorded replicates; missing specimens are never imputed.

Open `prospective_evaluation_summary.txt` for the round's mean interval scores,
coverage, and widths. The accompanying CSV also records forecast provenance, the
number of scored cases, and the direction of misses. See the calculation and
campaign benchmarks in the [reporting README](../04_report_campaign/README.md#interval-scoring).

`completed.csv` is the exact ingested worksheet. Proposal-time prospective
reports read frozen predictions and do not retrain. Model-evaluation reports
use formulation-grouped cross-validation so batches of the same chemistry stay
within one fold.

## Archive safeguards

Files under `rounds/ROUND_###/proposal/` and `completed/` are immutable campaign
records. The guarded `--supersede-unstarted-proposal` path applies only to a
proposal with no batch observations, no completion archive, and no entered
result values. It moves the superseded proposal and related working artifacts
to a recoverable directory with SHA-256 hashes; it does not alter completed or
historical artifacts.
