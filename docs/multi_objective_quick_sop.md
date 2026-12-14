# Multi-Objective Quick SOP

## Confirmation Rounds

Round 22 was the last optimization round. Enter measurements in the matching
`Results.csv` worksheet and follow the [Confirmation Rounds commands](Confirmation%20Rounds/README.md#terminal-commands)
for [`run_confirmation.py`](../src/08_multi_objective/03_run_round/run_confirmation.py).
Both panels are fixed. Skip candidate selection and keep `next_round/` unchanged.

## Historical optimization workflow through Round 22

Edit only:

```text
results/multi_objective_v2/next_round/next_round_candidates.csv
```

Fill the applicable fields:

- `viability_percent`
- `intact_patch_formation_pass`
- optional intact-patch detail fields
- optional preparation fields
- optional mechanical or Instron fields
- `replicate_id` and `notes`

Leave unmeasured fields blank. Duplicate a proposal row for technical
replicates and assign a distinct `replicate_id` to each copy.

Do not change candidate identity, formulation concentrations, predictions,
uncertainties, ranks, selection diagnostics or CSV columns. Do not edit files
under `results/multi_objective_v2/rounds/`.

## Advance a Round

```bash
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv --finalize
```

First use `--validate-only` while measurements are in progress. `--finalize`
confirms that the intended measurements and replicates are finished. The command
lists unresolved endpoints; complete them or add `--unmeasured-reason "documented
reason"` if they will intentionally remain unmeasured. Do not fill missing values
with `NaN` or `NA`: leave the cells blank. Lost mechanical attempts remain valid.

The command:

1. validates the worksheet against the frozen proposal
2. ingests formulations and observations
3. archives the filled worksheet as `completed/completed.csv`
4. generates descriptive, cross-validated and prospective reports
5. generates and freezes the following proposal
6. replaces `next_round/` with its editable worksheet

Use `--skip-generate` to stop after ingestion, archival and reporting:

```bash
python3 src/08_multi_objective/03_run_round/run_round.py \
  results/multi_objective_v2/next_round/next_round_candidates.csv \
  --finalize --skip-generate
```

After a reporting interruption, rerun the identical completed worksheet with the
same ingestion settings. Its commit receipt prevents duplicate observations.
Stage 02 reruns preserve entered worksheet values and reuse compatible forecasts.

Stage 01 is database initialization and refuses nonempty databases. Stage 03 invokes Stage 02 as part of the
round workflow, so a separate Stage 02 run is unnecessary for routine result
ingestion.

## Review Outputs

Completed-round artifacts:

```text
results/multi_objective_v2/rounds/ROUND_###/completed/completed.csv
results/multi_objective_v2/rounds/ROUND_###/reports/report_summary.txt
results/multi_objective_v2/rounds/ROUND_###/reports/best_performers_summary.txt
results/multi_objective_v2/rounds/ROUND_###/reports/tables/
results/multi_objective_v2/rounds/ROUND_###/reports/plots/
results/multi_objective_v2/reports/prospective/
```

Editable proposal artifacts:

```text
results/multi_objective_v2/next_round/next_round_summary.txt
results/multi_objective_v2/next_round/next_round_candidates.csv
results/multi_objective_v2/rounds/ROUND_###/proposal/
```

## Policy Rules

- `ROUND_001` retains its stored proposal behavior.
- `ROUND_002` through `ROUND_004` use
  `round2_candidate_feasibility_v1`.
- `ROUND_005` and higher use `round5_solubility_viscosity_v2`.
- Availability restricts sampling but never disables chemistry checks.
- Every non-retest shared ingredient pair may appear in at most five slate
  rows.
- Every registry ingredient may appear in at most five slate rows under the
  `ROUND_003` similarity/diversity policy.
- Automatic retests require campaign disagreement, replicate variability or
  the configured neighbour-anomaly evidence; model uncertainty only breaks
  ties among eligible formulations.
- `screening_only` uses viability selection and the intact-patch gate.
- `mechanics_bootstrap` allocates four diversity-oriented mechanical tests
  after the screening-entry requirement is met.
- `mechanics_hybrid` allocates two qLogNEHVI, one local, and one coverage role
  after the 8/6/2 paired-evidence gate.
- `mechanics_enabled` uses the full mechanics policy after the 16/12/3 gate.
- Enter mechanics only for numeric-ranked actual-intact rows, promote backups
  in rank order, and never exceed four tests.
- Remeasure viability, intact formation, and load for a bootstrap anchor.
