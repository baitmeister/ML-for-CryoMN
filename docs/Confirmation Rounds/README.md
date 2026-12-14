# Confirmation Rounds

**Round 22 was the last normal optimization round.** The Confirmation Rounds are for
diagnostics and evaluation. The connector uses fixed recipes and forecasts
from the [Confirmation Rounds configuration](../../config_v2/confirmation/README.md).
It never proposes another round.

[Print both Confirmation Rounds](<Confirmation Rounds.pdf>)

| Round | Bench sheet | Enter results |
|---|---|---|
| Confirmation Round 1 | [PDF](<Confirmation Round 1.pdf>) | [Results.csv](<Confirmation Round 1/Results.csv>) |
| Confirmation Round 2 | [PDF](<Confirmation Round 2.pdf>) | [Results.csv](<Confirmation Round 2/Results.csv>) |

Read each ingredient across the 12 numbered columns. Use the slot numbers on these sheets and the matching results CSV for each round.

| Slots | Preparation | Measurements | Files |
|---|---|---|---|
| 1 to 6 | 3 mL total per slot | Viability and two compression specimens | Slot number, then slot number plus 6 |
| 7 to 12 | 1 mL per slot | Viability only | None |

Slot 1 is the DMSO and sucrose reference. Both Confirmation Rounds use slots 2 minus 3 for the primary comparison and 4 minus 5 for the secondary comparison. In Confirmation Round 2, the Group 22 glycerol + HSA recipe is slot 2 (files 2 and 8) and glucose + creatine is slot 3 (files 3 and 9).

## Enter results once

1. Use only **Results.csv** in the matching folder for data entry. The other logs are optional bench records. Keep all 12 rows and the original headers. Leave columns A to F and the last column unchanged.
2. Enter four percentages in columns G to J on the 0 to 100 scale, e.g. 54.8. Leave a missing reading blank. Enter pass or fail in column K. A measured zero is a real result.
3. For passing slots 1 to 6, enter the two actual Instron CSV filenames in L and N. Put the raw files beside Results.csv or use paths relative to that folder or absolute paths. Confirm the loaded counts in M and O. The default is 100 per specimen. File order is a plan. If a slot fails, keep its row and leave its file fields blank. Record any change of order in notes and use actual filenames.
4. Record cell_batch_id and preparation_id when available. For incomplete measurements enter missing_reason before finalization. Leave absent values blank. Save as UTF-8 CSV.
5. Use the commands below. Validation accepts partial results without saving. Finalization archives the sheet and raw files, then runs the existing reports. Finalize Confirmation Round 1 first. Do not pass these sheets to run_round.py.

## Terminal commands

Run the commands from the repository root. Use the [Confirmation Rounds connector](../../src/08_multi_objective/03_run_round/run_confirmation.py) with the fixed panel.

```sh
runner="src/08_multi_objective/03_run_round/run_confirmation.py"
sheets="docs/Confirmation Rounds"
```

Validate the available results for either day.

```sh
python3 "$runner" 1 "$sheets/Confirmation Round 1/Results.csv" --validate-only
python3 "$runner" 2 "$sheets/Confirmation Round 2/Results.csv" --validate-only
```

Run the matching line once that round is complete.

```sh
python3 "$runner" 1 "$sheets/Confirmation Round 1/Results.csv" --finalize
python3 "$runner" 2 "$sheets/Confirmation Round 2/Results.csv" --finalize
```

To rebuild reports from the saved evidence after ingestion, use `python3 "$runner" --reports-only`. Repeating an identical submission is safe. Changes to committed evidence are rejected.

During validation check the observation counts and any warnings. A complete
round has 48 image readings, 12 gate results and 12 mechanical traces. A
short trace produces a warning with the slot, specimen, filename and reason.
Inspect the source before finalizing. Genuine incomplete attempts remain
in the archive with no force value.

## Where the results go

The connector writes to `results/confirmation_v2` in the project. Specimen IDs and compact plot labels use CR1 and CR2 for Confirmation Round 1 and Confirmation Round 2. The report engine uses internal archive IDs `ROUND_023` for Confirmation Round 1 and `ROUND_024` for Confirmation Round 2. No campaign data, GP selection or next-round status is updated.

- `rounds/ROUND_023/reports` and `rounds/ROUND_024/reports` contain the usual plots, trace checks, diagnostics and prospective evaluations. Historical context plots use the Group 22 baseline plus the available Confirmation Rounds through each day.
- `reports/prospective` pools only the two Confirmation Rounds as they become available. Both use forecasts frozen through Group 22. The reference contributes to mechanical evaluation only. Viability uses the future-batch interval. Acquisition intervals do not apply to this fixed selection.
- `reports/confirmation_readout.csv` lists image counts, force traces, means and differences from the same-day reference. `reports/matched_comparisons.csv` checks whether both historical directions repeat. A missing gate, failed gate, fewer than four images or fewer than two complete traces for either recipe leaves the joint comparison unresolved. Standard endpoint metrics may still summarize available observations.
- `rounds/ROUND_023/completed` and `rounds/ROUND_024/completed` contain archived inputs, expanded replicate rows, raw traces and per-round observations.

### Expected figures

Each complete Confirmation Round produces 18 PNGs under its `reports/plots/` directory.
These cover 12 usable traces, a mechanical summary, the observed trade-off,
two diagnostics, a timeline and a forecast assessment. Each unavailable
trace reduces the count by one. The mechanical summary requires at least
one usable trace. The pooled `reports/prospective/plots/` directory contains
`campaign_timeline.png`, `surrogate_trust.png` and `publication_summary.png`.
Each figure has a source CSV and a metadata JSON. The preassigned specimen
order lives in the bench sheets and mechanical logs.

## Calculation basis

The liquid budget is 24 mL per round, with no allowance for loss or solid displacement. The 3 mL reference includes 75.0 µL DMSO and 102.69 mg sucrose. Liquid volumes use the full target molarity, nominal mL and molecular weight divided by density. Solid masses in mg use molarity times nominal mL times molecular weight. HSA uses % w/v and FBS uses % v/v. PBS balances the displayed liquid volumes. The calculation audit lists exact inputs and rounding. The 70% probability screen was applied before selection. Use actual pass or fail for the measured gate.
