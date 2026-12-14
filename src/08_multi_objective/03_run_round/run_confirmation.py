#!/usr/bin/env python3
"""Validate the Confirmation Rounds worksheets and generate v2 reports."""
import argparse
import csv
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helper.artifacts import round_artifact_paths, validate_completed_against_proposal
from helper.config import load_evaluation_config
from helper.endpoints import parse_bool
from helper.feedback import ingest_feedback
from helper.paths import (CONFIG_DIR, EVALUATION_CONFIG, FORMULATIONS_PATH,
                          OBSERVATIONS_PATH, RESULTS_DIR)
from helper.persistence import (commit_files, digest_bytes, file_hash, json_bytes,
                                recover_transactions, writer_lock)
from helper.registry import load_registry
from helper.round_labels import CONFIRMATION_IDS
from helper.terminal_force import MODEL_FIELD

CONFIG = CONFIG_DIR / "confirmation"
ROOT = RESULTS_DIR / "confirmation_v2"
GATE = "intact_patch_formation_pass"
V = "viability_percent"
IMAGES = [f"viability_{i}_pct" for i in range(1, 5)]
LOCKED = ["round", "slot", "recipe", "mL", "file_order_1", "file_order_2"]
FIELDS = LOCKED + IMAGES + [
    "intact_pass", "instron_file_1", "needles_1", "instron_file_2", "needles_2",
    "cell_batch_id", "preparation_id", "missing_reason", "notes", "formulation_id",
]


def paths(n):
    return round_artifact_paths(CONFIRMATION_IDS[n], ROOT)


def load_plan():
    info = json.loads((CONFIG / "freeze.json").read_text())
    for folder, key in [(CONFIG, "hashes"), (OBSERVATIONS_PATH.parent, "baseline")]:
        for name, expected in info[key].items():
            if file_hash(folder / name) != expected:
                raise ValueError(f"Changed frozen input {name}. Check the Group 22 snapshot.")
    panel = pd.read_csv(CONFIG / "panel.csv", dtype=str, keep_default_na=False)
    if len(panel) != 24 or panel.duplicated(["batch_id", "formulation_id"]).any():
        raise ValueError("Invalid fixed panel")
    return info, panel


def template(panel, n):
    for r in panel[panel.batch_id.eq(paths(n).round_dir.name)].itertuples():
        mech = bool(r.file_order_1)
        yield dict(round=n, slot=r.selection_rank, recipe=r.formulation_label,
                   mL=3 if mech else 1, file_order_1=r.file_order_1,
                   file_order_2=r.file_order_2, needles_1=100 if mech else "",
                   needles_2=100 if mech else "", formulation_id=r.formulation_id)


def write_template(panel, n, target):
    with target.open("x", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(template(panel, n))


def read_sheet(data, panel, n):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if sorted(reader.fieldnames or []) != sorted(FIELDS):
        raise ValueError("Worksheet headers differ from the fixed Results.csv template")
    expected = {r["slot"]: r for r in template(panel, n)}
    rows = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Malformed row on line {reader.line_num}")
        row = {k: v.strip() for k, v in row.items()}
        slot = row["slot"]
        if slot not in expected or slot in rows:
            raise ValueError(f"Unknown or duplicate slot {slot}")
        for key in LOCKED + ["formulation_id"]:
            if row[key] != str(expected[slot][key]):
                raise ValueError(f"Slot {slot} changed fixed field {key}")
        rows[slot] = row
    if rows.keys() != expected.keys():
        raise ValueError("Keep all 12 slots, including failed or unmeasured recipes")
    return rows


def expand(proposal, rows, folder, final):
    """Expand patch images, gate and specimens to separate native replicate rows."""
    records, raw = [], {}
    for recipe in proposal.to_dict("records"):
        slot = recipe["selection_rank"]
        row = rows[slot]
        prefix = f"CR{row['round']}-{int(slot):02}"
        reason = row["missing_reason"]
        common = dict(recipe, preparation_id=row["preparation_id"],
                      cell_batch_id=row["cell_batch_id"],
                      notes=" | ".join(filter(None, [row["notes"], reason])))
        gate = parse_bool(row["intact_pass"])
        if row["intact_pass"] and gate is None:
            raise ValueError(f"Slot {slot} needs pass/fail or 1/0")
        patch = dict(common, specimen_id=prefix + "-V")
        records.append(dict(patch, replicate_id="intact_final",
                            intact_patch_formation_pass="" if gate is None else int(gate)))
        images = 0
        for i, field in enumerate(IMAGES, 1):
            if row[field]:
                try:
                    value = float(row[field])
                except ValueError as exc:
                    raise ValueError(f"Slot {slot} {field} needs a number from 0 to 100 without %") from exc
                if not 0 <= value <= 100:
                    raise ValueError(f"Slot {slot} {field} must be between 0 and 100")
                images += 1
                records.append(dict(patch, replicate_id=f"viability_{i:03}",
                                    readout_id=f"{prefix}-V{i}", viability_percent=value))
        files = 0
        mech = bool(recipe["file_order_1"])
        for i in (1, 2):
            name, count = row[f"instron_file_{i}"], row[f"needles_{i}"]
            if not mech and (name or count):
                raise ValueError(f"Slot {slot} is viability only")
            if not name:
                continue
            if gate is not True:
                raise ValueError(f"Slot {slot} needs a passing intact result before compression")
            if not count.isdecimal() or int(count) < 1:
                raise ValueError(f"Slot {slot} needs a positive integer loaded needle count")
            source = (folder / Path(name).expanduser()).resolve()
            if not source.is_file():
                raise ValueError(f"Slot {slot} specimen {i} file not found: {source}")
            planned = re.fullmatch(r"Confirmation_Round_(\d+)_(\d+)\.csv", source.name, re.I)
            if planned and (int(planned[1]) != int(row["round"]) or
                            int(planned[2]) != int(row[f"file_order_{i}"])) and not row["notes"]:
                raise ValueError(f"Slot {slot} file order differs from plan. Check mapping or explain in notes.")
            if source in raw:
                raise ValueError(f"Duplicate mechanical file {name}")
            specimen = f"{prefix}-M{i}"
            raw[source] = specimen + ".csv"
            files += 1
            records.append(dict(common, replicate_id=f"mechanical_{i:03}",
                                specimen_id=specimen, mechanical_test_id=specimen,
                                mechanical_test_attempted=True, instron_file=str(source),
                                needles_compressed=int(count)))
        if final and not reason and (gate is None or images != 4 or (gate and mech and files != 2)):
            raise ValueError(f"Slot {slot} incomplete. Supply missing measurements or missing_reason.")
    return pd.DataFrame(records, columns=proposal.columns), raw


def receipts():
    committed = []
    # The pooled report discovers completed rounds on disk. Reject any extra
    # sheet before it can silently join the two Confirmation Rounds.
    allowed = {paths(n).completed_csv for n in (1, 2)}
    for sheet in (ROOT / "rounds").glob("*/completed/completed.csv"):
        if sheet not in allowed:
            raise ValueError(f"Unexpected completed worksheet in the Confirmation Rounds reports: {sheet}")
    for n in (1, 2):
        p = paths(n)
        receipt = p.completed_dir / "ingestion_commit.json"
        if not receipt.exists():
            if p.completed_csv.exists() or (p.completed_dir / "observations.csv").exists():
                raise ValueError(f"Missing ingestion receipt for Confirmation Round {n}")
            continue
        info = json.loads(receipt.read_text())
        if info["freeze"] != file_hash(CONFIG / "freeze.json"):
            raise ValueError("The Confirmation Rounds plan changed after ingestion")
        for relative, expected in info["hashes"].items():
            if file_hash(p.round_dir / relative) != expected:
                raise ValueError(f"Modified archive in Confirmation Round {n}: {relative}")
        committed.append(n)
    if committed == [2]:
        raise ValueError("Confirmation Round 2 archive requires the Confirmation Round 1 archive")
    return committed


def process(n, sheet, info, panel, committed, final):
    p = paths(n)
    batch = p.round_dir.name
    data = sheet.read_bytes()
    rows = read_sheet(data, panel, n)
    proposal = panel.loc[panel.batch_id.eq(batch)].copy()
    for field in ["replicate_id", V, GATE, "instron_file", "needles_compressed", "notes",
                  "cell_batch_id", "preparation_id", "specimen_id", "readout_id",
                  "mechanical_test_id", "mechanical_test_attempted"]:
        proposal[field] = ""
    completed, raw = expand(proposal, rows, sheet.parent, final)
    frozen = {p.proposal_csv: proposal.to_csv(index=False).encode(),
              p.proposal_metadata: json_bytes(info),
              p.proposal_dir / "gp_strategy_decision.json": json_bytes({
                  "decision_id": info["decision_id"],
                  "selection": info["selection"], "training_cutoff": info["training_cutoff"],
                  "viability_strategy": info["viability_strategy"]}),
              p.completed_dir / "Results.csv": data}
    for source, filename in raw.items():
        frozen[p.completed_dir / "raw" / filename] = source.read_bytes()
    if n in committed:
        if any(file_hash(k) != digest_bytes(v) for k, v in frozen.items()):
            raise ValueError("Different data for a committed round. Archive preserved.")
        print(f"Confirmation Round {n} already committed. No new observations.")
        return
    if final and n == 2 and 1 not in committed:
        raise ValueError("Finalize Confirmation Round 1 first. Validation is available for either.")
    baseline = pd.read_csv(OBSERVATIONS_PATH)
    used = set(baseline.raw_file_hash.dropna())
    for i in committed:
        used.update(pd.read_csv(paths(i).completed_dir / "observations.csv").raw_file_hash.dropna())
    if any(digest_bytes(frozen[p.completed_dir / "raw" / name]) in used for name in raw.values()):
        raise ValueError("Mechanical data already used in a previous batch")
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        (temp / "proposal.csv").write_bytes(frozen[p.proposal_csv])
        completed.to_csv(temp / "completed.csv", index=False)
        validate_completed_against_proposal(temp / "completed.csv", temp / "proposal.csv")
        _, obs = ingest_feedback(
            temp / "completed.csv", [temp / "proposal.csv"], pd.read_csv(FORMULATIONS_PATH),
            baseline.iloc[:0].copy(), load_registry(), batch, viability_noise=1.0,
            observation_source_file=p.completed_csv, round_mechanical_endpoint=info["mechanical_endpoint"])
    if obs.empty:
        if final:
            raise ValueError("Cannot finalize an empty round")
        print("Blank template verified.")
        return
    # The shared parser may infer numeric types for identifiers such as 001.
    # Keep the exact operator-entered identifiers for all images and specimens.
    by_id = completed.drop_duplicates("formulation_id").set_index("formulation_id")
    for field in ("cell_batch_id", "preparation_id"):
        obs[field] = obs.formulation_id.map(by_id[field])
    for record in obs.loc[obs.endpoint.eq("terminal_force_08mm_status")].itertuples():
        analysis = json.loads(record.analysis_provenance)
        if analysis["status"] != "complete":
            slot = by_id.at[record.formulation_id, "selection_rank"]
            replicate = int(record.replicate_id.split("_")[-1])
            print(f"Warning: slot {slot}, specimen {replicate} ({Path(record.source_file).name}) "
                  f"{analysis['status']}: {analysis.get('reason', 'no usable endpoint')}. "
                  "The attempt is retained without a force value.", file=sys.stderr)
    for source, name in raw.items():
        dest = p.completed_dir / "raw" / name
        mask = obs.source_file.eq(str(source))
        if set(obs.loc[mask, "raw_file_hash"]) != {digest_bytes(frozen[dest])}:
            raise ValueError(f"Mechanical source changed during analysis: {source}")
        obs.loc[mask, "source_file"] = str(dest)
        obs.loc[mask, "analysis_provenance"] = obs.loc[mask, "analysis_provenance"].map(
            lambda s: json.dumps(dict(json.loads(s), source_file=str(dest)), sort_keys=True))
        completed.loc[completed.instron_file.eq(str(source)), "instron_file"] = str(dest)
    print(f"Confirmation Round {n} observation counts", obs.endpoint.value_counts().to_dict())
    if not final:
        return
    frozen[p.completed_csv] = completed.to_csv(index=False).encode()
    frozen[p.completed_dir / "observations.csv"] = obs.to_csv(index=False).encode()
    checks = {str(k.relative_to(p.round_dir)): digest_bytes(v) for k, v in frozen.items()}
    frozen[p.completed_dir / "ingestion_commit.json"] = json_bytes(
        dict(hashes=checks, freeze=file_hash(CONFIG / "freeze.json")))
    commit_files(ROOT / ".transactions", [(k, v, True) for k, v in frozen.items()],
                 inputs={str(sheet): digest_bytes(data)}, label=f"Confirmation Round {n}")
    print(f"Committed {p.completed_dir}")


def paired_tables(n, obs):
    """Keep all assigned slots and withhold a directional verdict for incomplete pairs."""
    p = paths(n)
    proposal = pd.read_csv(p.proposal_csv)
    sheet = pd.read_csv(p.completed_dir / "Results.csv", keep_default_na=False,
                        dtype={"cell_batch_id": str, "preparation_id": str}).set_index("slot")
    summaries = []
    for r in proposal.itertuples():
        data = obs.loc[obs.formulation_id.eq(r.formulation_id)]
        images = data.loc[data.endpoint.eq(V), "value"]
        forces = data.loc[data.endpoint.eq(MODEL_FIELD)].set_index("replicate_id").value
        gate = data.loc[data.endpoint.eq(GATE), "value"].mean()
        summaries.append(dict(slot=r.selection_rank, recipe=r.formulation_label,
                              formulation_id=r.formulation_id, intact_pass=gate,
                              cell_batch_id=sheet.at[r.selection_rank, "cell_batch_id"],
                              preparation_id=sheet.at[r.selection_rank, "preparation_id"],
                              viability_pct=images.mean(), images=len(images),
                              mechanical_planned=r.mechanical_test_recommended,
                              force_1=forces.get("mechanical_001"), force_2=forces.get("mechanical_002"),
                              force_N_per_needle=forces.mean(), complete_traces=len(forces),
                              missing_reason=sheet.at[r.selection_rank, "missing_reason"],
                              joint_complete=gate == 1 and len(images) == 4 and len(forces) == 2))
    summary = pd.DataFrame(summaries).set_index("slot")
    summary["delta_viability_pp_vs_reference"] = summary.viability_pct - summary.at[1, "viability_pct"]
    summary["delta_force_vs_reference"] = summary.force_N_per_needle - summary.at[1, "force_N_per_needle"]
    summary.to_csv(p.report_tables_dir / "confirmation_readout.csv")
    pairs = pd.read_csv(CONFIG / "pairs.csv")
    results = []
    for pair in pairs.loc[pairs.confirmation_round.eq(n)].to_dict("records"):
        a, b = summary.loc[pair["first_slot"]], summary.loc[pair["second_slot"]]
        status = "unresolved"
        pair.update(new_difference_pp=None, new_difference_N_per_needle=None)
        if a.joint_complete and b.joint_complete:
            dv = a.viability_pct - b.viability_pct
            df = a.force_N_per_needle - b.force_N_per_needle
            pair.update(new_difference_pp=dv, new_difference_N_per_needle=df)
            if abs(dv) < 1e-12 or abs(df) < 1e-12:
                status = "tie"
            elif dv * pair["prior_first_minus_second_viability_pp"] > 0 and (
                    df * pair["prior_first_minus_second_force_N_per_needle"] > 0):
                status = "both directions repeated"
            else:
                status = "direction reversed on one or both endpoints"
        results.append(dict(pair, direction_result=status))
    comparisons = pd.DataFrame(results)
    comparisons.to_csv(p.report_tables_dir / "matched_comparisons.csv", index=False)
    return comparisons


def reports(committed):
    from helper.prospective_evaluation import (generate_campaign_prospective_artifacts,
                                               generate_round_prospective_artifacts)
    from helper.visualization import generate_completed_round_artifacts
    if not committed:
        raise ValueError("No finalized Confirmation Rounds to report")
    config = load_evaluation_config(EVALUATION_CONFIG)
    config["formal_start_round"] = 23
    forms = pd.read_csv(FORMULATIONS_PATH)
    baseline = pd.read_csv(OBSERVATIONS_PATH)
    batches, comparisons = [], []
    for n in committed:
        p = paths(n)
        current = pd.read_csv(p.completed_dir / "observations.csv",
                              dtype={"cell_batch_id": str, "preparation_id": str})
        batches.append(current)
        generate_completed_round_artifacts(forms, pd.concat([baseline, *batches], ignore_index=True),
                                           pd.read_csv(p.completed_csv), p.reports_dir, p.round_dir.name,
                                           confirmation=True)
        generate_round_prospective_artifacts(p.round_dir.name, current, ROOT, config)
        comparisons.append(paired_tables(n, current))
        print(f"Confirmation Round {n} reports: {p.reports_dir}")
    only = pd.concat(batches, ignore_index=True)
    generate_campaign_prospective_artifacts(only, ROOT, config, include_publication_summary=True)
    pd.concat(comparisons, ignore_index=True).to_csv(ROOT / "reports/matched_comparisons.csv", index=False)
    pd.concat([pd.read_csv(paths(n).report_tables_dir / "confirmation_readout.csv",
                           dtype=str, keep_default_na=False).assign(
        confirmation_round=n) for n in committed], ignore_index=True).to_csv(
            ROOT / "reports/confirmation_readout.csv", index=False)
    print(f"Confirmation Rounds pooled evaluation: {ROOT / 'reports'}")


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Example: %(prog)s 1 "docs/Confirmation Rounds/Confirmation Round 1/Results.csv" --validate-only')
    cli.add_argument("round", type=int, choices=(1, 2), nargs="?")
    cli.add_argument("worksheet", type=Path, nargs="?")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true", help="Create a new blank worksheet")
    mode.add_argument("--validate-only", action="store_true", help="Allow partial results without saving")
    mode.add_argument("--finalize", action="store_true", help="Archive results and generate reports")
    mode.add_argument("--reports-only", action="store_true", help="Rebuild reports for archived Confirmation Rounds")
    args = cli.parse_args()
    if args.reports_only:
        if args.round or args.worksheet:
            cli.error("--reports-only reads both archives and takes no positional arguments")
    elif not args.round or not args.worksheet:
        cli.error("Supply the Confirmation Round number and Results.csv path")
    with writer_lock():
        info, panel = load_plan()
        if args.template:
            write_template(panel, args.round, args.worksheet)
            return
        recover_transactions(ROOT / ".transactions", read_only=args.validate_only)
        if not args.reports_only:
            process(args.round, args.worksheet.resolve(), info, panel, receipts(), args.finalize)
            if args.validate_only:
                print("Validation only. No results written.")
                return
        reports(receipts())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
