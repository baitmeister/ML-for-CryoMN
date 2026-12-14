"""The Confirmation Rounds have their own namespace and never advance the optimizer."""
import csv
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/08_multi_objective/03_run_round"))
import run_confirmation as c
from helper.round_labels import confirmation_span, is_confirmation, round_tick


def test_confirmation_round_names_and_worksheets():
    docs = Path(__file__).resolve().parents[1] / "docs" / "Confirmation Rounds"
    assert (docs / "Confirmation Rounds.pdf").is_file()
    _, panel = c.load_plan()
    ids = [c.paths(n).round_dir.name for n in (1, 2)]
    assert ids == ["ROUND_023", "ROUND_024"]
    assert confirmation_span(ids) == "Confirmation Rounds 1 and 2"
    for n, batch in enumerate(ids, 1):
        title = f"Confirmation Round {n}"
        assert confirmation_span([batch]) == round_tick(22+n, True) == title
        assert round_tick(22+n, False) == f"R{22+n}"
        assert (docs / f"{title}.pdf").is_file()
        data = (docs / title / "Results.csv").read_bytes()
        assert len(c.read_sheet(data, panel, n)) == 12
    assert is_confirmation({r: {"selection": "fixed_confirmation"} for r in ids})
    assert not is_confirmation({})
    assert not is_confirmation({ids[0]: {"selection": "fixed_confirmation"}, ids[1]: {}})


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path / "output")
    info, panel = c.load_plan()
    sheet = tmp_path / "Results.csv"
    c.write_template(panel, 1, sheet)
    rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
    return sheet, rows, info, panel


def write(sheet, rows):
    with sheet.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=c.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_layout_and_group22(case):
    _, _, info, panel = case
    assert info["training_cutoff"] == "ROUND_022"
    pairs = pd.read_csv(c.CONFIG / "pairs.csv")
    for n in (1, 2):
        rows = list(c.template(panel, n))
        assert [r["mL"] for r in rows] == [3]*6 + [1]*6
        assert [(r["file_order_1"], r["file_order_2"]) for r in rows[:6]] == [
            (str(i), str(i+6)) for i in range(1, 7)]
        for pair in pairs[pairs.confirmation_round.eq(n)].itertuples():
            assert rows[pair.first_slot-1]["recipe"] == pair.first_recipe
            assert rows[pair.second_slot-1]["recipe"] == pair.second_recipe
    assert [r["formulation_id"] for r in rows[1:3]] == ["v2_bc67459a3a77", "v2_9c1d4469053a"]
    mech = panel.loc[panel.mechanical_test_recommended.eq("True")]
    assert set(mech.loc[mech.formulation_id.duplicated(), "formulation_id"]) == {"reference_b5a5b7b1176f"}


@pytest.mark.parametrize("key,value,error", [
    ("slot", "1", "duplicate"), ("recipe", "other", "fixed field"),
    ("viability_1_pct", "nan", "between"), ("viability_1_pct", "101", "between"),
    ("intact_pass", "maybe", "pass/fail"), ("instron_file_1", "a.csv", "passing intact"),
])
def test_invalid(case, key, value, error):
    sheet, rows, info, panel = case
    rows[1][key] = value
    write(sheet, rows)
    with pytest.raises(ValueError, match=error):
        c.process(1, sheet, info, panel, [], False)
    assert not c.ROOT.exists()


def test_validation_and_freeze(case):
    sheet, rows, info, panel = case
    rows[0].update(viability_1_pct="54.5", intact_pass="pass")
    write(sheet, rows)
    c.process(1, sheet, info, panel, [], False)
    assert not c.ROOT.exists()
    with pytest.raises(ValueError, match="incomplete"):
        c.process(1, sheet, info, panel, [], True)
    for row in rows:
        row.update({name: str(i + 40) for i, name in enumerate(c.IMAGES)})
        row["intact_pass"] = "fail" if row["mL"] == "3" else "pass"
    write(sheet, rows[::-1])
    c.process(1, sheet, info, panel, [], True)
    assert c.receipts() == [1]
    c.process(1, sheet, info, panel, [1], True)
    p = c.paths(1)
    obs = pd.read_csv(p.completed_dir / "observations.csv")
    assert obs.endpoint.value_counts().to_dict() == {c.V: 48, c.GATE: 12}
    p.report_tables_dir.mkdir(parents=True)
    assert c.paired_tables(1, obs).direction_result.eq("unresolved").all()
    rows[0]["viability_1_pct"] = "12"
    write(sheet, rows)
    with pytest.raises(ValueError, match="committed"):
        c.process(1, sheet, info, panel, [1], True)


def test_file_identity_and_allocation(case):
    sheet, rows, info, panel = case
    raw = sheet.parent / "Confirmation_Round_1_1.csv"
    raw.write_text("test")
    rows[0].update(intact_pass="pass", instron_file_1=raw.name, instron_file_2=raw.name, notes="check")
    write(sheet, rows)
    with pytest.raises(ValueError, match="Duplicate"):
        c.process(1, sheet, info, panel, [], False)
    rows[0]["notes"] = ""
    write(sheet, rows)
    with pytest.raises(ValueError, match="file order"):
        c.process(1, sheet, info, panel, [], False)
    rows[0]["instron_file_2"] = ""
    rows[6].update(intact_pass="pass", instron_file_1=raw.name)
    write(sheet, rows)
    with pytest.raises(ValueError, match="viability only"):
        c.process(1, sheet, info, panel, [], False)


def test_short_trace_warns_and_preserves_ids(case, capsys):
    sheet, rows, info, panel = case
    raw = sheet.parent / "Confirmation_Round_1_8.csv"
    raw.write_text("Time,Displacement,Force\n(s),(mm),(N)\n" + "".join(
        f"{k*.025:.4f},{k*.01:.4f},{k*.20:.4f}\n" for k in range(50)))
    for row in rows:
        row["missing_reason"] = "partial trial"
    rows[1].update(intact_pass="pass", instron_file_2=raw.name, needles_2="80",
                   cell_batch_id="001", preparation_id="0002", viability_1_pct="0")
    write(sheet, rows)
    c.process(1, sheet, info, panel, [], False)
    warning = capsys.readouterr().err
    assert "slot 2, specimen 2" in warning and "incomplete_test" in warning
    assert not c.ROOT.exists()
    c.process(1, sheet, info, panel, [], True)
    p = c.paths(1)
    obs = pd.read_csv(p.completed_dir / "observations.csv", dtype=str)
    assert obs.cell_batch_id.eq("001").all() and obs.preparation_id.eq("0002").all()
    assert c.MODEL_FIELD not in set(obs.endpoint)
    assert float(obs.loc[obs.endpoint.eq(c.V), "value"].item()) == 0
    assert float(obs.loc[obs.endpoint.eq("terminal_force_08mm_status"), "value"].item()) == 0
    p.report_tables_dir.mkdir(parents=True)
    assert c.paired_tables(1, pd.read_csv(p.completed_dir / "observations.csv")).direction_result.eq("unresolved").all()
    summary = pd.read_csv(p.report_tables_dir / "confirmation_readout.csv", dtype=str)
    assert summary.at[1, "preparation_id"] == "0002"
    assert summary.at[1, "cell_batch_id"] == "001"
    (p.completed_dir / "raw/CR1-02-M2.csv").write_text("changed")
    with pytest.raises(ValueError, match="Modified archive"):
        c.receipts()


def test_orphaned_or_foreign_rounds_cannot_enter_pooled_reports(case):
    p = c.paths(1)
    p.completed_dir.mkdir(parents=True)
    p.completed_csv.touch()
    with pytest.raises(ValueError, match="Missing ingestion receipt"):
        c.receipts()
    other = c.ROOT / "rounds/ROUND_022/completed/completed.csv"
    other.parent.mkdir(parents=True)
    other.touch()
    with pytest.raises(ValueError, match="Unexpected completed worksheet"):
        c.receipts()


def test_cli_rejects_abbreviated_finalization(case, monkeypatch):
    sheet, *_ = case
    monkeypatch.setattr(sys, "argv", ["run_confirmation.py", "1", str(sheet), "--fin"])
    with pytest.raises(SystemExit) as error:
        c.main()
    assert error.value.code == 2
    assert not c.ROOT.exists()
