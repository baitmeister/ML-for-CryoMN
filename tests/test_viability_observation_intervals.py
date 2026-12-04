import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/08_multi_objective"))
from helper.artifacts import sha256_file
from helper.batch_gp import BatchGP
from helper.config import load_evaluation_config
from helper.evaluation_metrics import build_round_prospective_table
from helper.gp_comparison import forecast
from helper.selection_scoring import annotate_candidates
from helper.viability_intervals import BOUNDS, SOURCE, add_selected_intervals, archived_intervals

ROUNDS = ROOT / "results/multi_objective_v2/rounds"


def test_latent_acquisition_and_future_are_distinct():
    archive = ROUNDS / "ROUND_021/gp_comparison"
    model = BatchGP.load(archive / "control.json")
    features = json.loads((archive / "manifest.json").read_text())["features"]
    slate = pd.read_csv(ROUNDS / "ROUND_021/proposal/proposal.csv").iloc[[1, 3]].copy()
    slate["support_status"] = ["in_support", "boundary"]
    x = slate[features].to_numpy()
    mean, latent = model.predict(x, return_std=True)
    from helper.models import RegressionSurrogate
    regression = RegressionSurrogate(model, model.noise_sd, True, model.mean)
    classifier = SimpleNamespace(predict_proba=lambda x: np.ones(len(x)), fitted=True)
    models = SimpleNamespace(viability=regression, critical_load=regression, initial_stiffness=regression,
                             intact=classifier, preparation=classifier)
    with patch("helper.selection_scoring.constraint_report", return_value={"screening_acquisition_penalty": 0.}):
        selected = annotate_candidates(slate, models, SimpleNamespace(feature_names=features), {}, policy_active=True)
    assert latent[1] > latent[0]
    np.testing.assert_allclose(selected.viability_std_latent, latent)
    np.testing.assert_allclose(selected.viability_std_acquisition, [latent[0], latent[0]])
    np.testing.assert_allclose(selected.viability_ucb, mean + .35 * latent[0])
    selected.loc[selected.index[-1], "predicted_viability_percent"] = np.nan
    add_selected_intervals(selected, models, features, "control", "ROUND_021")
    np.testing.assert_allclose(selected.viability_std_future**2, latent**2 + model.batch_sd**2 + model.noise_sd**2)
    assert selected.iloc[-1][BOUNDS].isna().all()
    assert selected.iloc[-1][SOURCE] == "frozen_proposal_diagnostic_only"
    audited = archived_intervals(ROUNDS / "ROUND_021", selected)
    np.testing.assert_allclose(audited[BOUNDS[0]], mean - 1.96 * selected.viability_std_future)


def test_current_noise_override_and_explicit_batch():
    archive = ROUNDS / "ROUND_021/gp_comparison"
    model = BatchGP.load(archive / "current.json")
    slate = pd.read_csv(ROUNDS / "ROUND_021/proposal/proposal.csv").iloc[1:3]
    features = json.loads((archive / "manifest.json").read_text())["features"]
    x = slate[features].to_numpy()
    with pytest.raises(ValueError, match="explicit batch"):
        model.predict_observation(x, batch=None)
    _, latent = model.predict(x, return_std=True)
    model.future_noise_variance = 37.
    _, std = model.predict_observation(x, batch="ROUND_021", return_std=True)
    np.testing.assert_allclose(std**2, latent**2 + 37.)
    records = forecast(model, slate, features, "ROUND_021", "current", "before_batch", "test")
    np.testing.assert_allclose([r["future_upper"]-r["future_lower"] for r in records], 3.92*std)


def test_archive_rejects_unmatched_post_outcome_duplicate_and_tampered_rows(tmp_path):
    source = ROUNDS / "ROUND_011"
    target = tmp_path / source.name
    archive = target / "gp_comparison"
    (target / "proposal").mkdir(parents=True)
    for name in ("gp_strategy_decision.json", "proposal.csv"):
        shutil.copyfile(source / "proposal" / name, target / "proposal" / name)
    archive.mkdir()
    for name in ("predictions.csv", "control.json", "training_observations.csv", "manifest.json"):
        shutil.copyfile(source / "gp_comparison" / name, archive / name)
    proposal = pd.read_csv(target / "proposal/proposal.csv")
    forecasts = pd.read_csv(archive / "predictions.csv")
    rows = forecasts.index[(forecasts.strategy == "control") & ~forecasts.is_control]
    forecasts.loc[rows[0], "stage"] = "reference_conditioned"
    forecasts.loc[rows[1], "predicted"] += .2
    forecasts.loc[rows[2], "training_cutoff"] += 1
    pd.concat([forecasts, forecasts.loc[[rows[3]]]]).to_csv(archive / "predictions.csv", index=False)
    manifest = json.loads((archive / "manifest.json").read_text())
    manifest["hashes"]["predictions.csv"] = sha256_file(archive / "predictions.csv")
    (archive / "manifest.json").write_text(json.dumps(manifest))
    result = archived_intervals(target, proposal)
    assert (result[SOURCE] == "unavailable_unmatched_forecast").sum() == 4
    assert result.viability_std_future.notna().sum() == 7
    assert not result.loc[result[SOURCE].eq("reference_control"), BOUNDS].notna().any().any()
    (archive / "predictions.csv").write_text("changed")
    with pytest.raises(ValueError, match="archive mismatch"):
        archived_intervals(target, proposal)


def test_corrected_formal_coverage_and_legacy_comparison():
    obs = pd.read_csv(ROOT / "data/processed_v2/observations.csv")
    config = load_evaluation_config()
    table = pd.concat([build_round_prospective_table(f"ROUND_{i:03}", obs, ROUNDS.parent, config)
                       for i in range(3, 21)])
    formal = table[table.formal_metric_eligible & table.endpoint.eq("viability_percent")]
    assert len(formal) == 205
    assert formal.absolute_error.mean() == pytest.approx(19.87341041)
    assert formal.proposal_interval_95_covered.sum() == 152
    verified = formal.dropna(subset=["interval_95_covered"])
    assert (len(verified), verified.interval_95_covered.sum(), verified.proposal_interval_95_covered.sum()) == (110, 102, 91)
    assert (verified.interval_95_upper - verified.interval_95_lower).mean() == pytest.approx(71.035255794)
    assert set(formal.loc[formal.round_number <= 10, SOURCE]) == {"unavailable_no_strategy_decision"}
