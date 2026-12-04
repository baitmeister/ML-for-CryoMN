"""Proposal-time uncertainty for the observed viability mean of one formulation in one batch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import sha256_file
from .batch_gp import BatchGP
from .endpoints import parse_bool
from .gp_strategy import control_mask, current_viability_snapshot


Z95 = 1.96
SD_FIELDS = ["viability_std_latent", "viability_std_acquisition", "viability_std_future"]
BOUNDS = ["viability_pi95_lower", "viability_pi95_upper"]
SOURCE = "viability_interval_source"
FIELDS = [*SD_FIELDS, *BOUNDS, SOURCE]


def proposal_means(slate):
    public = pd.to_numeric(slate.reindex(columns=["predicted_viability_percent"]).iloc[:, 0], errors="coerce")
    if "raw_surrogate_viability_mean" in slate:
        return pd.to_numeric(slate["raw_surrogate_viability_mean"], errors="coerce").fillna(public)
    return public


def add_selected_intervals(slate, models, features, strategy, batch):
    """Attach operational intervals after selection, using the already fitted production GP."""
    ordinary = ~control_mask(slate)
    slate.loc[~ordinary, SD_FIELDS[:2]] = np.nan
    slate[["viability_std_future", *BOUNDS]] = np.nan
    slate[SOURCE] = np.where(ordinary, "unavailable_no_observation_model", "reference_control")
    if not ordinary.any():
        return
    model = models.viability.model
    if strategy == "current" and hasattr(model, "named_steps") and models.viability.fitted:
        model = current_viability_snapshot(models, features)
    if not isinstance(model, BatchGP):
        return
    x = slate.loc[ordinary, features].to_numpy(float)
    mean, sd = model.predict_observation(x, batch=batch, return_std=True)
    issued = proposal_means(slate.loc[ordinary]).to_numpy(float)
    # sklearn's normalized solve and its exact snapshot can differ at sub-ppm precision.
    if not np.allclose(mean, issued, atol=1e-6, rtol=0):
        raise ValueError(f"{batch}: observation forecast differs from the selected viability mean")
    slate.loc[ordinary, ["viability_std_future", *BOUNDS]] = np.column_stack(
        (sd, issued - Z95 * sd, issued + Z95 * sd)
    )
    slate.loc[ordinary, SOURCE] = "frozen_proposal_next_batch"
    withheld = ordinary & slate.predicted_viability_percent.isna()
    slate.loc[withheld, BOUNDS] = np.nan
    slate.loc[withheld, SOURCE] = "frozen_proposal_diagnostic_only"


def archived_intervals(round_dir, proposal):
    """Read pre-outcome evidence. Missing or ambiguous cases keep an explicit reason."""
    round_dir = Path(round_dir)
    result = proposal.reindex(columns=FIELDS).copy()
    ordinary = ~control_mask(proposal)
    result.loc[~ordinary, FIELDS[:-1]] = np.nan
    if "viability_std_acquisition" not in proposal:
        historical = proposal.reindex(columns=["raw_surrogate_viability_std", "viability_std"])
        result.loc[ordinary, "viability_std_acquisition"] = historical.iloc[:, 0].fillna(historical.iloc[:, 1])[ordinary]
    result[SOURCE] = np.where(ordinary, "unavailable_no_strategy_decision", "reference_control")
    proposal_dir = round_dir / "proposal"
    decision_path = proposal_dir / "gp_strategy_decision.json"
    archive = round_dir / "gp_comparison"
    manifest_path = archive / "manifest.json"
    receipt_path = proposal_dir / "selection_commit.json"
    if receipt_path.is_file():
        hashes = json.loads(receipt_path.read_text())["hashes"]
        for name in ("proposal/proposal.csv", "proposal/gp_strategy_decision.json", "gp_comparison/manifest.json"):
            if name in hashes and (not (round_dir / name).is_file() or sha256_file(round_dir / name) != hashes[name]):
                raise ValueError(f"{round_dir.name}: selection receipt mismatch for {name}")
    if SOURCE in proposal:
        # Native bounds were issued in the immutable proposal, including explicit unavailability.
        diagnostic = ordinary & proposal[SOURCE].eq("frozen_proposal_diagnostic_only")
        if diagnostic.any():
            raw_mean = proposal_means(proposal).loc[diagnostic]
            sd = result.loc[diagnostic, "viability_std_future"]
            result.loc[diagnostic, BOUNDS] = np.column_stack((raw_mean - Z95 * sd, raw_mean + Z95 * sd))
        native = (proposal[SOURCE].eq("frozen_proposal_next_batch") | diagnostic) & ordinary
        vals = result.loc[native, ["viability_std_future", *BOUNDS]].to_numpy(float)
        means = proposal_means(proposal).loc[native].to_numpy(float)
        if (not np.isfinite(vals).all() or (vals[:, 0] < 0).any()
                or not np.allclose(vals[:, 1], means - Z95*vals[:, 0], atol=1e-8, rtol=0)
                or not np.allclose(vals[:, 2], means + Z95*vals[:, 0], atol=1e-8, rtol=0)):
            raise ValueError(f"{round_dir.name}: inconsistent frozen proposal interval")
        result.loc[ordinary, SOURCE] = proposal.loc[ordinary, SOURCE].fillna("unavailable_no_observation_model")
        result.loc[~native, ["viability_std_future", *BOUNDS]] = np.nan
        return result
    if not decision_path.is_file():
        return result
    strategy = json.loads(decision_path.read_text())["viability_strategy"]
    result.loc[ordinary, SOURCE] = "unavailable_missing_archive"
    if not manifest_path.is_file():
        return result
    manifest = json.loads(manifest_path.read_text())
    cutoff = int(round_dir.name.removeprefix("ROUND_")) - 1
    if (manifest["batch_id"] != round_dir.name or manifest["cutoff"] != cutoff
            or manifest["assumptions"]["no_target_outcomes_viewed"] is not True
            or manifest["proposal_sha256"] != sha256_file(proposal_dir / "proposal.csv")
            or manifest["training_sha256"] != manifest["hashes"].get("training_observations.csv")):
        raise ValueError(f"{round_dir.name}: inconsistent pre-batch forecast manifest")
    if strategy not in manifest["models"]:
        result.loc[ordinary, SOURCE] = "unavailable_production_model"
        return result
    for name in ("predictions.csv", "training_observations.csv", f"{strategy}.json"):
        if not (archive / name).is_file() or sha256_file(archive / name) != manifest["hashes"].get(name):
            raise ValueError(f"{round_dir.name}: forecast archive mismatch for {name}")
    forecasts = pd.read_csv(archive / "predictions.csv")
    match = forecasts.loc[
        forecasts.batch_id.eq(round_dir.name) & forecasts.strategy.eq(strategy)
        & forecasts.stage.eq("before_batch")
        & forecasts.evidence.eq("pre_outcome_challenger_after_slate_selection")
        & forecasts.training_cutoff.eq(cutoff) & forecasts.training_sha256.eq(manifest["training_sha256"])
        & forecasts.is_control.map(lambda value: parse_bool(value) is False)
    ]
    unique = match.drop_duplicates("formulation_id", keep=False).set_index("formulation_id")
    candidates = proposal.loc[ordinary]
    joined = unique.reindex(candidates.formulation_id)
    joined.index = candidates.index
    mean = proposal_means(candidates)
    valid = (np.isclose(joined.predicted, mean, atol=1e-8, rtol=0)
             & ~candidates.formulation_id.duplicated(keep=False)
             & np.isfinite(joined.future_lower) & np.isfinite(joined.future_upper)
             & joined.future_lower.le(joined.future_upper)
             & np.isclose((joined.future_lower + joined.future_upper)/2, mean, atol=1e-8, rtol=0))
    result.loc[ordinary, SOURCE] = "unavailable_unmatched_forecast"
    ids = joined.index[valid]
    if len(ids):
        lower, upper = joined.loc[ids, "future_lower"], joined.loc[ids, "future_upper"]
        result.loc[ids, BOUNDS] = np.column_stack((lower, upper))
        result.loc[ids, "viability_std_future"] = (upper - lower) / (2 * Z95)
        model = BatchGP.load(archive / f"{strategy}.json")
        _, latent = model.predict(proposal.loc[ids, manifest["features"]].to_numpy(float), return_std=True)
        result.loc[ids, "viability_std_latent"] = latent
        result.loc[ids, SOURCE] = "frozen_pre_batch_" + strategy
    return result


def working_lab_summary(round_dir):
    """Correct the mutable summary while preserving the original proposal receipt."""
    directory = Path(round_dir) / "proposal"
    original = (directory / "summary.txt").read_bytes()
    proposal = pd.read_csv(directory / "proposal.csv")
    if SOURCE in proposal:
        return original
    forecast = archived_intervals(round_dir, proposal)
    lines = ["", "Correction to the original viability uncertainty reporting",
             "The original worksheet SD was used for acquisition. An earlier report used it for lab outcome coverage.",
             "The 95% intervals below describe a formulation mean in the next biological batch (viability %).",
             f"Forecast table: ../rounds/{Path(round_dir).name}/reports/tables/lab_viability_forecasts.csv"]
    for i, row in proposal.iterrows():
        status = str(row.get("viability_prediction_status", ""))
        lower, upper = forecast.loc[i, BOUNDS]
        if forecast.at[i, SOURCE] == "reference_control":
            label = "reference control"
        elif status.startswith("unknown_") or pd.isna(row.get("predicted_viability_percent")):
            label = "public forecast unavailable"
        elif pd.isna(lower):
            label = "verified next-batch interval unavailable"
        else:
            label = f"{row.predicted_viability_percent:.2f}% (95% {lower:.2f} to {upper:.2f}%)"
        lines.append(f"#{row.selection_rank} {row.candidate_id}  {label}")
    return original.rstrip() + ("\n" + "\n".join(lines) + "\n").encode()


def reported_proposal(round_dir):
    """Join the auditable fields to a read-only view of the frozen lab worksheet."""
    proposal = pd.read_csv(Path(round_dir) / "proposal/proposal.csv")
    proposal = pd.concat([proposal.drop(columns=FIELDS, errors="ignore"), archived_intervals(round_dir, proposal)], axis=1)
    hidden = proposal.predicted_viability_percent.isna()
    proposal.loc[hidden, BOUNDS] = np.nan
    return proposal


def upgrade_legacy_table(table, results_root=None):
    """Read an older evaluation for rendering without relabelling its scoring band."""
    if SOURCE in table:
        return table
    table = table.copy()
    viability = table.endpoint.eq("viability_percent")
    for suffix in ("lower", "upper", "covered"):
        name = "interval_95_" + suffix
        table["proposal_" + name] = table.get(name, pd.Series(index=table.index, dtype=float)).where(viability)
        table.loc[viability, name] = np.nan
    table["proposal_prediction_std"] = table.get("prediction_std", pd.Series(index=table.index, dtype=float)).where(viability)
    table.loc[viability, ["prediction_std", "standardized_residual"]] = np.nan
    table.loc[viability, SOURCE] = "unavailable_missing_archive"
    if results_root is None:
        return table
    for batch, rows in table.loc[viability].groupby("round_id"):
        directory = Path(results_root) / "rounds" / batch
        path = directory / "proposal/proposal.csv"
        if not path.is_file():
            continue
        proposal = pd.read_csv(path)
        if "formulation_id" not in proposal or "predicted_viability_percent" not in proposal:
            continue
        fields = archived_intervals(directory, proposal)
        fields["mean"] = proposal_means(proposal)
        fields.index = proposal.formulation_id
        fields = fields.loc[~fields.index.duplicated(keep=False)].reindex(rows.formulation_id)
        fields.index = rows.index
        match = fields[SOURCE].notna() & np.isclose(fields["mean"], rows.prediction_mean, rtol=0, atol=1e-8)
        table.loc[rows.index[match], FIELDS] = fields.loc[match, FIELDS]
        valid = match & fields.viability_std_future.notna() & rows.observed_mean.notna()
        if "evaluation_eligible" in rows:
            valid &= rows.evaluation_eligible.map(lambda v: parse_bool(v) is True)
        ids = rows.index[valid]
        lower, upper = fields.loc[ids, BOUNDS[0]], fields.loc[ids, BOUNDS[1]]
        table.loc[ids, ["prediction_std", "interval_95_lower", "interval_95_upper"]] = np.column_stack(
            (fields.loc[ids, "viability_std_future"], lower, upper))
        table.loc[ids, "interval_95_covered"] = rows.loc[ids, "observed_mean"].between(lower, upper)
        sd = fields.loc[ids, "viability_std_future"].replace(0, np.nan)
        table.loc[ids, "standardized_residual"] = (rows.loc[ids, "prediction_mean"] - rows.loc[ids, "observed_mean"]) / sd
    return table
