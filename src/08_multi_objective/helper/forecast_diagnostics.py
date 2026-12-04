"""Interval and outcome-stratified diagnostics for campaign forecasts."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .endpoints import parse_bool
from .terminal_force import MODEL_FIELD
from .viability_intervals import upgrade_legacy_table


VIABILITY = "viability_percent"
VIABILITY_CUTOFF_PERCENT = 40.0
VIABILITY_TOLERANCE_PP = 10.0

INTERVAL_SCORE_COLUMNS = [
    "scope", "round_id", "endpoint", "mechanical_definition_id", "interval_type",
    "nominal_coverage", "unit", "n_eligible", "n_scored", "n_covered", "coverage",
    "mean_width", "mean_interval_score", "missed_below", "missed_above",
]
VIABILITY_SEGMENT_COLUMNS = [
    "segment", "cutoff_percent", "tolerance_pp", "n", "observed_min_percent",
    "observed_max_percent", "r2", "mae_pp", "bias_pp", "n_overpredicted", "n_hits",
    "hit_rate",
]


def full_mechanics_forecasts(table: pd.DataFrame) -> pd.DataFrame:
    """Select the campaign's formal proposal-time forecasts with observed targets."""
    if "active_phase" not in table or table.empty:
        return table.iloc[:0]
    formal = table["formal_metric_eligible"].map(lambda value: parse_bool(value) is True)
    return table.loc[formal & table["active_phase"].eq("mechanics_enabled")]


def viability_segment_metrics(viability: pd.DataFrame) -> pd.DataFrame:
    """Describe errors in groups defined by measured viability, with a pooled reference."""
    if viability.empty:
        return pd.DataFrame(columns=VIABILITY_SEGMENT_COLUMNS)
    data = viability[["observed_mean", "prediction_mean"]].apply(pd.to_numeric, errors="coerce")
    data = data.loc[np.isfinite(data).all(axis=1)]
    cutoff = VIABILITY_CUTOFF_PERCENT
    tolerance = VIABILITY_TOLERANCE_PP
    below_cutoff = data["observed_mean"].lt(cutoff)
    segments = [
        ("all", data),
        ("observed_below_cutoff", data.loc[below_cutoff]),
        ("observed_at_or_above_cutoff", data.loc[~below_cutoff]),
    ]
    rows = []
    for name, frame in segments:
        actual, predicted = frame["observed_mean"], frame["prediction_mean"]
        errors = predicted - actual
        hits = errors.abs().le(tolerance)
        rows.append({
            "segment": name,
            "cutoff_percent": cutoff,
            "tolerance_pp": tolerance,
            "n": len(frame),
            "observed_min_percent": actual.min(),
            "observed_max_percent": actual.max(),
            "r2": r2_score(actual, predicted) if actual.nunique() > 1 else np.nan,
            "mae_pp": errors.abs().mean(),
            "bias_pp": errors.mean(),
            "n_overpredicted": int(errors.gt(0).sum()),
            "n_hits": int(hits.sum()),
            "hit_rate": hits.mean(),
        })
    return pd.DataFrame(rows, columns=VIABILITY_SEGMENT_COLUMNS)


def _interval_summary(
    frame: pd.DataFrame,
    lower_col: str,
    upper_col: str,
    confidence: float,
    interval_type: str,
    unit: str,
    *,
    pool_label: str | None = None,
    include_rounds: bool = True,
) -> list[dict[str, object]]:
    """Average the proper interval score over cases within each requested scope."""
    rows = []
    for (endpoint, definition), cohort in frame.groupby(
        ["endpoint", "mechanical_definition_id"], dropna=False, sort=False,
    ):
        groups = list(cohort.groupby("round_id")) if include_rounds else []
        if pool_label:
            groups.append((pool_label, cohort))
        for round_id, data in groups:
            values = data[["observed_mean", lower_col, upper_col]].apply(pd.to_numeric, errors="coerce")
            valid = np.isfinite(values).all(axis=1) & values[lower_col].le(values[upper_col])
            actual, lower, upper = (values.loc[valid, column] for column in values)
            miss_below = (lower - actual).clip(lower=0)
            miss_above = (actual - upper).clip(lower=0)
            covered = miss_below.eq(0) & miss_above.eq(0)
            width = upper - lower
            score = width + (2 / (1 - confidence)) * (miss_below + miss_above)
            rows.append({
                "scope": "pooled" if round_id == pool_label else "round",
                "round_id": round_id,
                "endpoint": endpoint,
                "mechanical_definition_id": definition,
                "interval_type": interval_type,
                "nominal_coverage": confidence,
                "unit": unit,
                "n_eligible": len(data),
                "n_scored": len(width),
                "n_covered": int(covered.sum()),
                "coverage": covered.mean(),
                "mean_width": width.mean(),
                "mean_interval_score": score.mean(),
                "missed_below": int(miss_below.gt(0).sum()),
                "missed_above": int(miss_above.gt(0).sum()),
            })
    return rows


def _score_intervals(table, confidence, *, pool_label=None, include_rounds=True):
    options = dict(pool_label=pool_label, include_rounds=include_rounds)
    rows = []
    for endpoint, lower, upper, level, label, unit in [
        (VIABILITY, "proposal_interval_95_lower", "proposal_interval_95_upper", confidence, "proposal", "pp"),
        (VIABILITY, "interval_95_lower", "interval_95_upper", 0.95, "future_batch", "pp"),
        (MODEL_FIELD, "interval_95_lower", "interval_95_upper", confidence, "proposal", "N_per_needle"),
    ]:
        cases = table.loc[table["endpoint"].eq(endpoint)]
        if not cases.empty:
            rows.extend(_interval_summary(cases, lower, upper, level, label, unit, **options))
    return pd.DataFrame(rows, columns=INTERVAL_SCORE_COLUMNS).sort_values(
        ["scope", "round_id", "endpoint", "interval_type"], ascending=[False, True, False, False],
    )


def round_interval_scores(
    table: pd.DataFrame,
    results_root: Path,
    strategy_decisions: Mapping[str, Mapping[str, object]],
    confidence: float,
) -> pd.DataFrame:
    """Score eligible cases in a round and retain their phase and provenance."""
    table = upgrade_legacy_table(table, results_root)
    eligible = table["evaluation_eligible"].map(lambda value: parse_bool(value) is True)
    scores = _score_intervals(table.loc[eligible], confidence)
    context = table[["round_id", "provenance_class", "active_phase"]].drop_duplicates()
    return scores.merge(context, on="round_id", how="left", validate="many_to_one")


def write_full_mechanics_diagnostics(
    table: pd.DataFrame,
    directory: Path,
    results_root: Path,
    strategy_decisions: Mapping[str, Mapping[str, object]],
    confidence: float,
) -> pd.DataFrame:
    """Write a campaign interval scorecard and an exploratory split of viability errors."""
    table = upgrade_legacy_table(table, results_root)
    full = full_mechanics_forecasts(table)
    formal = table.loc[table["formal_metric_eligible"].map(lambda v: parse_bool(v) is True)]
    scores = [_score_intervals(formal, confidence),
              _score_intervals(full, confidence, pool_label="FULL_MECHANICS", include_rounds=False)]
    viability_formal = formal.loc[formal.endpoint.eq(VIABILITY)]
    scores.append(_score_intervals(viability_formal, confidence, pool_label="FORMAL_COHORT", include_rounds=False))
    strategies = viability_formal.round_id.map(lambda r: strategy_decisions.get(r, {}).get("viability_strategy"))
    for strategy, cohort in viability_formal.groupby(strategies):
        scores.append(_score_intervals(cohort, confidence, pool_label=f"STRATEGY_{strategy}", include_rounds=False))
    scores = pd.concat(scores, ignore_index=True)
    scores.to_csv(directory / "interval_scores.csv", index=False)
    viability = full if full.empty else full.loc[full["endpoint"].eq(VIABILITY)]
    viability_segment_metrics(viability).to_csv(directory / "viability_segments.csv", index=False)
    return scores
