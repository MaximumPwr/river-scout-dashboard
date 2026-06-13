"""
confidence_engine.py — Deterministic viability and confidence rules for River Scout Dashboard.

Pure Python, no external dependencies. Evaluates each river for a target planning date
using gauge telemetry and weather QPF. Rivers that trigger a fast-path check are marked
is_fast_path=True so the LLM engine can skip them.
"""

from __future__ import annotations

import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from river_scout_api_v2 import get_daily_precip_forecast, project_stage_at_date


def _horizon_days(target_date: date, today: date) -> int:
    return max(0, (target_date - today).days)


def _base_confidence(horizon: int, gauge: dict) -> str:
    if horizon == 0:
        if gauge.get("gauge_status") == "ice":
            return "low"
        if gauge.get("dam_controlled"):
            return "medium"
        return "high"
    elif 1 <= horizon <= 3:
        return "medium"
    else:
        return "low"


def _is_fast_path(
    gauge: dict, weather: dict, target_date: date
) -> tuple[bool, str | None]:
    """Return (True, reason) if LLM call can be skipped; (False, None) otherwise."""
    status = gauge.get("gauge_status")
    stage_ft = gauge.get("stage_ft")
    run_min = gauge.get("run_min_ft")
    is_runnable = gauge.get("is_runnable")
    trend = gauge.get("trend")
    dam_controlled = gauge.get("dam_controlled", False)

    qpf = get_daily_precip_forecast(weather, target_date)

    # 1. Ice sensor — reading is physically unreliable
    if status == "ice":
        return True, "ice"

    # 2. Severe underflow — far below minimum with no rain coming
    if (
        stage_ft is not None
        and run_min is not None
        and stage_ft < run_min * 0.8
        and qpf < 0.1
    ):
        return True, "severe_underflow"

    # 3. Natural river already below minimum, falling, and dry forecast
    if (
        not dam_controlled
        and is_runnable is False
        and trend == "falling"
        and qpf < 0.1
    ):
        return True, "recessional_falling"

    return False, None


def _viability_from_stage(
    stage: float | None, run_min: float, run_max: float
) -> str:
    """Classify viability based on stage vs runnable window.

    Returns "marginal" if within 15% of the window boundary on either side.
    """
    if stage is None:
        return "not_runnable"
    if run_min <= stage <= run_max:
        return "runnable"
    window = run_max - run_min
    if window > 0:
        margin = window * 0.15
        if (run_min - margin) <= stage < run_min:
            return "marginal"
        if run_max < stage <= (run_max + margin):
            return "marginal"
    return "not_runnable"


def evaluate_viability(
    gauge: dict,
    weather: dict,
    target_date: date,
    today: date,
) -> dict:
    """Evaluate runnability and confidence for a river on a target date.

    Returns a dict with keys:
        viability: "runnable" | "marginal" | "not_runnable"
        confidence_score: "high" | "medium" | "low"
        is_fast_path: bool — True means LLM call should be skipped
        fast_path_reason: str | None — "ice", "severe_underflow", "recessional_falling"
        projected_stage_ft: float | None — live stage (horizon 0) or projected (horizon 1+)
        horizon_days: int
    """
    horizon = _horizon_days(target_date, today)
    is_fp, fp_reason = _is_fast_path(gauge, weather, target_date)

    run_min = gauge.get("run_min_ft")
    run_max = gauge.get("run_max_ft")
    stage_ft = gauge.get("stage_ft")

    confidence = _base_confidence(horizon, gauge)

    if is_fp:
        return {
            "viability": "not_runnable",
            "confidence_score": confidence,
            "is_fast_path": True,
            "fast_path_reason": fp_reason,
            "projected_stage_ft": stage_ft,
            "horizon_days": horizon,
        }

    if horizon == 0:
        is_runnable = gauge.get("is_runnable")
        if is_runnable is True:
            viability = "runnable"
        elif is_runnable is False:
            viability = _viability_from_stage(
                stage_ft, run_min or 0.0, run_max or 0.0
            )
        else:
            viability = _viability_from_stage(
                stage_ft, run_min or 0.0, run_max or 0.0
            )
        projected = stage_ft
    else:
        projected = project_stage_at_date(gauge, target_date)
        if run_min is not None and run_max is not None:
            viability = _viability_from_stage(projected, run_min, run_max)
        else:
            viability = "not_runnable"

    return {
        "viability": viability,
        "confidence_score": confidence,
        "is_fast_path": False,
        "fast_path_reason": None,
        "projected_stage_ft": projected,
        "horizon_days": horizon,
    }
