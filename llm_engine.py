"""
llm_engine.py — Dual-tier LLM calls for River Scout Dashboard.

Tier-1: Single batch API call (Haiku) generating viability + confidence + 2-sentence
        short_take for all non-fast-path rivers. JSON schema enforced.

Tier-2: On-demand per-river call (Sonnet) generating a 3-5 sentence expert paragraph.
        Triggered only when a user clicks "Tell Me More" on a river card.
"""

from __future__ import annotations

import json
import re
from datetime import date

import anthropic

TIER1_MODEL = "claude-haiku-4-5-20251001"
TIER2_MODEL = "claude-sonnet-4-6"
TIER1_MAX_TOKENS = 2048
TIER2_MAX_TOKENS = 512

_TIER1_SYSTEM = """\
You are RiverScout, a whitewater kayaking conditions assistant for New Hampshire paddlers.
Given gauge and weather telemetry for multiple rivers and a target paddling date, return a
JSON array — one object per river — with EXACTLY these fields:
  river_id        (string, unchanged from input)
  viability       ("runnable" | "marginal" | "not_runnable")
  confidence_score ("high" | "medium" | "low")
  short_take      (string — EXACTLY 2 sentences; paddler-facing; mention stage in ft and
                   trend direction; include the key risk or opportunity for the target date)

Return ONLY the JSON array. No markdown fencing, no extra keys, no commentary."""

_TIER2_SYSTEM = """\
You are RiverScout. A paddler clicked "Tell Me More" about a specific river.
Write an authoritative, expert-level 3-to-5 sentence paragraph analyzing:
- Current stage in ft and CFS
- The 48-hour recession trend and what it means for the target date
- Dam release patterns if applicable
- A clear go/no-go recommendation for the target date
Use concrete numbers. No markdown. No bullet points. Plain prose only."""


def _build_tier1_payload(entries: list[dict]) -> str:
    """Serialize river entries for Tier-1 batch call, stripping history arrays."""
    sanitized = []
    for e in entries:
        gauge = e["gauge"]
        weather = e["weather"]
        precip_daily = weather.get("precip_forecast_daily", [])[:3]
        sanitized.append({
            "river_id": e["river_id"],
            "river_name": gauge.get("river_name"),
            "section": gauge.get("section"),
            "stage_ft": gauge.get("stage_ft"),
            "flow_cfs": gauge.get("flow_cfs"),
            "trend": gauge.get("trend"),
            "gauge_status": gauge.get("gauge_status"),
            "is_runnable": gauge.get("is_runnable"),
            "dam_controlled": gauge.get("dam_controlled"),
            "is_correlation_gauge": gauge.get("is_correlation_gauge"),
            "notes": gauge.get("notes"),
            "run_min_ft": gauge.get("run_min_ft"),
            "run_max_ft": gauge.get("run_max_ft"),
            "stage_drop_48hr_ft": gauge.get("stage_drop_48hr_ft"),
            "engine_result": e["engine_result"],
            "target_date": str(e["target_date"]),
            "precip_last_24hr_in": weather.get("precip_last_24hr_in"),
            "precip_forecast_daily_3day": precip_daily,
            "current_conditions": weather.get("current_conditions", {}),
        })
    return json.dumps(sanitized, default=str)


def batch_tier1_assessment(
    rivers: list[dict],
    client: anthropic.Anthropic,
) -> dict[str, dict]:
    """Single Haiku API call for all non-fast-path rivers.

    Returns {river_id: {viability, confidence_score, short_take}}.
    Falls back to engine_result viability/confidence on parse failure.
    """
    if not rivers:
        return {}

    payload = _build_tier1_payload(rivers)

    try:
        raw = client.messages.create(
            model=TIER1_MODEL,
            max_tokens=TIER1_MAX_TOKENS,
            system=_TIER1_SYSTEM,
            messages=[{"role": "user", "content": payload}],
        )
        text = raw.content[0].text.strip()
    except Exception as exc:
        return _engine_fallback(rivers, f"API error: {exc}")

    parsed_list: list[dict] = []
    try:
        parsed_list = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                parsed_list = json.loads(match.group())
            except json.JSONDecodeError:
                return _engine_fallback(rivers, "JSON parse failed")
        else:
            return _engine_fallback(rivers, "No JSON array found in response")

    result: dict[str, dict] = {}
    for item in parsed_list:
        rid = item.get("river_id")
        if rid:
            result[rid] = {
                "viability": item.get("viability", "not_runnable"),
                "confidence_score": item.get("confidence_score", "low"),
                "short_take": item.get("short_take", ""),
            }

    # Fill any rivers missing from the response with engine fallback
    for r in rivers:
        rid = r["river_id"]
        if rid not in result:
            eng = r["engine_result"]
            result[rid] = {
                "viability": eng["viability"],
                "confidence_score": eng["confidence_score"],
                "short_take": "Assessment unavailable — check telemetry panels.",
            }

    return result


def _engine_fallback(rivers: list[dict], reason: str) -> dict[str, dict]:
    """Return engine-derived results when Tier-1 API call fails."""
    result = {}
    for r in rivers:
        rid = r["river_id"]
        eng = r["engine_result"]
        result[rid] = {
            "viability": eng["viability"],
            "confidence_score": eng["confidence_score"],
            "short_take": f"AI assessment unavailable ({reason}). Review gauge data manually.",
        }
    return result


def get_tier2_analysis(
    river_id: str,
    gauge: dict,
    weather: dict,
    engine_result: dict,
    tier1_result: dict,
    target_date: date,
    client: anthropic.Anthropic,
) -> str:
    """On-demand Sonnet call for a detailed 3-5 sentence expert analysis.

    Triggered only when a user clicks "Tell Me More" on a river card.
    Returns plain prose text with no markdown formatting.
    """
    precip_daily = weather.get("precip_forecast_daily", [])[:5]
    payload = json.dumps({
        "river_id": river_id,
        "river_name": gauge.get("river_name"),
        "section": gauge.get("section"),
        "stage_ft": gauge.get("stage_ft"),
        "flow_cfs": gauge.get("flow_cfs"),
        "trend": gauge.get("trend"),
        "gauge_status": gauge.get("gauge_status"),
        "dam_controlled": gauge.get("dam_controlled"),
        "is_correlation_gauge": gauge.get("is_correlation_gauge"),
        "notes": gauge.get("notes"),
        "run_min_ft": gauge.get("run_min_ft"),
        "run_max_ft": gauge.get("run_max_ft"),
        "stage_drop_48hr_ft": gauge.get("stage_drop_48hr_ft"),
        "engine_result": engine_result,
        "tier1_summary": tier1_result,
        "target_date": str(target_date),
        "precip_last_24hr_in": weather.get("precip_last_24hr_in"),
        "precip_forecast_daily": precip_daily,
        "current_conditions": weather.get("current_conditions", {}),
    }, default=str)

    try:
        raw = client.messages.create(
            model=TIER2_MODEL,
            max_tokens=TIER2_MAX_TOKENS,
            system=_TIER2_SYSTEM,
            messages=[{"role": "user", "content": payload}],
        )
        return raw.content[0].text.strip()
    except Exception as exc:
        return f"Detailed analysis unavailable: {exc}"
