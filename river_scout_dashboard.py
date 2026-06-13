"""
river_scout_dashboard.py — RiverScout Date-Predictive Dashboard.

Premium visual Streamlit dashboard for NH whitewater paddlers. Displays a date-selectable
grid of all 16 configured river sections with live telemetry, 72-hour hydrographs,
AI-generated prognoses (Tier-1 batch / Tier-2 on-demand), and a SaaS Pro waitlist modal.

Run: streamlit run river_scout_dashboard/river_scout_dashboard.py
Secrets: ANTHROPIC_API_KEY in .streamlit/secrets.toml
"""

from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import anthropic
import pandas as pd
import streamlit as st

from confidence_engine import evaluate_viability
from llm_engine import batch_tier1_assessment, get_tier2_analysis
from river_scout_api_v2 import get_all_conditions, get_daily_precip_forecast

# ── Page config (must be first Streamlit call) ────────────────────────────────

st.set_page_config(
    page_title="🛶 RiverScout",
    page_icon="🛶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Preview card (compact square) ── */
.preview-card {
    border-radius: 12px;
    border-top: 4px solid #555;
    background: #1e293b;
    padding: 16px 16px 12px 16px;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 4px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
.preview-card.runnable     { border-color: #00c853; }
.preview-card.marginal     { border-color: #ffd600; }
.preview-card.not-runnable { border-color: #d50000; }

.pc-name    { font-size: 1.0rem; font-weight: 700; color: #f1f5f9; margin-bottom: 2px; }
.pc-section { font-size: 0.72rem; color: #64748b; margin-bottom: 12px;
              white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pc-stage   { font-size: 2.0rem; font-weight: 800; color: #f1f5f9; line-height: 1.1; }
.pc-trend   { font-size: 0.85rem; font-weight: 400; color: #94a3b8; }
.pc-flow    { font-size: 0.85rem; color: #94a3b8; margin-bottom: 10px; }
.pc-take    { font-size: 0.78rem; color: #cbd5e1; line-height: 1.4;
              overflow: hidden; display: -webkit-box;
              -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.pc-footer  { margin-top: 10px; }

/* ── Expanded detail view ── */
.expanded-view {
    border-radius: 12px;
    border: 2px solid #334155;
    background: #0f172a;
    padding: 20px 24px 16px 24px;
    margin-bottom: 20px;
}
.ev-name    { font-size: 1.3rem; font-weight: 800; color: #f1f5f9; }
.ev-section { font-size: 0.82rem; color: #64748b; margin-bottom: 4px; }
.ev-flags   { font-size: 0.75rem; color: #f59e0b; }

/* ── Confidence pill ── */
.conf-pill {
    display: inline-block;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    vertical-align: middle;
    margin-left: 6px;
}
.conf-pill.high   { background: #00c853; color: #000; }
.conf-pill.medium { background: #ffd600; color: #000; }
.conf-pill.low    { background: #475569; color: #e2e8f0; }

/* ── Viability badge ── */
.viability-badge {
    display: inline-block;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.viability-badge.runnable     { background: #052e16; color: #00c853; border: 1px solid #00c853; }
.viability-badge.marginal     { background: #1c1a00; color: #ffd600; border: 1px solid #ffd600; }
.viability-badge.not-runnable { background: #2d0000; color: #ff5252; border: 1px solid #ff5252; }
</style>
""", unsafe_allow_html=True)

# ── Session state initialization ──────────────────────────────────────────────

if "client" not in st.session_state:
    st.session_state.client = anthropic.Anthropic(
        api_key=st.secrets["ANTHROPIC_API_KEY"]
    )
if "conditions_cache" not in st.session_state:
    st.session_state.conditions_cache = None  # {fetched_at: datetime, data: list[dict]}
if "tier1_cache" not in st.session_state:
    st.session_state.tier1_cache = {}  # (river_id, date_str, stage_2dp, qpf_2dp) → dict
if "tier2_results" not in st.session_state:
    st.session_state.tier2_results = {}  # river_id → str
if "tier2_loading" not in st.session_state:
    st.session_state.tier2_loading = set()  # river_ids currently loading Tier-2
if "expanded_river_id" not in st.session_state:
    st.session_state.expanded_river_id = None  # river_id of the open detail view

_CACHE_TTL_SECONDS = 15 * 60  # 15 minutes


# ── Data loading with manual 15-min cache ─────────────────────────────────────

def _load_conditions() -> list[dict]:
    """Fetch all 16 rivers; serve from session cache if fresh (<15 min)."""
    cache = st.session_state.conditions_cache
    if cache is not None:
        age = (datetime.now(timezone.utc) - cache["fetched_at"]).total_seconds()
        if age < _CACHE_TTL_SECONDS:
            return cache["data"]

    with st.spinner("Fetching live river conditions from USGS and NWS..."):
        data = get_all_conditions(include_history=True)

    st.session_state.conditions_cache = {
        "fetched_at": datetime.now(timezone.utc),
        "data": data,
    }
    # Clear Tier-1 cache when underlying data refreshes
    st.session_state.tier1_cache = {}
    return data


# ── Pro upgrade modal ─────────────────────────────────────────────────────────

@st.dialog("Join the RiverScout Pro Waitlist")
def show_pro_modal() -> None:
    st.markdown("### What's coming in Pro")
    st.markdown(
        "- 📲 **SMS alerts** when your favorite river enters the runnable window\n"
        "- 📉 **Flow decay graphs** — stage projection with confidence bands\n"
        "- 🌡️ **Water temperature** forecasts at the put-in\n"
        "- 🏭 **Dam release** schedule tracking (Pemi Bristol / Ayers Island)\n"
        "- 🧊 **Ice flag push notifications** before you make the drive"
    )
    st.divider()
    email = st.text_input("Your email address", placeholder="paddler@example.com")
    if st.button("Join the waitlist", type="primary", use_container_width=True):
        if email and "@" in email and "." in email:
            st.session_state["pro_waitlist_email"] = email
            st.success(f"You're on the list! We'll reach out to {email} when Pro launches.")
        else:
            st.warning("Please enter a valid email address.")


# ── Tier-1 cache key ──────────────────────────────────────────────────────────

def _tier1_key(e: dict) -> tuple:
    """Cache key: river_id + target date + stage (2dp) + QPF (2dp)."""
    gauge = e["gauge"]
    weather = e["weather"]
    qpf = get_daily_precip_forecast(weather, e["target_date"])
    stage = gauge.get("stage_ft")
    return (
        e["river_id"],
        str(e["target_date"]),
        str(round(stage, 2) if stage is not None else "none"),
        str(round(qpf, 2)),
    )


# ── River card renderers ──────────────────────────────────────────────────────

def _card_common(e: dict, t1: dict) -> dict:
    """Extract common fields used by both preview and expanded views."""
    gauge = e["gauge"]
    weather = e["weather"]
    eng = e["engine_result"]
    viability = t1.get("viability", "not_runnable")
    return {
        "river_id":    e["river_id"],
        "river_name":  gauge.get("river_name", e["river_id"]),
        "section":     gauge.get("section", ""),
        "stage_ft":    gauge.get("stage_ft"),
        "flow_cfs":    gauge.get("flow_cfs"),
        "trend":       gauge.get("trend"),
        "run_min":     gauge.get("run_min_ft"),
        "run_max":     gauge.get("run_max_ft"),
        "projected":   eng.get("projected_stage_ft"),
        "horizon":     eng.get("horizon_days", 0),
        "confidence":  t1.get("confidence_score", "low"),
        "viability":   viability,
        "short_take":  t1.get("short_take", ""),
        "aw_url":      gauge.get("aw_url") or "",
        "dam_controlled": gauge.get("dam_controlled", False),
        "is_corr":     gauge.get("is_correlation_gauge", False),
        "gauge_status": gauge.get("gauge_status", "error"),
        "cc":          weather.get("current_conditions", {}),
        "precip_24":   weather.get("precip_last_24hr_in"),
        "history":     gauge.get("stage_history_24hr", []),
        "gauge":       gauge,
        "weather":     weather,
        "eng":         eng,
    }


def render_preview_card(e: dict, t1: dict, css_class: str) -> None:
    """Compact square preview card — shown in the 3-column grid."""
    d = _card_common(e, t1)
    river_id = d["river_id"]

    stage_str  = f"{d['stage_ft']:.2f} ft" if d["stage_ft"] is not None else "N/A"
    flow_str   = f"{int(d['flow_cfs']):,} CFS" if d["flow_cfs"] is not None else "N/A"
    trend_icon = {"rising": "↑", "falling": "↓", "steady": "→"}.get(d["trend"] or "", "—")
    take_clip  = (d["short_take"][:110] + "…") if len(d["short_take"]) > 110 else d["short_take"]
    v_label    = {"runnable": "RUNNABLE", "marginal": "WATCH", "not_runnable": "NOT RUNNING"}.get(d["viability"], "UNKNOWN")
    pill_html  = f'<span class="conf-pill {d["confidence"]}">{d["confidence"].upper()}</span>'
    badge_html = f'<span class="viability-badge {css_class.replace("-", "_").replace("_runnable","runnable")}">{v_label}</span>'

    st.markdown(f"""
<div class="preview-card {css_class}">
  <div>
    <div class="pc-name">{d["river_name"]}</div>
    <div class="pc-section">{d["section"]}</div>
  </div>
  <div>
    <div class="pc-stage">{stage_str} <span class="pc-trend">{trend_icon}</span></div>
    <div class="pc-flow">{flow_str}</div>
  </div>
  <div class="pc-take">{take_clip}</div>
  <div class="pc-footer">{badge_html} {pill_html}</div>
</div>
""", unsafe_allow_html=True)

    is_expanded = st.session_state.expanded_river_id == river_id
    btn_label = "▲ Close" if is_expanded else "▼ Details"
    if st.button(btn_label, key=f"expand_{river_id}", use_container_width=True):
        st.session_state.expanded_river_id = None if is_expanded else river_id
        st.rerun()


def render_expanded_card(e: dict, t1: dict, css_class: str) -> None:
    """Full-width expanded detail view with tall hydrograph."""
    d = _card_common(e, t1)
    river_id = d["river_id"]
    gauge    = d["gauge"]
    weather  = d["weather"]
    eng      = d["eng"]

    flag_parts = []
    if d["dam_controlled"]: flag_parts.append("dam-controlled")
    if d["is_corr"]:        flag_parts.append("correlation gauge")
    if d["gauge_status"] == "ice":   flag_parts.append("⚠️ ICE REPORTED")
    elif d["gauge_status"] == "stale": flag_parts.append("⚠️ stale data")
    flag_html = f'<div class="ev-flags">{" · ".join(flag_parts)}</div>' if flag_parts else ""

    pill_html = f'<span class="conf-pill {d["confidence"]}">{d["confidence"].upper()}</span>'

    st.markdown(f"""
<div class="expanded-view">
  <div class="ev-name">{d["river_name"]} {pill_html}</div>
  <div class="ev-section">{d["section"]}</div>
  {flag_html}
</div>
""", unsafe_allow_html=True)

    # Telemetry row
    t1c, t2c, t3c, t4c = st.columns(4)
    with t1c:
        stage_str = f"{d['stage_ft']:.2f} ft" if d["stage_ft"] is not None else "N/A"
        st.metric("Stage", stage_str)
    with t2c:
        flow_str = f"{int(d['flow_cfs']):,}" if d["flow_cfs"] is not None else "N/A"
        st.metric("Flow (CFS)", flow_str)
    with t3c:
        trend_label = {"rising": "↑ Rising", "falling": "↓ Falling", "steady": "→ Steady"}.get(d["trend"] or "", "Unknown")
        st.metric("Trend", trend_label)
    with t4c:
        temp = d["cc"].get("temperature_f")
        desc = d["cc"].get("weather_description") or ""
        st.metric("Weather", f"{temp}°F" if temp else "N/A", help=desc)

    # Run window progress bar
    if d["stage_ft"] is not None and d["run_min"] is not None and d["run_max"] is not None:
        window = d["run_max"] - d["run_min"]
        if window > 0:
            frac = max(0.0, min(1.0, (d["stage_ft"] - d["run_min"]) / window))
            st.progress(frac)
            proj_str = f"  ·  Projected Day +{d['horizon']}: **{d['projected']:.2f} ft**" if d["horizon"] > 0 and d["projected"] is not None else ""
            st.caption(f"Run window: {d['run_min']} – {d['run_max']} ft{proj_str}")

    # Hydrograph — tall and full-width
    history = d["history"]
    valid = [(h["timestamp_utc"], h["stage_ft"]) for h in history if h.get("stage_ft") is not None]
    if valid:
        ts_index = pd.to_datetime([v[0] for v in valid], utc=True)
        stages   = [v[1] for v in valid]
        if d["run_min"] is not None and d["run_max"] is not None:
            df = pd.DataFrame({
                "Stage (ft)":              stages,
                f"Min ({d['run_min']} ft)": d["run_min"],
                f"Max ({d['run_max']} ft)": d["run_max"],
            }, index=ts_index)
        else:
            df = pd.DataFrame({"Stage (ft)": stages}, index=ts_index)
        st.line_chart(df, height=320, use_container_width=True)
    else:
        st.caption("No hydrograph data available.")

    # Weather row
    cc = d["cc"]
    wx_parts = []
    if cc.get("wind_speed_mph") is not None:
        wx_parts.append(f"Wind {cc['wind_speed_mph']} mph {cc.get('wind_direction','')}")
    if d["precip_24"] is not None:
        wx_parts.append(f"Precip 24hr: {d['precip_24']:.2f}\"")
    if wx_parts:
        st.caption("  ·  ".join(wx_parts))

    # Scout's Take
    if d["short_take"]:
        st.markdown(f"> {d['short_take']}")

    # Action buttons
    b1, b2, b3 = st.columns([1, 1, 4])
    with b1:
        if st.button("Tell Me More", key=f"t2_btn_{river_id}", use_container_width=True):
            st.session_state.tier2_loading.add(river_id)
            st.rerun()
    with b2:
        if d["aw_url"]:
            st.link_button("AW ↗", d["aw_url"], use_container_width=True)

    # Tier-2 loading and display
    if river_id in st.session_state.tier2_loading:
        with st.spinner("Getting expert analysis..."):
            analysis = get_tier2_analysis(
                river_id=river_id,
                gauge=gauge,
                weather=weather,
                engine_result=eng,
                tier1_result=t1,
                target_date=e["target_date"],
                client=st.session_state.client,
            )
        st.session_state.tier2_results[river_id] = analysis
        st.session_state.tier2_loading.discard(river_id)
        st.rerun()

    if river_id in st.session_state.tier2_results:
        st.info(st.session_state.tier2_results[river_id])

    st.divider()


def render_section(label: str, rivers: list, css_class: str) -> None:
    """Render a collapsible section: expanded detail (if open) + 3-column preview grid."""
    with st.expander(label, expanded=bool(rivers)):
        if not rivers:
            st.caption("No rivers in this category for the selected date.")
            return

        # If an expanded card belongs to this section, show it at the top
        exp_id = st.session_state.expanded_river_id
        exp_river = next((e for e in rivers if e["river_id"] == exp_id), None)
        if exp_river:
            render_expanded_card(exp_river, tier1_results[exp_id], css_class)

        # 3-column preview grid
        cols = st.columns(3)
        for i, e in enumerate(rivers):
            with cols[i % 3]:
                render_preview_card(e, tier1_results[e["river_id"]], css_class)


# ── Main layout ───────────────────────────────────────────────────────────────

# Header
st.title("🛶 RiverScout")
st.caption("NH whitewater conditions dashboard · For trip planning only — always assess in person before paddling")

# Date selector
today = date.today()
day_dates = [today + timedelta(days=i) for i in range(8)]
day_labels = [d.strftime("%a, %m/%d/%y") for d in day_dates]
day_labels[0] = f"Today  {today.strftime('%m/%d/%y')}"

selected_label = st.segmented_control(
    "Target paddling date",
    options=day_labels,
    default=None,
    key="date_selector",
)

if selected_label is None:
    st.info("👆 Select a date above to load river conditions.")
    st.stop()

day_offset = day_labels.index(selected_label)
target_date = day_dates[day_offset]

st.caption(f"Showing conditions for: **{target_date.strftime('%A, %B %-d, %Y')}**")

# Load telemetry
all_conditions = _load_conditions()

# ── Confidence engine pass ────────────────────────────────────────────────────

evaluated: list[dict] = []
for cond in all_conditions:
    gauge = cond["gauge"]
    weather = cond["weather"]
    river_id = gauge["river_id"]
    eng = evaluate_viability(gauge, weather, target_date, today)
    evaluated.append({
        "river_id": river_id,
        "gauge": gauge,
        "weather": weather,
        "engine_result": eng,
        "target_date": target_date,
    })

# ── Split fast-path vs non-fast-path ─────────────────────────────────────────

fast_path_rivers = [e for e in evaluated if e["engine_result"]["is_fast_path"]]
non_fast_path_rivers = [e for e in evaluated if not e["engine_result"]["is_fast_path"]]

# ── Tier-1 LLM batch (non-fast-path, with per-river caching) ─────────────────

tier1_results: dict[str, dict] = {}

uncached: list[tuple[tuple, dict]] = []
for e in non_fast_path_rivers:
    key = _tier1_key(e)
    if key in st.session_state.tier1_cache:
        tier1_results[e["river_id"]] = st.session_state.tier1_cache[key]
    else:
        uncached.append((key, e))

if uncached:
    with st.spinner(f"Generating AI assessments for {len(uncached)} rivers..."):
        batch_input = [e for _, e in uncached]
        new_results = batch_tier1_assessment(batch_input, st.session_state.client)
    for key, e in uncached:
        rid = e["river_id"]
        if rid in new_results:
            st.session_state.tier1_cache[key] = new_results[rid]
            tier1_results[rid] = new_results[rid]

# ── Fast-path synthetic Tier-1 results (deterministic, no LLM) ───────────────

_FP_MESSAGES = {
    "ice": (
        "⚠️ Gauge is reporting ice conditions. "
        "Sensor readings are physically unreliable — do not make decisions from this data."
    ),
    "severe_underflow": (
        "River is significantly below the runnable minimum with no meaningful rain in the forecast. "
        "Not worth the drive on this date."
    ),
    "recessional_falling": (
        "River is below minimum, actively falling, and the forecast is dry. "
        "Recessional decay will continue through the target date."
    ),
}

for e in fast_path_rivers:
    rid = e["river_id"]
    eng = e["engine_result"]
    reason = eng.get("fast_path_reason", "")
    tier1_results[rid] = {
        "viability": eng["viability"],
        "confidence_score": eng["confidence_score"],
        "short_take": _FP_MESSAGES.get(reason, "Deterministic check: river is not runnable on this date."),
    }

# ── Summary metrics ───────────────────────────────────────────────────────────

def _viability(e: dict) -> str:
    return tier1_results.get(e["river_id"], {}).get("viability", "not_runnable")

runnable_count = sum(1 for e in evaluated if _viability(e) == "runnable")
marginal_count  = sum(1 for e in evaluated if _viability(e) == "marginal")
not_run_count   = sum(1 for e in evaluated if _viability(e) == "not_runnable")

m1, m2, m3 = st.columns(3)
m1.metric("🟢 Runnable", runnable_count, help="Rivers within the runnable gauge window for the target date")
m2.metric("🟡 Watch List", marginal_count, help="Rivers within 15% of the runnable window — marginal conditions")
m3.metric("🔴 Not Running", not_run_count, help="Rivers below minimum, too high, iced over, or erroring")

# ── Sort rivers into three groups ─────────────────────────────────────────────

_VIABILITY_ORDER = {"runnable": 0, "marginal": 1, "not_runnable": 2}

def _sort_key(e: dict) -> tuple:
    v = _viability(e)
    name = e["gauge"].get("river_name", "")
    return (_VIABILITY_ORDER.get(v, 2), name)

sorted_rivers = sorted(evaluated, key=_sort_key)
runnable_rivers  = [e for e in sorted_rivers if _viability(e) == "runnable"]
marginal_rivers  = [e for e in sorted_rivers if _viability(e) == "marginal"]
not_run_rivers   = [e for e in sorted_rivers if _viability(e) == "not_runnable"]

# ── Render three collapsible sections ─────────────────────────────────────────

render_section(f"🟢 Runnable ({len(runnable_rivers)})",  runnable_rivers, "runnable")
render_section(f"🟡 Watch List ({len(marginal_rivers)})", marginal_rivers, "marginal")
render_section(f"🔴 Not Running ({len(not_run_rivers)})", not_run_rivers,  "not-runnable")

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🛶 RiverScout")
    st.caption("NH whitewater — trip planning only")
    st.divider()

    # Data freshness + manual refresh
    cache = st.session_state.conditions_cache
    if cache:
        age_min = (datetime.now(timezone.utc) - cache["fetched_at"]).total_seconds() / 60
        st.caption(f"Data fetched {age_min:.0f} min ago")
        if st.button("🔄 Refresh Now", use_container_width=True):
            st.session_state.conditions_cache = None
            st.session_state.tier1_cache = {}
            st.rerun()

    st.divider()
    st.subheader("All Rivers")
    for cond in sorted(all_conditions, key=lambda c: c["gauge"].get("river_name", "")):
        g = cond["gauge"]
        name = g.get("river_name", "Unknown")
        stage = g.get("stage_ft")
        status = g.get("gauge_status", "error")
        stage_str = f"{stage:.2f} ft" if stage is not None else "N/A"
        icon = {"ok": "🔵", "ice": "🧊", "stale": "🟠", "error": "❌", "no_data": "⚫"}.get(status, "⚫")
        st.caption(f"{icon} {name} — {stage_str}")

    st.divider()
    if st.button("⚡ Join Pro Waitlist", use_container_width=True, type="primary"):
        show_pro_modal()

    st.divider()
    st.caption("Data: USGS IV · NWS · Open-Meteo  \nAI: Anthropic Claude")
