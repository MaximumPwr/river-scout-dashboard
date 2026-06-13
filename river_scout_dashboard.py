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
/* River card container */
.river-card {
    border-left: 5px solid #555;
    background: #1a1a2e;
    border-radius: 8px;
    padding: 14px 18px 10px 18px;
    margin-bottom: 12px;
}
.river-card.runnable     { border-color: #00c853; }
.river-card.marginal     { border-color: #ffd600; }
.river-card.not-runnable { border-color: #d50000; }

/* Confidence badge pill */
.conf-pill {
    display: inline-block;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    vertical-align: middle;
    margin-left: 6px;
}
.conf-pill.high   { background: #00c853; color: #000; }
.conf-pill.medium { background: #ffd600; color: #000; }
.conf-pill.low    { background: #555;    color: #ddd; }

/* Pro upgrade banner */
.pro-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    border-radius: 8px;
    padding: 10px 16px;
    margin: 4px 0 2px 0;
    font-size: 0.82rem;
    color: white;
    line-height: 1.4;
}

/* River header text */
.river-header {
    font-size: 1.0rem;
    font-weight: 700;
    margin-bottom: 2px;
}
.river-sub {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-bottom: 8px;
}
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


# ── River card renderer ───────────────────────────────────────────────────────

def render_river_card(e: dict, t1: dict, css_class: str) -> None:
    """Render a full telemetry card for one river section."""
    gauge = e["gauge"]
    weather = e["weather"]
    eng = e["engine_result"]
    river_id = e["river_id"]

    river_name = gauge.get("river_name", river_id)
    section = gauge.get("section", "")
    stage_ft = gauge.get("stage_ft")
    flow_cfs = gauge.get("flow_cfs")
    trend = gauge.get("trend")
    run_min = gauge.get("run_min_ft")
    run_max = gauge.get("run_max_ft")
    projected = eng.get("projected_stage_ft")
    horizon = eng.get("horizon_days", 0)
    confidence = t1.get("confidence_score", "low")
    short_take = t1.get("short_take", "")
    aw_url = gauge.get("aw_url") or ""
    dam_controlled = gauge.get("dam_controlled", False)
    is_corr = gauge.get("is_correlation_gauge", False)
    gauge_status = gauge.get("gauge_status", "error")
    cc = weather.get("current_conditions", {})

    # Flags
    flag_parts = []
    if dam_controlled:
        flag_parts.append("dam-controlled")
    if is_corr:
        flag_parts.append("correlation gauge")
    if gauge_status == "ice":
        flag_parts.append("⚠️ ICE REPORTED")
    elif gauge_status == "stale":
        flag_parts.append("⚠️ stale data")
    flag_str = f" · {' · '.join(flag_parts)}" if flag_parts else ""

    pill_class = confidence  # "high" | "medium" | "low"
    pill_html = f'<span class="conf-pill {pill_class}">{confidence.upper()}</span>'

    # Card HTML header
    st.markdown(
        f'<div class="river-card {css_class}">'
        f'<div class="river-header">{river_name}{pill_html}</div>'
        f'<div class="river-sub">{section}{flag_str}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Three-column layout: [telemetry | hydrograph | weather]
    col_telem, col_hydro, col_wx = st.columns([1, 2, 1])

    with col_telem:
        trend_arrow = {"rising": "↑ Rising", "falling": "↓ Falling", "steady": "→ Steady"}.get(
            trend or "", "— Unknown"
        )
        stage_str = f"{stage_ft:.2f} ft" if stage_ft is not None else "N/A"
        flow_str = f"{int(flow_cfs):,} CFS" if flow_cfs is not None else "N/A"
        st.markdown(f"**Stage:** {stage_str}  \n**Flow:** {flow_str}  \n**Trend:** {trend_arrow}")

        if horizon > 0 and projected is not None:
            st.caption(f"Projected Day +{horizon}: **{projected:.2f} ft**")
        elif horizon > 0:
            st.caption(f"Day +{horizon} projection unavailable")

        # Run window progress bar
        if stage_ft is not None and run_min is not None and run_max is not None:
            window = run_max - run_min
            if window > 0:
                frac = max(0.0, min(1.0, (stage_ft - run_min) / window))
                st.progress(frac)
                st.caption(f"Min {run_min} ft — Max {run_max} ft")

    with col_hydro:
        history = gauge.get("stage_history_24hr", [])
        if history and run_min is not None and run_max is not None:
            valid = [(h["timestamp_utc"], h["stage_ft"]) for h in history if h.get("stage_ft") is not None]
            if valid:
                ts_index = pd.to_datetime([v[0] for v in valid], utc=True)
                stages = [v[1] for v in valid]
                df = pd.DataFrame({
                    "Stage (ft)": stages,
                    f"Min ({run_min} ft)": run_min,
                    f"Max ({run_max} ft)": run_max,
                }, index=ts_index)
                st.line_chart(df, height=140, use_container_width=True)
        elif history:
            valid = [(h["timestamp_utc"], h["stage_ft"]) for h in history if h.get("stage_ft") is not None]
            if valid:
                ts_index = pd.to_datetime([v[0] for v in valid], utc=True)
                stages = [v[1] for v in valid]
                df = pd.DataFrame({"Stage (ft)": stages}, index=ts_index)
                st.line_chart(df, height=140, use_container_width=True)
        else:
            st.caption("No hydrograph data available.")

    with col_wx:
        temp = cc.get("temperature_f")
        desc = cc.get("weather_description") or ""
        wind_spd = cc.get("wind_speed_mph")
        wind_dir = cc.get("wind_direction") or ""
        precip_24 = weather.get("precip_last_24hr_in")

        if temp is not None:
            st.markdown(f"**{temp}°F** {desc}")
        else:
            st.caption(desc or "Weather unavailable")
        if wind_spd is not None:
            st.caption(f"Wind: {wind_spd} mph {wind_dir}")
        if precip_24 is not None:
            st.caption(f"Precip (24hr): {precip_24:.2f}\"")

    # Scout's Take
    if short_take:
        st.markdown(f"> {short_take}")

    # Action button row
    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([1, 1, 1, 3])
    with btn_col1:
        if st.button("Tell Me More", key=f"t2_btn_{river_id}", use_container_width=True):
            st.session_state.tier2_loading.add(river_id)
            st.rerun()
    with btn_col2:
        if aw_url:
            st.link_button("AW ↗", aw_url, use_container_width=True)
    with btn_col3:
        if st.button("Pro 🔔", key=f"pro_btn_{river_id}", use_container_width=True):
            show_pro_modal()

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

with st.expander(f"🟢 Runnable ({len(runnable_rivers)})", expanded=True):
    if runnable_rivers:
        for e in runnable_rivers:
            render_river_card(e, tier1_results[e["river_id"]], "runnable")
    else:
        st.caption("No rivers currently in the runnable window for this date.")

with st.expander(f"🟡 Watch List ({len(marginal_rivers)})", expanded=True):
    if marginal_rivers:
        for e in marginal_rivers:
            render_river_card(e, tier1_results[e["river_id"]], "marginal")
    else:
        st.caption("No rivers in marginal condition for this date.")

with st.expander(f"🔴 Not Running ({len(not_run_rivers)})", expanded=False):
    if not_run_rivers:
        for e in not_run_rivers:
            render_river_card(e, tier1_results[e["river_id"]], "not-runnable")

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
