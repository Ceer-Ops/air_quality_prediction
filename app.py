import datetime as dt
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.forecast import (
    available_horizons,
    forecast_latest,
    load_model,
    load_summary,
    pm25_category,
    predict_history,
)
from src.openaq_api import build_dataset, get_locations, get_sensors

st.set_page_config(
    page_title="PM2.5 Air Quality Prediction",
    page_icon="💨",
    layout="wide",
    initial_sidebar_state="expanded",
)

PHT = dt.timezone(dt.timedelta(hours=8))

CHART_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

# DENR DAO 2020-14 PM2.5 bands (µg/m³): (low, high, backend label, display label, colour)
BANDS = [
    (0, 25, "Good", "Good", "#2E9E5B"),
    (25, 35, "Fair", "Fair", "#E0B000"),
    (35, 45, "Unhealthy for sensitive groups", "Sensitive groups", "#DC6A1C"),
    (45, 55, "Very unhealthy", "Very unhealthy", "#D9453B"),
    (55, 90, "Acutely unhealthy", "Acutely unhealthy", "#8E44AD"),
    (90, 1000, "Emergency", "Emergency", "#7E0023"),
]
LABEL_COLOR = {b[2]: b[4] for b in BANDS}
DISPLAY_LABEL = {b[2]: b[3] for b in BANDS}

T = {
    "accent": "#F59E0B",
    "accent2": "#FFD08A",
    "bg": "#121110",
    "side": "#171614",
    "card": "#1C1B19",
    "card2": "#242321",
    "border": "#33312D",
    "ink": "#F2EEE8",
    "muted": "#A19B90",
    "plot": "#181715",
    "grid": "rgba(255,255,255,0.08)",
    "good": "#2E9E5B",
}

ICON_WIND = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#1A1100" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M3 8h11a3 3 0 1 0-3-3"/>'
    '<path d="M3 12h16a3 3 0 1 1-3 3"/><path d="M3 16h8"/></svg>'
)
ICON_CLOCK = (
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="#F59E0B" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>'
)
ICON_MODEL = (
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="#F59E0B" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/></svg>'
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, .stApp { background: #121110 !important; color: #F2EEE8; font-family: 'Inter', sans-serif; }
    .block-container { max-width: 78rem; padding-top: 1.6rem; padding-bottom: 3rem; }
    h1, h2, h3, h4 { font-family: 'Inter', sans-serif !important; color: #F2EEE8 !important; letter-spacing: -0.02em; }
    h1 { font-size: 1.9rem !important; font-weight: 700 !important; margin: 0 !important; padding: 0 !important; }
    h3 { font-size: 1.05rem !important; font-weight: 600 !important; }
    p, label, span, li { color: #F2EEE8; }
    [data-testid="stCaptionContainer"] p, .stCaption { color: #A19B90 !important; }
    [data-testid="stHeader"] { background: transparent !important; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #171614 !important; border-right: 1px solid #33312D; }
    .bh-brand { display: flex; align-items: center; gap: .7rem; margin-bottom: 1.2rem; }
    .bh-logo { width: 38px; height: 38px; border-radius: 9px; background: #F59E0B; display: flex; align-items: center; justify-content: center; }
    .bh-brand-name { font-weight: 700; font-size: 1rem; line-height: 1.1; }
    .bh-brand-sub { color: #A19B90; font-size: .72rem; margin-top: .15rem; }
    .bh-hz { display: flex; align-items: center; justify-content: space-between; margin: .3rem 0 .2rem; font-size: .8rem; font-weight: 600; }
    .bh-pill { background: #2A2118; color: #F59E0B; border: 1px solid #5A3E12; border-radius: 6px; padding: .12rem .5rem; font: 500 .78rem 'JetBrains Mono', monospace; }
    [data-testid="stSlider"] [role="slider"] { background-color: #F59E0B !important; box-shadow: none !important; }
    [data-testid="stSlider"] [data-testid="stThumbValue"],
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: #A19B90 !important; font-family: 'JetBrains Mono', monospace; font-size: .72rem; }
    .bh-model { background: #1C1B19; border: 1px solid #33312D; border-radius: 8px; padding: .75rem .85rem; margin: .9rem 0 1.1rem; }
    .bh-kicker { display: flex; align-items: center; gap: .4rem; color: #F59E0B; font-size: .78rem; font-weight: 600; }
    .bh-model-name { font-weight: 700; font-size: 1.02rem; margin: .35rem 0 .15rem; }
    .bh-mono { font: 400 .72rem/1.5 'JetBrains Mono', monospace; color: #A19B90 !important; }
    .bh-scale-title { font-size: .8rem; font-weight: 600; margin-bottom: .4rem; }
    .bh-scale-row { display: flex; align-items: center; justify-content: space-between; padding: .38rem .6rem; margin: .22rem 0; background: #1C1B19; border: 1px solid #2B2926; border-radius: 6px; font-size: .8rem; }
    .bh-scale-left { display: inline-flex; align-items: center; gap: .55rem; font-weight: 500; }
    .bh-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }

    /* Header */
    .bh-head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 1rem; margin-bottom: 1.2rem; }
    .bh-sub { color: #A19B90; font-size: .92rem; margin-top: .35rem; }
    .bh-tz { display: inline-flex; align-items: center; gap: .45rem; padding: .4rem .8rem; border: 1px solid #5A3E12; border-radius: 8px; background: #1C1B19; font: 500 .78rem 'JetBrains Mono', monospace; color: #F2EEE8; white-space: nowrap; }

    /* Cards */
    [data-testid="stVerticalBlockBorderWrapper"] { background: #1C1B19 !important; border: 1px solid #33312D !important; border-radius: 10px !important; }
    [data-testid="stVerticalBlockBorderWrapper"] > div { padding: 1rem 1.15rem; }
    .bh-card-head { display: flex; align-items: center; justify-content: space-between; gap: .5rem; margin-bottom: .8rem; }
    .bh-card-head h2, .bh-card-head h3 { margin: 0 !important; font-size: 1.05rem !important; font-weight: 600 !important; }
    .bh-chip { color: #A19B90; font-size: .75rem; }
    .bh-chip-mono { color: #A19B90; font: 400 .72rem 'JetBrains Mono', monospace; }

    /* Inputs */
    [data-testid="stTextInput"] input, [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div { background: #242321 !important; border: 1px solid #33312D !important; border-radius: 6px !important; color: #F2EEE8 !important; }
    [data-testid="stTextInput"] input { padding-left: 2.1rem; background-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%23A19B90' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E"); background-repeat: no-repeat; background-position: .7rem center; }
    input::placeholder { color: #7D776D !important; }
    [data-testid="stWidgetLabel"] p { color: #D8D2C6 !important; font-size: .78rem; font-weight: 600; }
    [data-baseweb="popover"] ul, [data-baseweb="popover"] [data-baseweb="menu"] { background: #242321 !important; }
    [data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: #F2EEE8 !important; }
    [data-baseweb="popover"] li:hover { background: #33312D !important; }

    /* Buttons */
    [data-testid="stButton"] button[kind="primary"] { background: #F59E0B !important; border: 1px solid #F59E0B !important; color: #1A1100 !important; font-weight: 700; border-radius: 7px; }
    [data-testid="stButton"] button[kind="primary"]:hover { background: #FBB03B !important; border-color: #FBB03B !important; }
    [data-testid="stButton"] button[kind="primary"]:disabled { background: #3A3631 !important; border-color: #3A3631 !important; color: #8A8478 !important; }
    [data-testid="stButton"] button:not([kind="primary"]), [data-testid="stDownloadButton"] button { background: #242321 !important; border: 1px solid #33312D !important; color: #F2EEE8 !important; border-radius: 7px; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid #33312D; }
    .stTabs [data-baseweb="tab"] { background: transparent !important; color: #A19B90 !important; font-weight: 600; font-size: .9rem; padding: .5rem .9rem; }
    .stTabs [aria-selected="true"] { color: #F59E0B !important; }
    .stTabs [data-baseweb="tab-highlight"] { background-color: #F59E0B !important; }
    .stTabs [data-baseweb="tab-border"] { background-color: #33312D !important; }

    [data-testid="stExpander"] { background: #1C1B19; border: 1px solid #33312D; border-radius: 8px; }
    [data-testid="stExpander"] summary p { color: #F2EEE8 !important; font-size: .85rem; }
    [data-testid="stMetric"] { background: #242321; border: 1px solid #33312D; border-top: 3px solid #F59E0B; border-radius: 8px; padding: .7rem .9rem; }
    [data-testid="stMetricLabel"] p { color: #A19B90 !important; }
    [data-testid="stMetricValue"] { font-size: 1.25rem; }
    [data-testid="stDataFrame"] { border: 1px solid #33312D; border-radius: 6px; overflow: hidden; }
    hr { border-color: #33312D; }

    /* Forecast hero */
    .bh-hero { height: 100%; background: #1C1B19; border: 1px solid #33312D; border-radius: 10px; padding: 1.2rem 1.35rem; display: flex; flex-direction: column; justify-content: space-between; gap: 1.2rem; }
    .bh-hero-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .5rem; }
    .bh-badge { display: inline-flex; align-items: center; gap: .4rem; padding: .22rem .65rem; border: 1px solid #3A3631; border-radius: 999px; background: #242321; font-size: .78rem; font-weight: 600; }
    .bh-hero-value { margin-top: .6rem; font: 700 clamp(2.6rem, 5vw, 3.5rem)/1.05 'Inter', sans-serif; letter-spacing: -.04em; font-variant-numeric: tabular-nums; }
    .bh-hero-unit { margin-left: .3rem; color: #A19B90; font-size: 1rem; font-weight: 400; letter-spacing: 0; }
    .bh-hero-advice { margin-top: .7rem; color: #D8D2C6; font-size: .98rem; line-height: 1.5; max-width: 34rem; }
    .bh-kpis { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; padding-top: .9rem; border-top: 1px solid #33312D; }
    .bh-kpi-label { color: #A19B90; font-size: .74rem; font-weight: 500; }
    .bh-kpi-value { margin-top: .15rem; font: 700 1.1rem 'Inter', sans-serif; font-variant-numeric: tabular-nums; }
    .bh-kpi-sub { margin-top: .12rem; font: 400 .72rem 'JetBrains Mono', monospace; color: #A19B90; }
    .bh-up { color: #F59E0B !important; }
    .bh-down { color: #4CC38A !important; }
    .bh-legend { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin-top: .5rem; font-size: .75rem; color: #A19B90; }
    .bh-legend span.bh-dot { margin-right: .35rem; }

    @media (max-width: 700px) {
      .block-container { padding: 1rem .8rem 2rem; }
      h1 { font-size: 1.5rem !important; }
      .bh-kpis { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=3600, show_spinner=False)
def load_locations():
    return get_locations()


@st.cache_data(ttl=3600, show_spinner=False)
def load_sensors(location_id):
    return get_sensors(location_id)


@st.cache_resource(show_spinner=False, max_entries=24)
def get_model(horizon):
    return load_model(horizon)


def to_pht(value):
    return value.tz_convert(PHT)


def card_head(title, chip="", mono=False, tag="h2"):
    cls = "bh-chip-mono" if mono else "bh-chip"
    st.markdown(
        f'<div class="bh-card-head"><{tag}>{title}</{tag}><span class="{cls}">{chip}</span></div>',
        unsafe_allow_html=True,
    )


def style(fig, title=None, height=380, ytitle=None):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=T["ink"]), x=0, xanchor="left") if title else None,
        height=height,
        margin=dict(t=56 if title else 18, b=22, l=14, r=14),
        paper_bgcolor=T["card"],
        plot_bgcolor=T["plot"],
        font=dict(family="Inter, sans-serif", color=T["ink"]),
        legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=T["border"], tickfont=dict(family="JetBrains Mono, monospace", size=10))
    fig.update_yaxes(gridcolor=T["grid"], linecolor=T["border"], title=ytitle,
                     tickfont=dict(family="JetBrains Mono, monospace", size=10))
    return fig


def add_bands(fig, ymax):
    for low, high, _, _, color in BANDS:
        if low < ymax:
            fig.add_hrect(y0=low, y1=min(high, ymax), fillcolor=color, opacity=0.10, line_width=0, layer="below")
    return fig


def gauge(value):
    top = max(150, float(value) * 1.15)
    steps = [{"range": [low, min(high, top)], "color": color} for low, high, _, _, color in BANDS if low < top]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(value),
        number={"suffix": " µg/m³", "valueformat": ".1f", "font": {"size": 28, "color": T["ink"]}},
        gauge={
            "axis": {"range": [0, top], "tickvals": [0, round(top)], "tickfont": {"size": 10, "color": T["muted"]}},
            "bar": {"color": "rgba(0,0,0,0)"},
            "bgcolor": T["card"],
            "borderwidth": 0,
            "steps": steps,
            "threshold": {"line": {"color": "#FFFFFF", "width": 4}, "thickness": 0.9, "value": float(value)},
        },
    ))
    fig.update_layout(height=235, margin=dict(t=18, b=4, l=18, r=18), paper_bgcolor=T["card"],
                      font=dict(family="Inter, sans-serif", color=T["ink"]))
    return fig


def scale_html():
    rows = []
    for i, (low, high, _, label, color) in enumerate(BANDS):
        rng = f"{low:g}+" if i == len(BANDS) - 1 else f"{low:g}–{high:g}"
        rows.append(
            f'<div class="bh-scale-row"><span class="bh-scale-left"><span class="bh-dot" style="background:{color}"></span>'
            f'{label}</span><span class="bh-mono">{rng}</span></div>'
        )
    return "".join(rows)


def pick_from_map():
    event = st.session_state.get("station_map")
    try:
        points = event["selection"]["points"]
    except (TypeError, KeyError, IndexError):
        return
    labels = st.session_state.get("map_labels", [])
    for point in points:
        if point.get("curve_number", 1) != 1:
            continue
        idx = point.get("point_index", -1)
        if isinstance(idx, int) and 0 <= idx < len(labels):
            st.session_state["station_search"] = ""
            st.session_state["station_choice"] = labels[idx]
            return


def station_map(points):
    lat0 = float(np.mean([p["lat"] for p in points]))
    lon0 = float(np.mean([p["lon"] for p in points]))
    sel = [p for p in points if p["selected"]]
    use_new = hasattr(go, "Scattermap")
    Trace = go.Scattermap if use_new else go.Scattermapbox
    halo = Trace(lat=[p["lat"] for p in sel], lon=[p["lon"] for p in sel], mode="markers",
                 marker={"size": 30, "color": "#E5484D", "opacity": 0.3}, hoverinfo="skip")
    main = Trace(
        lat=[p["lat"] for p in points], lon=[p["lon"] for p in points], mode="markers",
        marker={"size": [16 if p["selected"] else 9 for p in points],
                "color": ["#E5484D" if p["selected"] else T["accent"] for p in points], "opacity": 0.95},
        text=[p["name"] for p in points], hovertemplate="%{text}<extra></extra>",
    )
    fig = go.Figure([halo, main])
    cfg = {"style": "carto-darkmatter", "center": {"lat": lat0, "lon": lon0}, "zoom": 4.7}
    fig.update_layout(
        height=330, margin=dict(t=0, b=0, l=0, r=0), showlegend=False, clickmode="event+select",
        uirevision="station-map", paper_bgcolor=T["card"], **({"map": cfg} if use_new else {"mapbox": cfg}),
    )
    st.plotly_chart(fig, key="station_map", on_select=pick_from_map, selection_mode="points",
                    width="stretch", config=CHART_CONFIG)


with st.sidebar:
    st.markdown(
        f'<div class="bh-brand"><div class="bh-logo">{ICON_WIND}</div><div>'
        '<div class="bh-brand-name">PM2.5 Air Quality Prediction PH</div>'
        '<div class="bh-brand-sub">PM2.5 Forecast · OpenAQ</div></div></div>',
        unsafe_allow_html=True,
    )

    available = sorted(set(available_horizons()))
    art = None
    horizon = 6
    if available:
        label_slot = st.empty()
        default_horizon = 6 if 6 in available else available[0]
        if len(available) > 1:
            horizon = st.select_slider(
                "Forecast horizon", options=available, value=default_horizon,
                format_func=lambda h: f"{h} h", label_visibility="collapsed",
            )
        else:
            horizon = available[0]
        label_slot.markdown(
            f'<div class="bh-hz"><span>Forecast horizon</span><span class="bh-pill">{horizon} h ahead</span></div>',
            unsafe_allow_html=True,
        )
        art = get_model(horizon)

    if art is not None:
        st.markdown(
            f'<div class="bh-model"><div class="bh-kicker">{ICON_MODEL}Model</div>'
            f'<div class="bh-model-name">{art["model_name"]}</div>'
            f'<div class="bh-mono">{art["n_records"]:,} hourly records · {art["n_stations"]} station(s)<br>'
            f'Trained {art["trained_at"]}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="bh-scale-title">Air quality scale (PM2.5)</div>' + scale_html(), unsafe_allow_html=True)
    st.caption("DENR DAO 2020-14 (µg/m³). Estimates only, not an official health advisory.")
    st.divider()
    with st.expander("How to use"):
        st.markdown(
            "1. **Pick a station** in the Philippines.\n"
            "2. **Choose dates** (at least 3 days).\n"
            "3. Click **Fetch data & predict**.\n"
            "4. Explore the tabs."
        )


st.markdown(
    f'<div class="bh-head"><div><h1>PM2.5 Air Quality Prediction</h1>'
    '<div class="bh-sub">Check current fine-particle levels and short-term forecasts across Philippine monitoring stations.</div></div>'
    f'<div class="bh-tz">{ICON_CLOCK}Times in PHT (UTC+8)</div></div>',
    unsafe_allow_html=True,
)

if art is None:
    st.error("No trained models found. Run `notebooks/air_quality_analysis.ipynb` to train and save the models in `models/`.")
    st.stop()


try:
    with st.spinner("Loading OpenAQ monitoring stations..."):
        locations = load_locations()
    if not locations:
        st.warning("No monitoring stations were returned by OpenAQ. Please try again later.")
        st.stop()

    station_options = {
        f"{loc.get('name') or 'Unnamed station'} (ID: {loc.get('id')})": loc for loc in locations
    }
    station_col, map_col = st.columns([7, 5], gap="large")

    with station_col:
        with st.container(border=True):
            card_head("1 · Station and dates", "Loaded from OpenAQ")
            search_col, select_col = st.columns(2, gap="medium")
            query = search_col.text_input("Search stations", placeholder="Type a name to filter...", key="station_search")
            names = list(station_options)
            filtered = [n for n in names if query.casefold() in n.casefold()] if query else names
            if not filtered:
                st.warning("No station matches that search. Try another station name.")
                st.stop()
            if st.session_state.get("station_choice") not in filtered:
                st.session_state["station_choice"] = filtered[0]
            selected_name = select_col.selectbox("Station", options=filtered, key="station_choice")
            station = station_options[selected_name]
            sensors = load_sensors(station["id"])
            if not sensors:
                st.warning("This station has no available sensors. Choose another station.")
                st.stop()

            params = [s.get("parameter", {}).get("name", "Unknown") for s in sensors]
            has_pm25 = any(p.lower() in ("pm25", "pm2.5") for p in params)

            start_col, end_col = st.columns(2, gap="medium")
            start_date = start_col.date_input("Start date", value=date.today() - timedelta(days=14),
                                              max_value=date.today(), key="start_date", format="MM/DD/YYYY")
            end_date = end_col.date_input("End date", value=date.today(), max_value=date.today(),
                                          key="end_date", format="MM/DD/YYYY")

            span = (end_date - start_date).days
            date_ok = True
            if start_date >= end_date:
                st.error("Start date must be before the end date.")
                date_ok = False
            elif span < 3:
                st.error("Please select at least 3 days of data.")
                date_ok = False
            elif span > 180:
                st.info("A long date range may take several minutes to retrieve.")

            sensor_table = pd.DataFrame([
                {"Sensor ID": s.get("id"), "Parameter": s.get("parameter", {}).get("name", "Unknown"),
                 "Unit": s.get("parameter", {}).get("units", "Unknown")} for s in sensors
            ])
            with st.expander(f"{len(sensor_table)} active sensor{'s' if len(sensor_table) != 1 else ''} at this station "
                             f"({'PM2.5 ready' if has_pm25 else 'No PM2.5 sensor'})"):
                st.dataframe(sensor_table, width="stretch", hide_index=True)
            if not has_pm25:
                st.warning("This station does not have a PM2.5 sensor, so prediction is unavailable.")

            status_col, button_col = st.columns([1.3, 1], vertical_alignment="center")
            loaded_name = st.session_state.get("dataset_station")
            status_col.caption(f"Updated forecast for {selected_name}" if loaded_name == selected_name
                               else f"Ready · {span}-day window")
            fetch_clicked = button_col.button("↻  Fetch data & predict", type="primary", width="stretch",
                                              disabled=not (date_ok and has_pm25))

    with map_col:
        with st.container(border=True):
            card_head("Station map", "Click a pin to switch")
            map_points = []
            for loc in locations:
                coords = loc.get("coordinates") or {}
                lat, lon = coords.get("latitude"), coords.get("longitude")
                if lat is None or lon is None:
                    continue
                map_points.append({
                    "lat": float(lat), "lon": float(lon),
                    "name": loc.get("name") or "Unnamed station",
                    "label": f"{loc.get('name') or 'Unnamed station'} (ID: {loc.get('id')})",
                    "selected": loc.get("id") == station.get("id"),
                })
            if map_points:
                st.session_state["map_labels"] = [p["label"] for p in map_points]
                try:
                    station_map(map_points)
                except Exception:
                    st.map(pd.DataFrame(map_points), latitude="lat", longitude="lon")
                    st.caption("Interactive map unavailable; use the dropdown to choose a station.")
                st.markdown(
                    '<div class="bh-legend"><div><span class="bh-dot" style="background:#E5484D"></span>Selected'
                    '&nbsp;&nbsp;&nbsp;<span class="bh-dot" style="background:#F59E0B"></span>Other stations</div>'
                    f'<div>Click a dot to select · {len(map_points)}/{len(locations)} mapped</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("No station coordinates are available for the map.")
except Exception as error:
    st.error(f"Could not load station information: {error}")
    st.stop()


if fetch_clicked:
    try:
        with st.spinner("Retrieving hourly measurements from OpenAQ..."):
            fetched = build_dataset(sensors, f"{start_date.isoformat()}T00:00:00Z", f"{end_date.isoformat()}T23:59:59Z")
        if fetched.empty or "pm25" not in fetched.columns or fetched["pm25"].notna().sum() == 0:
            st.warning("No PM2.5 readings were found for this period. Try another date range or station.")
        else:
            st.session_state.update(dataset=fetched, dataset_station=selected_name,
                                    dataset_start=start_date, dataset_end=end_date)
            st.success(f"Updated forecast for {selected_name} ({len(fetched):,} hourly records).")
    except Exception as error:
        st.error(f"Data retrieval failed: {error}")

if "dataset" not in st.session_state:
    st.info("Choose a station and date range, then click **Fetch data & predict** to view the results.")
    st.stop()

raw_dataset = st.session_state["dataset"].copy()
dataset = raw_dataset.copy()
dataset["datetime"] = pd.to_datetime(dataset["datetime"], utc=True).dt.tz_convert(PHT)
dataset = dataset.sort_values("datetime").reset_index(drop=True)

loaded_name = st.session_state.get("dataset_station", "Selected station")
if loaded_name != selected_name:
    st.warning(f"The results below are still for **{loaded_name}**. Click **Fetch data & predict** to load the newly selected station.")
else:
    ls, le = st.session_state.get("dataset_start"), st.session_state.get("dataset_end")
    st.caption(f"Showing **{loaded_name}** · {ls:%b %d, %Y} to {le:%b %d, %Y} · {len(locations)} OpenAQ stations available")

tab_prediction, tab_trends, tab_model, tab_data = st.tabs(["Prediction", "Trends", "Model performance", "Data"])


with tab_prediction:
    try:
        as_of, forecast_time, forecast_value, missing_sensors = forecast_latest(art, raw_dataset)
        as_of, forecast_time = to_pht(as_of), to_pht(forecast_time)
        category, category_icon, advice = pm25_category(forecast_value)
        ccolor = LABEL_COLOR.get(category, T["accent"])
        cdisplay = DISPLAY_LABEL.get(category, category)

        age = pd.Timestamp.now(tz="UTC") - as_of
        if age > pd.Timedelta(hours=24):
            st.warning(f"The newest usable reading is {age.days} day(s) old. The forecast may refer to an earlier period.")
        if missing_sensors:
            st.warning("Missing sensor values were replaced with training medians: " + ", ".join(missing_sensors))

        recorded = dataset.dropna(subset=["pm25"]).sort_values("datetime")
        if recorded.empty:
            st.warning("There are no PM2.5 readings available to display for this dataset.")
            st.stop()

        current_value = float(recorded.iloc[-1]["pm25"])
        last24 = recorded[recorded["datetime"] >= recorded["datetime"].max() - pd.Timedelta(hours=24)]
        avg24 = float(last24["pm25"].mean())
        peak_row = last24.loc[last24["pm25"].idxmax()]
        peak24, peak_time = float(peak_row["pm25"]), peak_row["datetime"]
        delta = float(forecast_value) - current_value
        delta_cls = "bh-up" if delta >= 0 else "bh-down"

        hero_col, gauge_col = st.columns([7, 5], gap="large")
        with hero_col:
            st.markdown(
                f"""
                <section class="bh-hero">
                  <div>
                    <div class="bh-hero-top">
                      <span class="bh-mono">Forecast for {forecast_time:%a %b %d, %I:%M %p} PHT</span>
                      <span class="bh-badge"><span class="bh-dot" style="background:{ccolor}"></span>{cdisplay}</span>
                    </div>
                    <div class="bh-hero-value">{float(forecast_value):.1f}<span class="bh-hero-unit">µg/m³</span></div>
                    <p class="bh-hero-advice">{advice}</p>
                  </div>
                  <div class="bh-kpis">
                    <div><div class="bh-kpi-label">Latest recorded</div>
                      <div class="bh-kpi-value">{current_value:.1f} µg/m³</div>
                      <div class="bh-kpi-sub {delta_cls}">{delta:+.1f} predicted</div></div>
                    <div><div class="bh-kpi-label">24 h average</div>
                      <div class="bh-kpi-value">{avg24:.1f} µg/m³</div>
                      <div class="bh-kpi-sub">Rolling window</div></div>
                    <div><div class="bh-kpi-label">24 h peak</div>
                      <div class="bh-kpi-value">{peak24:.1f} µg/m³</div>
                      <div class="bh-kpi-sub">At {peak_time:%I:%M %p}</div></div>
                  </div>
                </section>
                """,
                unsafe_allow_html=True,
            )
        with gauge_col:
            with st.container(border=True):
                card_head("DENR scale position", f"{horizon}-hour model", mono=True, tag="h3")
                st.plotly_chart(gauge(forecast_value), width="stretch", config=CHART_CONFIG)
                st.caption(f"Based on readings up to {as_of:%b %d, %I:%M %p} PHT")

        predictions, _ = predict_history(art, raw_dataset)
        predictions.index = to_pht(predictions.index)
        y_max = max(40.0, max(float(recorded["pm25"].max()),
                              float(predictions.max()) if len(predictions) else 0, float(forecast_value)) * 1.15)

        fig = go.Figure()
        add_bands(fig, y_max)
        fig.add_trace(go.Scatter(x=recorded["datetime"], y=recorded["pm25"], name="Recorded", mode="lines",
                                 line=dict(width=2.4, color=T["accent"])))
        fig.add_trace(go.Scatter(x=predictions.index, y=predictions.values, name="Predicted", mode="lines",
                                 line=dict(width=2.2, dash="dash", color=T["accent2"])))
        fig.add_trace(go.Scatter(x=[forecast_time], y=[forecast_value], name="Forecast", mode="markers",
                                 showlegend=False,
                                 marker=dict(size=13, color=T["accent"], line=dict(width=2, color="#FFFFFF"))))
        fig.update_yaxes(range=[0, y_max], tickvals=[0] + [b[1] for b in BANDS if b[1] < y_max])
        with st.container(border=True):
            card_head("Recorded vs. predicted PM2.5", "", tag="h3")
            st.caption("Shaded background bands indicate DENR air quality thresholds.")
            st.plotly_chart(style(fig, None, height=400), width="stretch", config=CHART_CONFIG)
    except ValueError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Prediction failed: {error}")

with tab_trends:
    readings = dataset.dropna(subset=["pm25"]).copy()
    if readings.empty:
        st.info("No PM2.5 readings are available for trend analysis.")
    else:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.markdown("### Average PM2.5 by hour of day")
                st.caption("Morning and evening rush hours typically peak in Philippine cities.")
                hourly = readings.groupby(readings["datetime"].dt.hour)["pm25"].mean()
                f = go.Figure(go.Bar(x=hourly.index, y=hourly.values,
                                     marker_color=[LABEL_COLOR.get(pm25_category(v)[0], T["accent"]) for v in hourly.values],
                                     hovertemplate="Hour %{x}:00<br>%{y:.1f} µg/m³<extra></extra>"))
                f.update_xaxes(title="Hour of day (PHT)", dtick=3)
                st.plotly_chart(style(f, height=300, ytitle="PM2.5 (µg/m³)"), width="stretch", config=CHART_CONFIG)
        with c2:
            with st.container(border=True):
                st.markdown("### Time in each air quality level")
                st.caption("Share of hours across the selected date range.")
                bins = pd.cut(readings["pm25"], bins=[-np.inf] + [b[1] for b in BANDS[:-1]] + [np.inf],
                              labels=[b[3] for b in BANDS], right=False)
                share = bins.value_counts(normalize=True).reindex([b[3] for b in BANDS]).fillna(0) * 100
                f = go.Figure(go.Bar(y=share.index, x=share.values, orientation="h", marker_color=[b[4] for b in BANDS],
                                     text=[f"{s:.1f}%" for s in share.values], textposition="outside", cliponaxis=False,
                                     hovertemplate="%{y}: %{x:.1f}% of hours<extra></extra>"))
                f.update_yaxes(autorange="reversed")
                f.update_xaxes(title="Share of hours (%)", range=[0, max(100, share.max() * 1.18)])
                st.plotly_chart(style(f, height=300), width="stretch", config=CHART_CONFIG)

        recent = readings[readings["datetime"] >= readings["datetime"].max() - pd.Timedelta(days=60)]
        pivot = recent.assign(day=recent["datetime"].dt.strftime("%Y-%m-%d"), hour=recent["datetime"].dt.hour) \
                      .pivot_table(index="day", columns="hour", values="pm25", aggfunc="mean")
        if not pivot.empty:
            f = go.Figure(go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index, colorscale="Turbo", zmin=0,
                                     zmax=float(max(40, pivot.stack().quantile(0.95))), xgap=1, ygap=1, hoverongaps=False,
                                     colorbar=dict(title="µg/m³"),
                                     hovertemplate="%{y} · %{x}:00<br>%{z:.1f} µg/m³<extra></extra>"))
            f.update_xaxes(title="Hour of day (PHT)", dtick=3)
            f.update_yaxes(type="category", autorange="reversed")
            with st.container(border=True):
                st.markdown("### PM2.5 by day and hour")
                st.caption("Hourly heatmap for up to the most recent 60 days. Gray cells have no data.")
                st.plotly_chart(style(f, height=max(350, 22 * len(pivot) + 130)), width="stretch",
                                config=CHART_CONFIG)

        daily = readings.set_index("datetime")["pm25"].resample("1D").agg(["mean", "max"]).dropna()
        if not daily.empty:
            f = go.Figure()
            f.add_trace(go.Scatter(x=daily.index, y=daily["max"], name="Daily peak", mode="lines",
                                   line=dict(width=1.8, dash="dot", color=T["accent2"])))
            f.add_trace(go.Scatter(x=daily.index, y=daily["mean"], name="Daily average", mode="lines+markers",
                                   line=dict(width=2.4, color=T["accent"])))
            with st.container(border=True):
                st.markdown("### Daily average vs. daily peak")
                st.plotly_chart(style(f, height=320, ytitle="PM2.5 (µg/m³)"), width="stretch",
                                config=CHART_CONFIG)


with tab_model:
    results = art["results"].copy()
    best_rows = results[results["Model"] == art["model_name"]]
    if results.empty or best_rows.empty:
        st.info("No model comparison results are available.")
    else:
        best = best_rows.iloc[0]
        base = results[results["Model"].str.contains("baseline", case=False, na=False)]
        pers = results[results["Model"].str.contains("Persistence", case=False, na=False)]
        base_rmse = float(base.iloc[0]["RMSE"]) if not base.empty else np.nan
        pers_rmse = float(pers.iloc[0]["RMSE"]) if not pers.empty else np.nan
        improvement = (1 - float(best["RMSE"]) / base_rmse) * 100 if base_rmse and np.isfinite(base_rmse) else np.nan

        st.caption("Evaluated on the most recent 20% of each station's history, which the model never trained on.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best model", art["model_name"])
        m2.metric("RMSE", f"{best['RMSE']:.2f} µg/m³", f"{improvement:+.1f}% vs baseline" if np.isfinite(improvement) else None)
        m3.metric("MAE", f"{best['MAE']:.2f} µg/m³")
        m4.metric("R² (explained variance)", f"{best['R²']:.3f}")
        if np.isfinite(pers_rmse) and float(best["RMSE"]) >= pers_rmse:
            st.warning("Persistence (stays same) matches or beats this model at the selected horizon.")

        summary = load_summary()
        if summary is not None and not summary.empty and summary["Horizon"].nunique() > 1:
            f = go.Figure()
            for name, g in summary.groupby("Model"):
                f.add_trace(go.Scatter(x=g["Horizon"], y=g["RMSE"], name=name, mode="lines+markers"))
            f.add_vline(x=horizon, line_dash="dash", annotation_text=f"{horizon} h selected")
            f.update_xaxes(title="Hours ahead", dtick=3)
            with st.container(border=True):
                st.plotly_chart(style(f, "RMSE across forecast horizons", height=350, ytitle="RMSE (µg/m³)"),
                                width="stretch", config=CHART_CONFIG)

        chart_data = art["chart"]
        left, right = st.columns(2, gap="large")
        with left:
            f = go.Figure(go.Bar(x=results["Model"], y=results["RMSE"], text=results["RMSE"].round(2), textposition="outside",
                                 marker_color=[T["accent"] if n == art["model_name"] else "#5A554D" for n in results["Model"]]))
            f.update_xaxes(tickangle=-18)
            with st.container(border=True):
                st.plotly_chart(style(f, "RMSE by model · lower is better", height=370, ytitle="RMSE (µg/m³)"),
                                width="stretch", config=CHART_CONFIG)
        with right:
            limit = max(float(max(chart_data["actual"].max(), chart_data["predicted"].max())) * 1.05, 1)
            f = go.Figure()
            f.add_trace(go.Scatter(x=chart_data["actual"], y=chart_data["predicted"], mode="markers", name="Test hours",
                                   marker=dict(size=5, opacity=0.5, color=T["accent"])))
            f.add_trace(go.Scatter(x=[0, limit], y=[0, limit], mode="lines", name="Perfect fit",
                                   line=dict(dash="dash", color=T["accent2"])))
            f.update_xaxes(title="Actual PM2.5", range=[0, limit], showgrid=True, gridcolor=T["grid"])
            f.update_layout(hovermode="closest")
            with st.container(border=True):
                st.plotly_chart(style(f, "Predicted vs. actual", height=370, ytitle="Predicted PM2.5"),
                                width="stretch", config=CHART_CONFIG)

        f = go.Figure()
        f.add_trace(go.Scatter(x=chart_data.index, y=chart_data["actual"], name="Actual", mode="lines",
                               line=dict(color=T["accent"], width=2)))
        f.add_trace(go.Scatter(x=chart_data.index, y=chart_data["predicted"], name=art["model_name"], mode="lines",
                               line=dict(color=T["accent2"], width=2, dash="dot")))
        with st.container(border=True):
            st.plotly_chart(style(f, f"Test period: actual vs. predicted ({horizon}h ahead)", height=330,
                                  ytitle="PM2.5 (µg/m³)"), width="stretch", config=CHART_CONFIG)

        if hasattr(art["model"], "feature_importances_"):
            imp = pd.Series(art["model"].feature_importances_, index=art["features"]).sort_values().tail(12)
            f = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=T["accent"]))
            with st.container(border=True):
                st.plotly_chart(style(f, "Top model features", height=360), width="stretch",
                                config=CHART_CONFIG)

        table = results.copy()
        table["Accuracy (%)"] = table["R²"].clip(lower=0) * 100
        with st.container(border=True):
            st.markdown("### Model comparison")
            st.dataframe(table.style.format({"MAE": "{:.2f}", "MSE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}",
                                             "Accuracy (%)": "{:.1f}%"}), width="stretch", hide_index=True)
            st.caption("Accuracy (%) is R² shown as a percentage: how much of the ups and downs in PM2.5 the model explains.")


with tab_data:
    d1, d2, d3 = st.columns(3)
    d1.metric("Hourly records", f"{len(dataset):,}")
    d2.metric("PM2.5 coverage", f"{dataset['pm25'].notna().mean():.0%}" if "pm25" in dataset else "0%")
    d3.metric("Parameters", max(0, len(dataset.columns) - 1))

    data_sorted = dataset.sort_values("datetime", ascending=False).copy()
    if "pm25" in data_sorted.columns:
        data_sorted["Level"] = data_sorted["pm25"].apply(
            lambda v: DISPLAY_LABEL.get(pm25_category(v)[0], pm25_category(v)[0]) if pd.notna(v) else "Missing")
    csv_text = data_sorted.to_csv(index=False)
    dl_col, _ = st.columns([1.15, 3.35])
    dl_col.download_button("↓  Download CSV", data=csv_text.encode("utf-8"), file_name="pm25_air_quality_data.csv",
                           mime="text/csv", width="stretch")

    display = data_sorted.copy()
    display["datetime"] = display["datetime"].dt.strftime("%Y-%m-%d %H:%M")
    with st.container(border=True):
        st.markdown("### Retrieved hourly measurements")
        st.caption("Timestamps are displayed in Philippine Time (UTC+8).")
        st.dataframe(display, width="stretch", hide_index=True, height=520)
