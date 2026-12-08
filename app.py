import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from datetime import date, timedelta

from src.openaq_api import get_locations, get_sensors, build_dataset
from src.forecast import (available_horizons, load_model, load_summary, predict_history,
                          forecast_latest, pm25_category)

st.set_page_config(page_title="PM2.5 Air Quality Prediction", page_icon="🌫️", layout="wide")

PHT = dt.timezone(dt.timedelta(hours=8))   # Philippine Time (no daylight saving)
BANDS = [  # (low, high, label, colour) - US EPA PM2.5 breakpoints, µg/m³
    (0, 9.0, "Good", "#2ECC71"),
    (9.0, 35.4, "Moderate", "#F1C40F"),
    (35.4, 55.4, "Unhealthy for sensitive groups", "#E67E22"),
    (55.4, 125.4, "Unhealthy", "#E74C3C"),
    (125.4, 225.4, "Very unhealthy", "#8E44AD"),
    (225.4, 1000, "Hazardous", "#7E0023"),
]
LABEL_COLOR = {b[2]: b[3] for b in BANDS}

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
.hero {border-radius: 14px; padding: 1.2rem 1.5rem; background: rgba(128,128,128,.08);
       border-left: 8px solid var(--c); }
.hero .big {font-size: 3.2rem; font-weight: 700; line-height: 1.05;}
.hero .unit {font-size: 1.1rem; opacity: .7; margin-left: .3rem;}
.hero .lvl {font-size: 1.25rem; font-weight: 600; margin-top: .3rem;}
.hero .adv {opacity: .85; margin-top: .2rem;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem;
       background: rgba(128,128,128,.15); margin: 0 6px 4px 0;}
.legend span {display:inline-block; padding: 2px 10px; margin: 2px 6px 2px 0; border-radius: 6px;
       font-size: .78rem; color: #fff;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- helpers ----------
@st.cache_data(ttl=3600, show_spinner=False)
def load_locations():
    return get_locations()


@st.cache_data(ttl=3600, show_spinner=False)
def load_sensors(location_id):
    return get_sensors(location_id)


@st.cache_resource(show_spinner=False, max_entries=4)
def get_model(horizon):
    return load_model(horizon)


def to_pht(x):
    return x.tz_convert(PHT)


def style(fig, title=None, height=380, ytitle=None):
    fig.update_layout(
        title=title, height=height, margin=dict(t=60 if title else 20, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.2)", title=ytitle)
    return fig


def add_bands(fig, ymax):
    for lo, hi, _, col in BANDS:
        if lo < ymax:
            fig.add_hrect(y0=lo, y1=min(hi, ymax), fillcolor=col, opacity=0.09, line_width=0, layer="below")
    return fig


def gauge(value):
    top = max(150, value * 1.15)
    steps = [{"range": [lo, min(hi, top)], "color": col} for lo, hi, _, col in BANDS if lo < top]
    label, _, _ = pm25_category(value)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": " µg/m³", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, top]}, "bar": {"color": "rgba(30,30,30,.85)", "thickness": 0.25},
               "steps": steps, "threshold": {"line": {"color": "black", "width": 4}, "value": value}},
    ))
    fig.update_layout(height=260, margin=dict(t=30, b=0, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ---------- sidebar ----------
with st.sidebar:
    st.header("How to use")
    st.markdown(
        "1. **Pick a station** in the Philippines.\n"
        "2. **Choose dates** (at least 3 days; the model needs ~24 h of history).\n"
        "3. Click **Fetch data & predict**.\n"
        "4. Explore the tabs."
    )
    st.divider()
    avail = available_horizons()
    if avail:
        horizon = st.select_slider("Prediction horizon: hours ahead", options=avail,
                                   value=6 if 6 in avail else avail[0], format_func=lambda h: f"{h} h")
        art = get_model(horizon)
        if len(avail) < 24:
            st.caption(f"Only {len(avail)} of 24 horizons are trained. Re-run the notebook to train them all.")
    else:
        horizon, art = 6, None
    if art:
        st.success(f"Model: **{art['model_name']}**")
        st.caption(f"Trained on {art['n_records']:,} hourly records from {art['n_stations']} station(s) · {art['trained_at']}")
    st.divider()
    st.markdown("**Air quality scale (PM2.5)**")
    st.markdown(
        '<div class="legend">' + "".join(
            f'<span style="background:{c}">{l} · {lo:g}+</span>' for lo, _, l, c in BANDS) + "</div>",
        unsafe_allow_html=True)
    st.caption("Data: OpenAQ · US EPA breakpoints. Estimates only, not an official health advisory.")

st.title("🌫️ PM2.5 Air Quality Prediction")
st.caption("Forecast fine-particle pollution at Philippine monitoring stations, for example to plan around haze from regional smoke.")

if art is None:
    st.error("No trained models found. Run `notebooks/air_quality_analysis.ipynb` "
             "to train and save the models in `models/`.")
    st.stop()

def pick_from_map():
    """Runs when a station is clicked on the map: copy it into the station dropdown."""
    ev = st.session_state.get("station_map")
    try:
        pts = ev["selection"]["points"]
    except Exception:
        return
    labels = st.session_state.get("map_labels", [])
    if pts and 0 <= pts[0].get("point_index", -1) < len(labels):
        st.session_state["station_search"] = ""
        st.session_state["station_choice"] = labels[pts[0]["point_index"]]


def station_map(pts):
    """Clickable Plotly map. Falls back to the plain Streamlit map if needed."""
    lat0, lon0 = float(np.mean([r["lat"] for r in pts])), float(np.mean([r["lon"] for r in pts]))
    marker = dict(size=[r["size"] for r in pts], color=[r["color"] for r in pts])
    kw = dict(lat=[r["lat"] for r in pts], lon=[r["lon"] for r in pts], mode="markers", marker=marker,
              text=[r["name"] for r in pts], hovertemplate="%{text}<extra></extra>",
              selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    if hasattr(go, "Scattermap"):
        fig = go.Figure(go.Scattermap(**kw))
        fig.update_layout(map=dict(style="open-street-map", center=dict(lat=lat0, lon=lon0), zoom=4.6))
    else:
        fig = go.Figure(go.Scattermapbox(**kw))
        fig.update_layout(mapbox=dict(style="open-street-map", center=dict(lat=lat0, lon=lon0), zoom=4.6))
    fig.update_layout(height=430, margin=dict(t=0, b=0, l=0, r=0), showlegend=False,
                      clickmode="event+select", uirevision="station-map",
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, key="station_map", on_select=pick_from_map, selection_mode="points",
                    width="stretch")


# ---------- station + dates ----------
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("1 · Station and dates")
    try:
        with st.spinner("Loading monitoring stations..."):
            locations = load_locations()
        if not locations:
            st.warning("No monitoring stations were returned. Try again later.")
            st.stop()
        query = st.text_input("Search stations", placeholder="Type a name to filter...", key="station_search")
        options = {f"{l.get('name', 'Unnamed station')} (ID: {l.get('id')})": l for l in locations}
        names = [n for n in options if query.lower() in n.lower()] if query else list(options)
        if not names:
            st.warning("No station matches your search.")
            st.stop()
        selected_name = st.selectbox("Station", names, key="station_choice")
        st.caption(f"{len(locations)} stations loaded from OpenAQ")
        station = options[selected_name]
        sensors = load_sensors(station["id"])
    except Exception as e:
        st.error(f"Could not load station information: {e}")
        st.stop()

    if not sensors:
        st.warning("This station has no available sensors. Choose another station.")
        st.stop()

    params = [s.get("parameter", {}).get("name", "Unknown") for s in sensors]
    has_pm25 = any(p.lower() in ("pm25", "pm2.5") for p in params)
    sensor_table = pd.DataFrame([{
        "Sensor ID": x.get("id"),
        "Parameter": x.get("parameter", {}).get("name", "Unknown"),
        "Unit": x.get("parameter", {}).get("units", "Unknown"),
    } for x in sensors])
    st.markdown(f"**{len(sensor_table)} sensor{'s' if len(sensor_table) != 1 else ''} at this station**")
    st.dataframe(sensor_table, width="stretch", hide_index=True)
    if not has_pm25:
        st.warning("This station has no PM2.5 sensor, so prediction is unavailable. Choose another station.")

    c1, c2 = st.columns(2)
    start_date = c1.date_input("Start date", value=date.today() - timedelta(days=14), max_value=date.today())
    end_date = c2.date_input("End date", value=date.today(), max_value=date.today())
    span = (end_date - start_date).days
    date_ok = True
    if start_date >= end_date:
        st.error("Start date must be before the end date."); date_ok = False
    elif span < 3:
        st.error("Please select at least 3 days of data."); date_ok = False
    elif span > 180:
        st.info("Long date ranges can take several minutes to retrieve. The model only needs a few recent days.")

    go_btn = st.button("Fetch data & predict", type="primary", disabled=not (date_ok and has_pm25), width="stretch")

with right:
    st.subheader("Station map")
    pts = []
    for l in locations:
        c = l.get("coordinates") or {}
        if c.get("latitude") is not None and c.get("longitude") is not None:
            sel = l.get("id") == station.get("id")
            pts.append({"lat": c["latitude"], "lon": c["longitude"], "sel": sel,
                        "name": l.get("name", "Unnamed station"),
                        "label": f"{l.get('name', 'Unnamed station')} (ID: {l.get('id')})",
                        "color": "#E74C3C" if sel else "#2E86DE", "size": 18 if sel else 10})
    if pts:
        st.session_state["map_labels"] = [r["label"] for r in pts]   # same order as the map's points
        try:
            station_map(pts)
        except Exception:
            st.map(pd.DataFrame(pts), latitude="lat", longitude="lon", color="color", size="size")
            st.caption("Interactive map unavailable, so use the dropdown to choose a station.")
        st.caption(f"🔴 selected · 🔵 other stations · **click a dot to select it** · "
                   f"{len(pts)} of {len(locations)} stations have coordinates")
    else:
        st.info("The station list has no coordinates, so the map can't be drawn.")

if go_btn:
    try:
        with st.spinner("Retrieving hourly measurements..."):
            ds = build_dataset(sensors, f"{start_date.isoformat()}T00:00:00Z",
                               f"{end_date.isoformat()}T23:59:59Z")
        if ds.empty or "pm25" not in ds.columns or ds["pm25"].notna().sum() == 0:
            st.warning("No PM2.5 readings found for this period. Try another range or station.")
        else:
            st.session_state.update(dataset=ds, station=selected_name)
    except Exception as e:
        st.error(f"Data retrieval failed: {e}")

st.divider()
if "dataset" not in st.session_state:
    st.info("Choose a station and dates, then click **Fetch data & predict**.")
    st.stop()

ds = st.session_state["dataset"].copy()
ds["datetime"] = pd.to_datetime(ds["datetime"], utc=True).dt.tz_convert(PHT)
st.success(f"Showing **{st.session_state['station']}** · times in Philippine Time (PHT)")

tab_pred, tab_trend, tab_model, tab_data = st.tabs(
    ["🔮 Prediction", "📈 Trends", "🧪 Model performance", "🗂️ Data"])

# ---------- prediction ----------
with tab_pred:
    try:
        as_of, when, value, missing = forecast_latest(art, st.session_state["dataset"])
        as_of, when = to_pht(as_of), to_pht(when)
        label, icon, advice = pm25_category(value)
        color = LABEL_COLOR[label]

        age = pd.Timestamp.now(tz="UTC") - as_of
        if age > pd.Timedelta(hours=24):
            st.warning(f"The newest usable reading is {age.days} day(s) old, so this prediction refers to a past time.")
        if missing:
            st.warning("This station lacks: " + ", ".join(missing) + ". Typical training values were used instead.")

        recorded = ds.dropna(subset=["pm25"])
        current = float(recorded["pm25"].iloc[-1])
        last24 = recorded[recorded["datetime"] >= recorded["datetime"].max() - pd.Timedelta(hours=24)]["pm25"]

        a, b = st.columns([3, 2], gap="large")
        with a:
            st.markdown(
                f'<div class="hero" style="--c:{color}">'
                f'<div style="opacity:.7">Predicted PM2.5 for {when:%a %b %d, %I:%M %p} PHT</div>'
                f'<div><span class="big">{value:.1f}</span><span class="unit">µg/m³</span></div>'
                f'<div class="lvl" style="color:{color}">{icon} {label}</div>'
                f'<div class="adv">{advice}</div></div>', unsafe_allow_html=True)
            k1, k2, k3 = st.columns(3)
            k1.metric("Latest recorded", f"{current:.1f}", f"{value - current:+.1f} predicted change",
                      delta_color="inverse")
            k2.metric("24 h average", f"{last24.mean():.1f}")
            k3.metric("24 h peak", f"{last24.max():.1f}")
        with b:
            st.plotly_chart(gauge(value), width="stretch")
            st.caption(f"Based on data up to {as_of:%b %d, %I:%M %p} PHT · {horizon}-hour model")

        preds, _ = predict_history(art, st.session_state["dataset"])
        preds.index = to_pht(preds.index)
        ymax = max(float(recorded["pm25"].max()), float(preds.max()), value) * 1.15
        fig = go.Figure()
        add_bands(fig, ymax)
        fig.add_trace(go.Scatter(x=recorded["datetime"], y=recorded["pm25"], name="Recorded",
                                 mode="lines", line=dict(width=2)))
        fig.add_trace(go.Scatter(x=preds.index, y=preds.values, name=f"Predicted ({horizon}h ahead)",
                                 mode="lines", line=dict(width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=[when], y=[value], name="Latest prediction", mode="markers",
                                 marker=dict(size=16, symbol="star", color=color, line=dict(width=1.5, color="black"))))
        fig.update_yaxes(range=[0, ymax])
        st.plotly_chart(style(fig, "Recorded vs predicted PM2.5 (coloured bands = air quality levels)",
                              420, "PM2.5 (µg/m³)"), width="stretch")
    except ValueError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ---------- trends ----------
with tab_trend:
    rec = ds.dropna(subset=["pm25"]).copy()
    if rec.empty:
        st.info("No PM2.5 readings to analyse.")
    else:
        c1, c2 = st.columns(2)
        hourly = rec.groupby(rec["datetime"].dt.hour)["pm25"].mean()
        fig = go.Figure(go.Bar(
            x=hourly.index, y=hourly.values,
            marker_color=[LABEL_COLOR[pm25_category(v)[0]] for v in hourly.values],
            hovertemplate="Hour %{x}:00<br>%{y:.1f} µg/m³<extra></extra>"))
        fig.update_xaxes(title="Hour of day (PHT)", dtick=3)
        c1.plotly_chart(style(fig, "Average PM2.5 by hour of day", 340, "PM2.5 (µg/m³)"), width="stretch")

        cats = pd.cut(rec["pm25"], bins=[-np.inf] + [b[1] for b in BANDS[:-1]] + [np.inf],
                      labels=[b[2] for b in BANDS])
        share = cats.value_counts(normalize=True).reindex([b[2] for b in BANDS]).fillna(0) * 100
        fig = go.Figure(go.Bar(y=share.index, x=share.values, orientation="h",
                               marker_color=[LABEL_COLOR[k] for k in share.index],
                               hovertemplate="%{y}: %{x:.1f}% of hours<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="% of hours")
        c2.plotly_chart(style(fig, "Time spent in each air quality level", 340), width="stretch")

        recent = rec[rec["datetime"] >= rec["datetime"].max() - pd.Timedelta(days=60)]
        pv = (recent.assign(day=recent["datetime"].dt.strftime("%Y-%m-%d"), hr=recent["datetime"].dt.hour)
              .pivot_table(index="day", columns="hr", values="pm25", aggfunc="mean"))
        fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale="YlOrRd",
                                   colorbar=dict(title="µg/m³"),
                                   hovertemplate="%{y} %{x}:00<br>%{z:.1f} µg/m³<extra></extra>"))
        fig.update_xaxes(title="Hour of day (PHT)", dtick=3)
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, "PM2.5 by day and hour (last 60 days)", max(320, 14 * len(pv) + 120)),
                        width="stretch")

        daily = rec.set_index("datetime")["pm25"].resample("1D").agg(["mean", "max"]).dropna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily.index, y=daily["max"], name="Daily max", mode="lines",
                                 line=dict(width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=daily.index, y=daily["mean"], name="Daily average", mode="lines+markers",
                                 line=dict(width=2)))
        st.plotly_chart(style(fig, "Daily PM2.5", 320, "PM2.5 (µg/m³)"), width="stretch")

# ---------- model performance ----------
with tab_model:
    res = art["results"]
    best = res[res["Model"] == art["model_name"]].iloc[0]
    base = res[res["Model"].str.contains("baseline")].iloc[0]
    pers = res[res["Model"].str.contains("Persistence")].iloc[0]
    st.caption("Evaluated on the most recent 20% of each station's history, which the model never trained on.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best model", art["model_name"])
    m2.metric("RMSE", f"{best['RMSE']:.2f} µg/m³",
              f"{(1 - best['RMSE'] / base['RMSE']) * 100:+.1f}% vs baseline", delta_color="normal")
    m3.metric("MAE", f"{best['MAE']:.2f} µg/m³")
    m4.metric("R²", f"{best['R²']:.3f}")
    if best["RMSE"] >= pers["RMSE"]:
        st.warning("The simple 'stays the same' reference is as good as or better than this model at this horizon.")

    summ = load_summary()
    if summ is not None and summ["Horizon"].nunique() > 1:
        fig = go.Figure()
        for m, g in summ.groupby("Model"):
            fig.add_trace(go.Scatter(x=g["Horizon"], y=g["RMSE"], name=m, mode="lines+markers"))
        fig.add_vline(x=horizon, line_dash="dash", annotation_text=f"{horizon} h selected")
        fig.update_xaxes(title="Hours ahead", dtick=3)
        st.plotly_chart(style(fig, "Prediction error grows the further ahead we look", 360, "RMSE (µg/m³)"),
                        width="stretch")

    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(
        x=res["Model"], y=res["RMSE"], text=res["RMSE"].round(2), textposition="outside",
        marker_color=["#E74C3C" if m == art["model_name"] else "#95A5A6" for m in res["Model"]]))
    fig.update_xaxes(tickangle=-20)
    c1.plotly_chart(style(fig, "RMSE by model (lower is better)", 380, "RMSE (µg/m³)"), width="stretch")

    ch = art["chart"]
    lim = float(max(ch["actual"].max(), ch["predicted"].max())) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ch["actual"], y=ch["predicted"], mode="markers", name="Test hours",
                             marker=dict(size=5, opacity=0.45)))
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect prediction",
                             line=dict(dash="dash")))
    fig.update_xaxes(title="Actual PM2.5", range=[0, lim], showgrid=True)
    fig.update_layout(hovermode="closest")
    c2.plotly_chart(style(fig, "Predicted vs actual", 380, "Predicted PM2.5"), width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ch.index, y=ch["actual"], name="Actual", mode="lines"))
    fig.add_trace(go.Scatter(x=ch.index, y=ch["predicted"], name=art["model_name"], mode="lines"))
    st.plotly_chart(style(fig, f"Test period: actual vs predicted ({horizon}h ahead)", 340, "PM2.5 (µg/m³)"),
                    width="stretch")

    imp_model = art["model"]
    if hasattr(imp_model, "feature_importances_"):
        imp = pd.Series(imp_model.feature_importances_, index=art["features"]).sort_values().tail(12)
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h"))
        st.plotly_chart(style(fig, "What the model relies on most", 380), width="stretch")

    st.markdown("**Full comparison**")
    st.dataframe(res.style.format({"MAE": "{:.2f}", "MSE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}"}),
                 width="stretch", hide_index=True)

# ---------- data ----------
with tab_data:
    a, b, c = st.columns(3)
    a.metric("Hourly records", f"{len(ds):,}")
    b.metric("PM2.5 coverage", f"{ds['pm25'].notna().mean():.0%}")
    c.metric("Parameters", len(ds.columns) - 1)
    with st.expander("View table", expanded=True):
        st.dataframe(ds, width="stretch")
    st.download_button("Download CSV", ds.to_csv(index=False), "air_quality_data.csv", "text/csv")
