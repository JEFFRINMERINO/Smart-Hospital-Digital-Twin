import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ml.congestion_model import HospitalCongestionPredictor
from src.ml.generate_training import build_features_from_telemetry
from src.simulation.hospital_env import HospitalDigitalTwinEnv

st.set_page_config(
    page_title="Smart Hospital Digital Twin",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Smart Hospital Digital Twin — Real-Time Command Center")
st.caption(
    "Discrete-Event Simulation (SimPy) + Live Telemetry + LightGBM 2-Hour Bottleneck Forecaster"
)

# Sidebar "What-If" Controls
st.sidebar.header("🎛️ Digital Twin 'What-If' Controls")
arrival_rate = st.sidebar.slider("Patient Arrival Rate (patients/hr)", 5.0, 30.0, 13.0, 0.5)
sim_hours = st.sidebar.slider("Simulation Horizon (hours)", 12, 72, 24, 6)
seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=42)

st.sidebar.subheader("Hospital Resource Capacity")
er_beds = st.sidebar.slider("ER Beds", 8, 40, 20)
er_doctors = st.sidebar.slider("ER Doctors", 2, 15, 6)
icu_beds = st.sidebar.slider("ICU Beds", 2, 20, 8)
ward_beds = st.sidebar.slider("General Ward Beds", 15, 90, 45)
ct_scanners = st.sidebar.slider("CT Scanners", 1, 6, 2)

live_replay = st.sidebar.checkbox("▶️ Animate Live Twin Scrubbing", value=False)

# Run Simulation with current sidebar parameters
overrides = {
    "er_beds": er_beds,
    "er_doctors": er_doctors,
    "icu_beds": icu_beds,
    "general_ward_beds": ward_beds,
    "ct_scanners": ct_scanners,
}
twin = HospitalDigitalTwinEnv(
    seed_override=int(seed),
    arrival_rate_override=float(arrival_rate),
    resource_overrides=overrides,
)
df_tel = twin.run(duration_minutes=sim_hours * 60)
summary = twin.get_summary_metrics()

# Load trained LightGBM model if available
model_path = Path("models/congestion_predictor.pkl")
df_features = build_features_from_telemetry(df_tel, arrival_rate=float(arrival_rate))
if model_path.exists() and len(df_features) > 0:
    predictor = HospitalCongestionPredictor.load(str(model_path))
    pred_util, pred_prob = predictor.predict(df_features)
    df_features["pred_er_util_2h"] = pred_util
    df_features["pred_overload_prob"] = pred_prob
else:
    df_features["pred_er_util_2h"] = df_features["er_util_pct"]
    df_features["pred_overload_prob"] = 0.0

# Time scrubber slider (or animated replay)
max_idx = len(df_tel) - 1
if live_replay:
    placeholder = st.empty()
    step_idx = st.session_state.get("replay_idx", 0)
    if step_idx >= max_idx:
        step_idx = 0
    st.session_state["replay_idx"] = step_idx + 2
else:
    step_idx = st.slider(
        "🕒 Inspect Hospital State at Time Snapshot (5-min intervals)",
        min_value=0,
        max_value=max_idx,
        value=min(max_idx, max_idx // 2),
    )

snap = df_tel.iloc[step_idx]
current_hr = snap["hour"]

# Top KPI Metrics Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Current Sim Clock", f"{current_hr:.1f} hrs")
k2.metric("Total Arrivals (Full Run)", summary["total_arrivals"])
k3.metric("Avg ESI-1 Wait (Critical)", f"{summary['mean_er_wait_by_esi'][1]:.1f} min")
k4.metric("Avg ESI-3 Wait (Urgent)", f"{summary['mean_er_wait_by_esi'][3]:.1f} min")
k5.metric("ER Queue Depth Now", int(snap["er_queue_len"]))

# AI Early-Warning Banner
feat_idx = min(step_idx, len(df_features) - 1)
risk_prob = float(df_features.iloc[feat_idx]["pred_overload_prob"])
forecast_util = float(df_features.iloc[feat_idx]["pred_er_util_2h"])

if risk_prob >= 0.70:
    st.error(
        f"🚨 **AI EARLY WARNING (2 Hours Ahead):** {risk_prob*100:.1f}% probability of critical ER overload! "
        f"Forecasted ER saturation in 2 hours: **{forecast_util:.1f}%**. Recommend activating surge beds."
    )
elif risk_prob >= 0.40:
    st.warning(
        f"⚠️ **MODERATE CONGESTION ADVISORY:** {risk_prob*100:.1f}% overload risk in 2 hours "
        f"(Forecasted ER utilization: **{forecast_util:.1f}%**)."
    )
else:
    st.success(
        f"✅ **NORMAL OPERATIONS:** Low 2-hour overload risk ({risk_prob*100:.1f}%). "
        f"Forecasted ER utilization in 2 hours: **{forecast_util:.1f}%**."
    )

# Row 1: Live Department Utilization Gauges
st.subheader("1. Live Department Capacity Gauges")
g1, g2, g3, g4 = st.columns(4)


def make_gauge(title: str, value: float, capacity: float):
    pct = (value / max(1.0, capacity)) * 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%"},
            title={"text": f"{title}<br>({int(value)}/{int(capacity)})", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#d62728" if pct >= 85 else ("#ff7f0e" if pct >= 65 else "#2ca02c")},
                "steps": [
                    {"range": [0, 65], "color": "#e8f5e9"},
                    {"range": [65, 85], "color": "#fff3e0"},
                    {"range": [85, 100], "color": "#ffebee"},
                ],
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=15, r=15, t=45, b=10))
    return fig


g1.plotly_chart(make_gauge("ER Beds", snap["er_beds_occupied"], snap["er_beds_cap"]), use_container_width=True)
g2.plotly_chart(make_gauge("ICU Beds", snap["icu_beds_occupied"], snap["icu_beds_cap"]), use_container_width=True)
g3.plotly_chart(make_gauge("General Ward", snap["ward_beds_occupied"], snap["ward_beds_cap"]), use_container_width=True)
g4.plotly_chart(make_gauge("CT Scanners", snap["ct_busy"], snap["ct_cap"]), use_container_width=True)

# Row 2: Floor-Plan Bed Heatmap + 2-Hour AI Forecast Curve
c_left, c_right = st.columns([1, 1.4])

with c_left:
    st.subheader("2. Virtual Hospital Bed Floor-Plan")
    # Build visual grid of beds (1 = Occupied, 0 = Free)
    departments = [
        ("ER Bays", int(snap["er_beds_occupied"]), int(snap["er_beds_cap"])),
        ("ICU Pods", int(snap["icu_beds_occupied"]), int(snap["icu_beds_cap"])),
        ("Ward Beds", int(snap["ward_beds_occupied"]), int(snap["ward_beds_cap"])),
    ]
    z_rows = []
    y_labels = []
    max_cols = max(d[2] for d in departments)
    for name, occ, cap in departments:
        row = [1.0] * occ + [0.0] * (cap - occ) + [np.nan] * (max_cols - cap)
        z_rows.append(row)
        y_labels.append(f"{name} ({occ}/{cap})")

    fig_floor = go.Figure(
        data=go.Heatmap(
            z=z_rows,
            y=y_labels,
            colorscale=[[0.0, "#2ca02c"], [1.0, "#d62728"]],
            showscale=False,
            xgap=3,
            ygap=8,
        )
    )
    fig_floor.update_layout(
        title="Green = Free Bed | Red = Occupied Bed",
        height=320,
        xaxis_title="Bed Slot Index",
        margin=dict(l=10, r=10, t=40, b=20),
    )
    st.plotly_chart(fig_floor, use_container_width=True)

with c_right:
    st.subheader("3. Real-Time Telemetry & LightGBM 2-Hour Forecast")
    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(
            x=df_tel["hour"],
            y=(df_tel["er_beds_occupied"] / df_tel["er_beds_cap"]) * 100.0,
            name="Actual ER Utilization (%)",
            line=dict(color="#1f77b4", width=2.5),
        )
    )
    fig_ts.add_trace(
        go.Scatter(
            x=df_tel["hour"].iloc[: len(df_features)] + 2.0,
            y=df_features["pred_er_util_2h"],
            name="AI Forecast (2h Ahead)",
            line=dict(color="#ff7f0e", width=2.2, dash="dash"),
        )
    )
    fig_ts.add_vline(x=current_hr, line_color="black", line_dash="dot", annotation_text="Now")
    fig_ts.add_hline(y=85.0, line_color="red", line_dash="dash", annotation_text="Overload (85%)")
    fig_ts.update_layout(
        height=320,
        xaxis_title="Simulation Hour",
        yaxis_title="Utilization (%)",
        yaxis_range=[0, 105],
        margin=dict(l=10, r=10, t=30, b=20),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

# Row 3: Interactive Patient Journey Sankey Diagram
st.subheader("4. End-to-End Patient Flow Sankey Diagram")
nodes = [
    "ESI-1 (Critical)",
    "ESI-2 (Emergent)",
    "ESI-3 (Urgent)",
    "ESI-4 (Less Urgent)",
    "ESI-5 (Minor)",
    "Radiology CT Scan",
    "Direct ER Consult",
    "Admitted ICU",
    "Admitted General Ward",
    "Discharged Home",
]
node_idx = {name: i for i, name in enumerate(nodes)}
links_count = {}

for p in twin.patients:
    src_node = nodes[p.acuity - 1]
    mid_node = "Radiology CT Scan" if p.needed_ct else "Direct ER Consult"
    links_count[(src_node, mid_node)] = links_count.get((src_node, mid_node), 0) + 1

    if p.disposition == "ADMITTED_ICU":
        dst_node = "Admitted ICU"
    elif p.disposition == "ADMITTED_WARD":
        dst_node = "Admitted General Ward"
    else:
        dst_node = "Discharged Home"
    links_count[(mid_node, dst_node)] = links_count.get((mid_node, dst_node), 0) + 1

sources = [node_idx[s] for (s, _) in links_count.keys()]
targets = [node_idx[t] for (_, t) in links_count.keys()]
values = list(links_count.values())

fig_sankey = go.Figure(
    data=[
        go.Sankey(
            node=dict(pad=15, thickness=20, label=nodes, color="#4a90e2"),
            link=dict(source=sources, target=targets, value=values),
        )
    ]
)
fig_sankey.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig_sankey, use_container_width=True)

if live_replay:
    time.sleep(0.25)
    st.rerun()