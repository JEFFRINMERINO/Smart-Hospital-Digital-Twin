# 🏥 Smart Hospital Digital Twin

A real-time **Hospital Operations Digital Twin** combining **Discrete-Event Simulation (`SimPy`)**, a **Live Telemetry & State Broker (`FastAPI` + `WebSockets` + `Redis`/In-Memory)**, a **2-Hour Ahead Bottleneck Forecaster (`LightGBM`)**, and an **Interactive Command Center (`Streamlit` + `Plotly`)**.

---

## 🏗️ System Architecture

```text
[Hospital Blueprint YAML] ──▶ [SimPy Discrete-Event Engine]
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
         [State Broker & WebSockets]     [LightGBM Surrogate AI]
          (Live Bed & Queue Events)       (2-Hour Overload Forecast)
                     │                               │
                     └───────────────┬───────────────┘
                                     ▼
                     [Streamlit + Plotly Digital Twin UI]
                (Live Gauges, Floor-Plan Heatmap, Sankey Flow)