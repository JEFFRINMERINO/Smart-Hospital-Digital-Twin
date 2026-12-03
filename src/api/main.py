import asyncio
from typing import Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from src.broker.state_store import HospitalStateBroker
from src.simulation.hospital_env import HospitalDigitalTwinEnv

app = FastAPI(
    title="Smart Hospital Digital Twin API",
    description="Real-time telemetry broker, What-If simulator, and WebSocket streamer.",
    version="1.0.0",
)

broker = HospitalStateBroker()


class WhatIfRequest(BaseModel):
    duration_minutes: int = Field(default=1440, ge=60, le=10080)
    arrival_rate_per_hour: float = Field(default=12.0, ge=1.0, le=60.0)
    seed: int = Field(default=42)
    resource_overrides: Optional[Dict[str, int]] = Field(
        default=None,
        description="Optional overrides e.g. {'icu_beds': 6, 'er_doctors': 4}",
    )


@app.get("/health")
def health_check():
    return {"status": "online", "broker_backend": broker.backend_mode}


@app.get("/state")
def get_live_state():
    state = broker.get_latest_state()
    if not state:
        # Initialize with baseline snapshot if no simulation has streamed yet
        twin = HospitalDigitalTwinEnv()
        state = twin.get_current_state()
    return {"broker": broker.backend_mode, "state": state}


@app.get("/events")
def get_recent_events(limit: int = 30):
    return {"count": limit, "events": broker.get_recent_events(limit=limit)}


@app.post("/simulate/what-if")
def run_what_if_scenario(req: WhatIfRequest):
    """Runs an on-demand Digital Twin scenario and returns KPIs + time-series telemetry."""
    twin = HospitalDigitalTwinEnv(
        event_callback=broker.publish_event,
        seed_override=req.seed,
        arrival_rate_override=req.arrival_rate_per_hour,
        resource_overrides=req.resource_overrides,
    )
    df_telemetry = twin.run(duration_minutes=req.duration_minutes)
    summary = twin.get_summary_metrics()
    return {
        "scenario": {
            "arrival_rate_per_hour": req.arrival_rate_per_hour,
            "resource_overrides": req.resource_overrides or {},
        },
        "summary": summary,
        "telemetry": df_telemetry.to_dict(orient="records"),
    }


@app.websocket("/ws/live-twin")
async def websocket_live_twin(websocket: WebSocket, speed_ms: int = 80):
    """
    Streams simulated hospital state snapshots step-by-step over WebSocket
    to power real-time Digital Twin visualizations.
    """
    await websocket.accept()
    twin = HospitalDigitalTwinEnv(event_callback=broker.publish_event)
    df_telemetry = twin.run(duration_minutes=1440)

    try:
        for row in df_telemetry.to_dict(orient="records"):
            await websocket.send_json(row)
            await asyncio.sleep(max(10, speed_ms) / 1000.0)
        await websocket.send_json({"status": "SIMULATION_COMPLETE"})
    except WebSocketDisconnect:
        pass