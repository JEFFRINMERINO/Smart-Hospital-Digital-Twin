from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app, broker
from src.simulation.hospital_env import HospitalDigitalTwinEnv


def generate_step3_visuals(output_path: str = "outputs/step3_live_flow_visuals.png"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    client = TestClient(app)

    # 1. Baseline Scenario via API
    resp_base = client.post(
        "/simulate/what-if",
        json={"duration_minutes": 1440, "arrival_rate_per_hour": 12.0, "seed": 42},
    )
    data_base = resp_base.json()
    df_base = pd.DataFrame(data_base["telemetry"])

    # 2. Surge "What-If" Scenario via API (+83% arrivals, 2 ICU beds offline)
    resp_surge = client.post(
        "/simulate/what-if",
        json={
            "duration_minutes": 1440,
            "arrival_rate_per_hour": 22.0,
            "seed": 42,
            "resource_overrides": {"icu_beds": 6},
        },
    )
    data_surge = resp_surge.json()
    df_surge = pd.DataFrame(data_surge["telemetry"])

    # 3. Compute Patient Pathway Breakdown for Flow Visualization
    twin = HospitalDigitalTwinEnv(seed_override=42)
    twin.run(duration_minutes=1440)
    acuity_disp = {}
    for p in twin.patients:
        key = (f"ESI-{p.acuity}", p.disposition)
        acuity_disp[key] = acuity_disp.get(key, 0) + 1

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    fig.suptitle(
        f"Step 3: Live State Broker ({broker.backend_mode.upper()}) & What-If Surge Impact",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Top Panel: Stacked Clinical Disposition by Triage Acuity
    ax1 = axes[0]
    esi_labels = [f"ESI-{i}" for i in range(1, 6)]
    dispositions = ["DISCHARGED_ER", "ADMITTED_WARD", "ADMITTED_ICU", "PENDING"]
    disp_colors = {
        "DISCHARGED_ER": "#2ca02c",
        "ADMITTED_WARD": "#1f77b4",
        "ADMITTED_ICU": "#d62728",
        "PENDING": "#7f7f7f",
    }

    bottom = np.zeros(len(esi_labels))
    for disp in dispositions:
        counts = np.array([acuity_disp.get((esi, disp), 0) for esi in esi_labels])
        ax1.bar(esi_labels, counts, bottom=bottom, label=disp.replace("_", " "), color=disp_colors[disp], edgecolor="black")
        for idx, c in enumerate(counts):
            if c >= 4:
                ax1.text(idx, bottom[idx] + c / 2, str(c), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        bottom += counts

    ax1.set_title("1. Clinical Pathway & Disposition Breakdown by Triage Severity", fontweight="bold")
    ax1.set_ylabel("Number of Patients (24h)")
    ax1.legend(loc="upper right", ncol=4)

    # Bottom Panel: What-If ER Queue Backlog Comparison (Baseline vs Surge)
    ax2 = axes[1]
    ax2.plot(
        df_base["hour"],
        df_base["er_queue_len"],
        label=f"Baseline (12 pts/hr, 8 ICU beds) — Avg ESI-3 Wait: {data_base['summary']['mean_er_wait_by_esi']['3']}m",
        color="#1f77b4",
        linewidth=2.2,
    )
    ax2.fill_between(df_base["hour"], df_base["er_queue_len"], color="#1f77b4", alpha=0.15)

    ax2.plot(
        df_surge["hour"],
        df_surge["er_queue_len"],
        label=f"What-If Surge (22 pts/hr, 6 ICU beds) — Avg ESI-3 Wait: {data_surge['summary']['mean_er_wait_by_esi']['3']}m",
        color="#d62728",
        linewidth=2.2,
    )
    ax2.fill_between(df_surge["hour"], df_surge["er_queue_len"], color="#d62728", alpha=0.2)

    ax2.set_title("2. 'What-If' Stress Test: ER Waiting Queue Spike Under Mass-Casualty Surge", fontweight="bold")
    ax2.set_xlabel("Simulation Hour (0 = Midnight, 12 = Noon)")
    ax2.set_ylabel("Patients Waiting in ER Queue")
    ax2.legend(loc="upper left", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=180)
    print(f"Saved Step 3 visual to: {output_path}")
    print(f"Broker events buffered: {len(broker.get_recent_events(limit=200))}")


if __name__ == "__main__":
    generate_step3_visuals()