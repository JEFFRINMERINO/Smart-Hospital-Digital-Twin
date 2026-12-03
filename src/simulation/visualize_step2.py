from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.simulation.hospital_env import HospitalDigitalTwinEnv


def generate_step2_visuals(output_path: str = "outputs/step2_simulation_visuals.png"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Run 24-hour hospital simulation
    twin = HospitalDigitalTwinEnv()
    df_telemetry = twin.run(duration_minutes=1440)
    summary = twin.get_summary_metrics()

    # Prepare patient dataframe
    df_patients = pd.DataFrame([
        {
            "patient_id": p.patient_id,
            "acuity": p.acuity,
            "arrival_hour": int(p.arrival_time // 60),
            "er_wait_time": p.er_wait_time,
            "disposition": p.disposition,
        }
        for p in twin.patients
        if p.doctor_start is not None
    ])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Smart Hospital Digital Twin — 24-Hour Discrete-Event Simulation Diagnostics",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. Top-Left: Live Bed Occupancy Over 24 Hours
    ax1 = axes[0, 0]
    ax1.plot(df_telemetry["hour"], df_telemetry["er_beds_occupied"], label="ER Beds Occupied", color="#1f77b4", linewidth=2)
    ax1.axhline(df_telemetry["er_beds_cap"].iloc[0], color="#1f77b4", linestyle="--", alpha=0.6, label="ER Capacity (20)")

    ax1.plot(df_telemetry["hour"], df_telemetry["icu_beds_occupied"], label="ICU Beds Occupied", color="#d62728", linewidth=2)
    ax1.axhline(df_telemetry["icu_beds_cap"].iloc[0], color="#d62728", linestyle="--", alpha=0.6, label="ICU Capacity (8)")

    ax1.plot(df_telemetry["hour"], df_telemetry["ward_beds_occupied"], label="Ward Beds Occupied", color="#2ca02c", linewidth=2)
    ax1.axhline(df_telemetry["ward_beds_cap"].iloc[0], color="#2ca02c", linestyle="--", alpha=0.6, label="Ward Capacity (45)")

    ax1.set_title("1. Real-Time Department Bed Occupancy (24h)", fontweight="bold")
    ax1.set_xlabel("Simulation Hour (0 = Midnight, 12 = Noon)")
    ax1.set_ylabel("Occupied Beds")
    ax1.legend(loc="upper left", fontsize=8, ncol=2)

    # 2. Top-Right: ER Wait Time by ESI Triage Priority
    ax2 = axes[0, 1]
    esi_levels = [1, 2, 3, 4, 5]
    means = [summary["mean_er_wait_by_esi"][e] for e in esi_levels]
    stds = [
        df_patients[df_patients["acuity"] == e]["er_wait_time"].std()
        if len(df_patients[df_patients["acuity"] == e]) > 1
        else 0.0
        for e in esi_levels
    ]
    colors = ["#b30000", "#e34a33", "#fc8d59", "#fdbb84", "#fee8c8"]
    bars = ax2.bar([f"ESI-{e}" for e in esi_levels], means, yerr=stds, capsize=5, color=colors, edgecolor="black")
    ax2.set_title("2. Mean ER Wait Time by Triage Priority (Lower = More Critical)", fontweight="bold")
    ax2.set_ylabel("Minutes Waited Before Seeing Doctor")
    ax2.set_ylim(bottom=0)
    for bar, m in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{m:.1f}m", ha="center", fontweight="bold", fontsize=9)

    # 3. Bottom-Left: Hourly Patient Arrival Surge Pattern
    ax3 = axes[1, 0]
    hourly_counts = df_patients.groupby("arrival_hour").size().reindex(range(24), fill_value=0)
    ax3.bar(hourly_counts.index, hourly_counts.values, color="#4a90e2", edgecolor="navy", alpha=0.85)
    ax3.axvspan(10, 20, color="orange", alpha=0.15, label="Daytime Surge Window (10:00–20:00)")
    ax3.set_title("3. Stochastic Patient Arrivals per Hour (Poisson Process)", fontweight="bold")
    ax3.set_xlabel("Hour of Day")
    ax3.set_ylabel("Patients Arrived")
    ax3.set_xticks(range(0, 24, 2))
    ax3.legend(loc="upper left")

    # 4. Bottom-Right: Bottleneck Resource Utilization (%)
    ax4 = axes[1, 1]
    util_dict = summary["utilization_pct"]
    labels = [k.replace("_", " ").title() for k in util_dict.keys()]
    values = list(util_dict.values())
    bar_colors = ["#d62728" if v >= 85 else ("#ff7f0e" if v >= 65 else "#2ca02c") for v in values]

    y_pos = np.arange(len(labels))
    hbars = ax4.barh(y_pos, values, color=bar_colors, edgecolor="black")
    ax4.axvline(85, color="red", linestyle="--", label="Critical Bottleneck Threshold (85%)")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(labels)
    ax4.set_xlim(0, 110)
    ax4.set_xlabel("Resource Utilization (%)")
    ax4.set_title("4. Hospital Resource Utilization & Bottleneck Detection", fontweight="bold")
    ax4.legend(loc="lower right")
    for bar, v in zip(hbars, values):
        ax4.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=180)
    print(f"Saved diagnostic plot to: {output_path}")
    print("Summary Metrics:", summary)


if __name__ == "__main__":
    generate_step2_visuals()