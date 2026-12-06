from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.data.load_real_mimic import extract_real_hospital_statistics
from src.ml.congestion_model import HospitalCongestionPredictor
from src.ml.generate_training import generate_dataset
from src.simulation.hospital_env import HospitalDigitalTwinEnv


def generate_training_and_calibration_plots(
    output_path: str = "outputs/step4_training_curves_and_diagnostics.png",
):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Extract real empirical statistics from downloaded Kaggle MIMIC-IV dataset
    mimic_stats = extract_real_hospital_statistics("data/raw")
    df_real = mimic_stats["hourly_profile"]
    print(
        f"Loaded Real MIMIC-IV Dataset: {mimic_stats['total_real_admissions']} admissions, "
        f"{mimic_stats['total_real_icu_stays']} ICU stays."
    )

    # 2. Generate train/val trajectories and train LightGBM with loss tracking
    df_all = generate_dataset(n_scenarios=36, duration_minutes=2880)
    train_df = df_all[df_all["scenario_id"] < 28].reset_index(drop=True)
    val_df = df_all[df_all["scenario_id"] >= 28].reset_index(drop=True)

    predictor = HospitalCongestionPredictor()
    predictor.fit(train_df, df_val=val_df)
    predictor.save("models/congestion_predictor.pkl")

    _, val_probs = predictor.predict(val_df)
    y_true = val_df["target_overload_2h"].values
    precision, recall, _ = precision_recall_curve(y_true, val_probs)
    ap_score = average_precision_score(y_true, val_probs)

    # 3. Compare Digital Twin hourly arrivals against real MIMIC-IV arrivals
    twin = HospitalDigitalTwinEnv(seed_override=42, arrival_rate_override=12.0)
    twin.run(duration_minutes=1440 * 5)
    sim_hours = [int(p.arrival_time // 60) % 24 for p in twin.patients]
    sim_counts = pd.Series(sim_hours).value_counts().reindex(range(24), fill_value=0)
    sim_share = sim_counts / sim_counts.sum()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "LightGBM Training/Validation Loss Curves & Real MIMIC-IV Empirical Calibration",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Top-Left: Regressor Training vs Validation RMSE Loss Curve
    ax1 = axes[0, 0]
    train_rmse = predictor.reg_evals_["train"]["rmse"]
    val_rmse = predictor.reg_evals_["validation"]["rmse"]
    iters = np.arange(1, len(train_rmse) + 1)
    ax1.plot(iters, train_rmse, label="Train RMSE Loss", color="#1f77b4", linewidth=2.2)
    ax1.plot(iters, val_rmse, label="Validation RMSE Loss", color="#ff7f0e", linewidth=2.2)
    best_iter = int(np.argmin(val_rmse)) + 1
    ax1.axvline(best_iter, color="green", linestyle="--", label=f"Best Validation Iter ({best_iter})")
    ax1.set_title("1. Regressor Learning Curve: Train vs. Validation RMSE", fontweight="bold")
    ax1.set_xlabel("Boosting Iteration (Trees)")
    ax1.set_ylabel("RMSE (% ER Bed Utilization)")
    ax1.legend(loc="upper right")

    # Top-Right: Classifier Training vs Validation Binary Log-Loss Curve
    ax2 = axes[0, 1]
    train_loss = predictor.cls_evals_["train"]["binary_logloss"]
    val_loss = predictor.cls_evals_["validation"]["binary_logloss"]
    ax2.plot(iters, train_loss, label="Train Binary Log-Loss", color="#2ca02c", linewidth=2.2)
    ax2.plot(iters, val_loss, label="Validation Binary Log-Loss", color="#d62728", linewidth=2.2)
    ax2.set_title("2. Classifier Learning Curve: Train vs. Validation Log-Loss", fontweight="bold")
    ax2.set_xlabel("Boosting Iteration (Trees)")
    ax2.set_ylabel("Binary Cross-Entropy Log-Loss")
    ax2.legend(loc="upper right")

    # Bottom-Left: Precision-Recall Curve + Confusion Matrix
    ax3 = axes[1, 0]
    ax3.plot(recall, precision, color="#9467bd", linewidth=2.5, label=f"Precision-Recall (AP = {ap_score:.3f})")
    ax3.set_title("3. Overload Alarm Precision-Recall Curve", fontweight="bold")
    ax3.set_xlabel("Recall (Fraction of Real Surges Caught)")
    ax3.set_ylabel("Precision (Fraction of Alarms That Were Real)")
    ax3.legend(loc="lower left")

    cm = confusion_matrix(y_true, (val_probs >= 0.5).astype(int))
    cm_text = f"Confusion Matrix (Thresh=0.50)\nTN={cm[0,0]}  FP={cm[0,1]}\nFN={cm[1,0]}  TP={cm[1,1]}"
    ax3.text(
        0.05,
        0.22,
        cm_text,
        transform=ax3.transAxes,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
        fontsize=9,
        family="monospace",
    )

    # Bottom-Right: Real MIMIC-IV Admissions vs Digital Twin Hourly Share
    ax4 = axes[1, 1]
    ax4.plot(
        df_real["hour"],
        df_real["real_mimic_arrival_share"] * 100,
        marker="o",
        label=f"Real MIMIC-IV Admissions (n={mimic_stats['total_real_admissions']})",
        color="#111111",
        linewidth=2.2,
    )
    ax4.bar(
        sim_share.index,
        sim_share.values * 100,
        alpha=0.55,
        color="#4a90e2",
        edgecolor="navy",
        label="Digital Twin Simulated Hourly Share",
    )
    ax4.set_title("4. Real Kaggle MIMIC-IV Admissions vs. Digital Twin Calibration", fontweight="bold")
    ax4.set_xlabel("Hour of Day (0–23)")
    ax4.set_ylabel("Share of Daily Arrivals (%)")
    ax4.set_xticks(range(0, 24, 2))
    ax4.legend(loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=180)
    print(f"Saved training loss & real MIMIC-IV calibration plots to: {output_path}")


if __name__ == "__main__":
    generate_training_and_calibration_plots()