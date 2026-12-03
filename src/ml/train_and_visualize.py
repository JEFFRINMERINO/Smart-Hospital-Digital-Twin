from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src.ml.congestion_model import FEATURE_COLS, HospitalCongestionPredictor
from src.ml.generate_training import generate_dataset


def run_training_pipeline(
    model_path: str = "models/congestion_predictor.pkl",
    plot_path: str = "outputs/step4_ml_forecast_visuals.png",
):
    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    print("Generating 36 synthetic 48-hour hospital scenarios...")
    df_all = generate_dataset(n_scenarios=36, duration_minutes=2880)

    # Split strictly by scenario_id (first 28 scenarios train, last 8 test) to prevent time-series leakage
    train_df = df_all[df_all["scenario_id"] < 28].reset_index(drop=True)
    test_df = df_all[df_all["scenario_id"] >= 28].reset_index(drop=True)

    predictor = HospitalCongestionPredictor()
    predictor.fit(train_df)
    predictor.save(model_path)

    metrics = predictor.evaluate(test_df)
    print("Test Evaluation Metrics:", metrics)

    # Pick one high-load test scenario to visualize continuous 2-hour ahead forecasting
    sample_scenario = test_df[test_df["scenario_id"] == 30].copy()
    pred_util, pred_prob = predictor.predict(sample_scenario)
    sample_scenario["pred_er_util_2h"] = pred_util
    sample_scenario["pred_overload_prob"] = pred_prob

    # Compute overall test predictions for ROC and Residual plots
    all_pred_util, all_pred_prob = predictor.predict(test_df)
    residuals = test_df["target_er_util_2h"].values - all_pred_util
    fpr, tpr, _ = roc_curve(test_df["target_overload_2h"].values, all_pred_prob)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f"Step 4: LightGBM 2-Hour Congestion Forecaster (MAE: {metrics['mae_pct']}% | ROC-AUC: {metrics['roc_auc']})",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. Top-Left: Actual vs Predicted ER Saturation 2 Hours Ahead
    ax1 = axes[0, 0]
    time_axis = np.arange(len(sample_scenario)) * (5.0 / 60.0)
    ax1.plot(time_axis, sample_scenario["target_er_util_2h"], label="Actual ER Utilization (t + 2h)", color="#1f77b4", linewidth=2.2)
    ax1.plot(time_axis, sample_scenario["pred_er_util_2h"], label="LightGBM Predicted (t + 2h)", color="#ff7f0e", linestyle="--", linewidth=2.2)
    ax1.axhline(85.0, color="#d62728", linestyle=":", linewidth=1.8, label="Critical Overload Threshold (85%)")
    ax1.set_title("1. 2-Hour Ahead ER Saturation Forecast on Unseen Test Scenario", fontweight="bold")
    ax1.set_xlabel("Elapsed Simulation Hours")
    ax1.set_ylabel("ER Bed Utilization (%)")
    ax1.set_ylim(0, 110)
    ax1.legend(loc="lower right")

    # 2. Top-Right: Top Feature Importances
    ax2 = axes[0, 1]
    importances = predictor.regressor.feature_importances_
    sorted_idx = np.argsort(importances)[-10:]
    top_names = [FEATURE_COLS[i].replace("_", " ").title() for i in sorted_idx]
    top_vals = importances[sorted_idx]

    ax2.barh(top_names, top_vals, color="#2ca02c", edgecolor="black")
    ax2.set_title("2. Top 10 Predictive Features Driving Hospital Bottlenecks", fontweight="bold")
    ax2.set_xlabel("LightGBM Split Importance Score")

    # 3. Bottom-Left: ROC Curve for Overload Early-Warning Alarm
    ax3 = axes[1, 0]
    ax3.plot(fpr, tpr, color="#d62728", linewidth=2.5, label=f"LightGBM Alarm (AUC = {metrics['roc_auc']:.3f})")
    ax3.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Guess (AUC = 0.500)")
    ax3.set_title("3. Overload Early-Warning Classifier ROC Curve", fontweight="bold")
    ax3.set_xlabel("False Positive Rate (False Alarms)")
    ax3.set_ylabel("True Positive Rate (Caught Surges)")
    ax3.legend(loc="lower right")

    # 4. Bottom-Right: Forecast Error (Residuals) Distribution
    ax4 = axes[1, 1]
    ax4.hist(residuals, bins=35, color="#4a90e2", edgecolor="black", alpha=0.85)
    ax4.axvline(0.0, color="red", linestyle="--", linewidth=2, label="Zero Error Center")
    ax4.set_title(f"4. Forecast Error Distribution (MAE = {metrics['mae_pct']}%)", fontweight="bold")
    ax4.set_xlabel("Actual minus Predicted ER Utilization (%)")
    ax4.set_ylabel("Snapshot Count")
    ax4.legend(loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_path, dpi=180)
    print(f"Saved Step 4 ML diagnostic plot to: {plot_path}")


if __name__ == "__main__":
    run_training_pipeline()