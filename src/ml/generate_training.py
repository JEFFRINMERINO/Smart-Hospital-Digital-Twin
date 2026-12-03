import numpy as np
import pandas as pd

from src.simulation.hospital_env import HospitalDigitalTwinEnv

HORIZON_STEPS = 24  # 24 steps * 5 min = 120 minutes (2 hours ahead)


def build_features_from_telemetry(df: pd.DataFrame, arrival_rate: float) -> pd.DataFrame:
    """Engineers instantaneous + rolling trend features from raw simulation snapshots."""
    feat = pd.DataFrame()
    feat["hour_of_day"] = df["hour"] % 24.0
    feat["hour_sin"] = np.sin(2 * np.pi * feat["hour_of_day"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * feat["hour_of_day"] / 24.0)

    feat["er_util_pct"] = (df["er_beds_occupied"] / df["er_beds_cap"]) * 100.0
    feat["icu_util_pct"] = (df["icu_beds_occupied"] / df["icu_beds_cap"]) * 100.0
    feat["ward_util_pct"] = (df["ward_beds_occupied"] / df["ward_beds_cap"]) * 100.0
    feat["doc_util_pct"] = (df["er_doctors_busy"] / df["er_doctors_cap"]) * 100.0
    feat["ct_util_pct"] = (df["ct_busy"] / df["ct_cap"]) * 100.0

    feat["er_queue_len"] = df["er_queue_len"]
    feat["icu_queue_len"] = df["icu_queue_len"]
    feat["ward_queue_len"] = df["ward_queue_len"]
    feat["arrival_rate_hr"] = arrival_rate

    # Rolling 30-minute (6-step) velocity features: is congestion rising or falling?
    feat["er_util_delta_30m"] = feat["er_util_pct"].diff(6).fillna(0.0)
    feat["er_queue_delta_30m"] = feat["er_queue_len"].diff(6).fillna(0.0)
    feat["arrivals_last_30m"] = df["total_arrivals_so_far"].diff(6).fillna(0.0)

    # Future targets (2 hours ahead)
    feat["target_er_util_2h"] = feat["er_util_pct"].shift(-HORIZON_STEPS)
    feat["target_overload_2h"] = (feat["target_er_util_2h"] >= 85.0).astype(int)

    return feat.dropna(subset=["target_er_util_2h"]).reset_index(drop=True)


def generate_dataset(n_scenarios: int = 36, duration_minutes: int = 2880) -> pd.DataFrame:
    """Runs multiple randomized hospital scenarios to generate supervised ML training data."""
    rng = np.random.default_rng(42)
    all_frames = []

    for idx in range(n_scenarios):
        # Vary arrival rates across calm (8), normal (12), and surge (21) days
        rate = float(rng.uniform(8.0, 21.0))
        twin = HospitalDigitalTwinEnv(seed_override=1000 + idx, arrival_rate_override=rate)
        df_raw = twin.run(duration_minutes=duration_minutes)

        df_feat = build_features_from_telemetry(df_raw, arrival_rate=rate)
        df_feat["scenario_id"] = idx
        all_frames.append(df_feat)

    return pd.concat(all_frames, ignore_index=True)