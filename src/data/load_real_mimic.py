from pathlib import Path
import pandas as pd


def find_mimic_file(base_dir: str, filename: str) -> Path:
    matches = list(Path(base_dir).rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside {base_dir}. "
            "Run: kaggle datasets download -d montassarba/mimic-iv-clinical-database-demo-2-2 -p data/raw --unzip"
        )
    return matches[0]


def extract_real_hospital_statistics(raw_dir: str = "data/raw") -> dict:
    """Parses real MIMIC-IV hospital admissions and ICU stay tables into empirical parameters."""
    adm_path = find_mimic_file(raw_dir, "admissions.csv*")
    icu_path = find_mimic_file(raw_dir, "icustays.csv*")

    df_adm = pd.read_csv(adm_path)
    df_icu = pd.read_csv(icu_path)

    df_adm["admittime"] = pd.to_datetime(df_adm["admittime"])
    df_adm["dischtime"] = pd.to_datetime(df_adm["dischtime"])
    df_adm["arrival_hour"] = df_adm["admittime"].dt.hour

    hourly_counts = df_adm["arrival_hour"].value_counts().reindex(range(24), fill_value=0)
    hourly_share = (hourly_counts / hourly_counts.sum()).reset_index()
    hourly_share.columns = ["hour", "real_mimic_arrival_share"]

    # Real ICU admission probability and median ICU length of stay (converted from days to minutes)
    icu_admission_rate = len(df_icu["hadm_id"].unique()) / max(1, len(df_adm["hadm_id"].unique()))
    median_icu_stay_min = float(df_icu["los"].dropna().median() * 24.0 * 60.0)

    Path("data").mkdir(parents=True, exist_ok=True)
    hourly_share.to_csv("data/mimic_empirical_stats.csv", index=False)

    return {
        "total_real_admissions": int(len(df_adm)),
        "total_real_icu_stays": int(len(df_icu)),
        "real_icu_admission_rate": round(icu_admission_rate, 3),
        "real_median_icu_los_min": round(median_icu_stay_min, 1),
        "hourly_profile": hourly_share,
    }


if __name__ == "__main__":
    stats = extract_real_hospital_statistics()
    print("Extracted Real MIMIC-IV Hospital Statistics:")
    for k, v in stats.items():
        if k != "hourly_profile":
            print(f"  {k}: {v}")