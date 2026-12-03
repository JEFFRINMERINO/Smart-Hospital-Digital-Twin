from src.simulation.hospital_env import HospitalDigitalTwinEnv


def test_simulation_capacity_and_priority_invariants():
    twin = HospitalDigitalTwinEnv(seed_override=101, arrival_rate_override=15.0)
    df = twin.run(duration_minutes=720)
    summary = twin.get_summary_metrics()

    # 1. Capacity bounds must never be violated
    assert (df["er_beds_occupied"] <= df["er_beds_cap"]).all()
    assert (df["icu_beds_occupied"] <= df["icu_beds_cap"]).all()
    assert (df["ward_beds_occupied"] <= df["ward_beds_cap"]).all()

    # 2. Priority triage check: ESI-1 must wait less than ESI-5 under load
    assert summary["mean_er_wait_by_esi"][1] <= summary["mean_er_wait_by_esi"][5]

    # 3. Event stream check
    assert len(twin.event_history) > 0
    assert summary["total_arrivals"] > 50