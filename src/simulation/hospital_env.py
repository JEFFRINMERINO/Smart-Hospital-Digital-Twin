import random
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import simpy
import yaml

from src.simulation.entities import Patient


class HospitalDigitalTwinEnv:
    """Discrete-Event Simulation engine for the Smart Hospital Digital Twin."""

    def __init__(
        self,
        config_path: str = "configs/hospital_topology.yaml",
        event_callback: Optional[Callable[[dict], None]] = None,
        seed_override: Optional[int] = None,
        arrival_rate_override: Optional[float] = None,
        resource_overrides: Optional[Dict[str, int]] = None,
    ):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.seed = seed_override if seed_override is not None else self.config["simulation"]["random_seed"]
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)

        self.arrival_rate = (
            arrival_rate_override
            if arrival_rate_override is not None
            else self.config["simulation"]["arrival_rate_per_hour"]
        )

        # Merge default resources with any "What-If" overrides
        self.res_counts = dict(self.config["resources"])
        if resource_overrides:
            self.res_counts.update(resource_overrides)

        self.env = simpy.Environment()
        self.event_callback = event_callback

        # PriorityResources ensure ESI-1 patients jump ahead of ESI-5 patients
        self.triage_nurses = simpy.PriorityResource(self.env, capacity=self.res_counts["triage_nurses"])
        self.er_doctors = simpy.PriorityResource(self.env, capacity=self.res_counts["er_doctors"])
        self.er_beds = simpy.PriorityResource(self.env, capacity=self.res_counts["er_beds"])
        self.ct_scanners = simpy.PriorityResource(self.env, capacity=self.res_counts["ct_scanners"])
        self.icu_beds = simpy.PriorityResource(self.env, capacity=self.res_counts["icu_beds"])
        self.ward_beds = simpy.PriorityResource(self.env, capacity=self.res_counts["general_ward_beds"])

        # Tracking records
        self.patients: List[Patient] = []
        self.snapshots: List[dict] = []
        self.event_history: List[dict] = []
        self._busy_time: Dict[str, float] = {k: 0.0 for k in self.res_counts}

    def _emit_event(self, event_type: str, patient: Patient, details: str = ""):
        """Records and optionally broadcasts a real-time state change event."""
        event = {
            "timestamp_min": round(self.env.now, 2),
            "event_type": event_type,
            "patient_id": patient.patient_id,
            "acuity": patient.acuity,
            "disposition": patient.disposition,
            "details": details,
            "occupancy": self.get_current_state(),
        }
        self.event_history.append(event)
        patient.events_log.append(event)
        if self.event_callback:
            self.event_callback(event)

    def get_current_state(self) -> dict:
        """Returns instantaneous occupancy and queue depth across all hospital units."""
        return {
            "time_min": round(self.env.now, 2),
            "triage_busy": self.triage_nurses.count,
            "triage_cap": self.triage_nurses.capacity,
            "er_doctors_busy": self.er_doctors.count,
            "er_doctors_cap": self.er_doctors.capacity,
            "er_beds_occupied": self.er_beds.count,
            "er_beds_cap": self.er_beds.capacity,
            "er_queue_len": len(self.er_beds.queue) + len(self.er_doctors.queue),
            "ct_busy": self.ct_scanners.count,
            "ct_cap": self.ct_scanners.capacity,
            "icu_beds_occupied": self.icu_beds.count,
            "icu_beds_cap": self.icu_beds.capacity,
            "icu_queue_len": len(self.icu_beds.queue),
            "ward_beds_occupied": self.ward_beds.count,
            "ward_beds_cap": self.ward_beds.capacity,
            "ward_queue_len": len(self.ward_beds.queue),
        }

    def _sample_acuity(self) -> int:
        dist = self.config["acuity_distribution"]
        levels = [int(k) for k in dist.keys()]
        weights = [float(v) for v in dist.values()]
        return self.rng.choices(levels, weights=weights, k=1)[0]

    def _exp_time(self, mean_minutes: float) -> float:
        return max(1.0, float(self.np_rng.exponential(scale=mean_minutes)))

    def patient_journey(self, patient: Patient):
        """Simulates a patient's full clinical workflow from arrival to discharge."""
        st = self.config["service_times_minutes"]
        probs = self.config["routing_probabilities"]
        self._emit_event("ARRIVAL", patient, f"Arrived with ESI-{patient.acuity}")

        # 1. Triage Assessment
        with self.triage_nurses.request(priority=patient.acuity) as req:
            yield req
            patient.triage_start = self.env.now
            dur = self._exp_time(st["triage_mean"])
            yield self.env.timeout(dur)
            self._busy_time["triage_nurses"] += dur
            patient.triage_end = self.env.now

        # 2. Acquire ER Bed & Consult ER Doctor
        er_bed_req = self.er_beds.request(priority=patient.acuity)
        yield er_bed_req
        patient.er_bed_assigned = self.env.now
        self._emit_event("ER_BED_ASSIGNED", patient, "Assigned to ER Bay")

        with self.er_doctors.request(priority=patient.acuity) as doc_req:
            yield doc_req
            patient.doctor_start = self.env.now
            dur = self._exp_time(st["er_consult_mean"])
            yield self.env.timeout(dur)
            self._busy_time["er_doctors"] += dur
            patient.doctor_end = self.env.now

        # 3. Optional Diagnostic CT Scan
        if self.rng.random() < probs["needs_ct_scan"][patient.acuity]:
            patient.needed_ct = True
            with self.ct_scanners.request(priority=patient.acuity) as ct_req:
                yield ct_req
                patient.ct_start = self.env.now
                self._emit_event("CT_SCAN_START", patient, "Entered Radiology CT")
                dur = self._exp_time(st["ct_scan_mean"])
                yield self.env.timeout(dur)
                self._busy_time["ct_scanners"] += dur
                patient.ct_end = self.env.now

        # 4. Disposition Decision: ICU, General Ward, or Home Discharge
        roll = self.rng.random()
        p_icu = probs["admit_to_icu"][patient.acuity]
        p_ward = probs["admit_to_ward"][patient.acuity]

        if roll < p_icu:
            # Patient holds ER bed ("ER Boarding") until an ICU bed opens
            icu_req = self.icu_beds.request(priority=patient.acuity)
            yield icu_req
            self.er_beds.release(er_bed_req)
            self._busy_time["er_beds"] += self.env.now - patient.er_bed_assigned

            patient.disposition = "ADMITTED_ICU"
            patient.admission_time = self.env.now
            self._emit_event("ADMITTED_ICU", patient, "Transferred to ICU")

            stay = self._exp_time(st["icu_stay_mean"])
            yield self.env.timeout(stay)
            self._busy_time["icu_beds"] += stay
            self.icu_beds.release(icu_req)

        elif roll < (p_icu + p_ward):
            ward_req = self.ward_beds.request(priority=patient.acuity)
            yield ward_req
            self.er_beds.release(er_bed_req)
            self._busy_time["er_beds"] += self.env.now - patient.er_bed_assigned

            patient.disposition = "ADMITTED_WARD"
            patient.admission_time = self.env.now
            self._emit_event("ADMITTED_WARD", patient, "Transferred to General Ward")

            stay = self._exp_time(st["ward_stay_mean"])
            yield self.env.timeout(stay)
            self._busy_time["general_ward_beds"] += stay
            self.ward_beds.release(ward_req)

        else:
            patient.disposition = "DISCHARGED_ER"
            self.er_beds.release(er_bed_req)
            self._busy_time["er_beds"] += self.env.now - patient.er_bed_assigned

        patient.discharge_time = self.env.now
        self._emit_event("DISCHARGED", patient, f"Completed care ({patient.disposition})")

    def arrival_generator(self):
        """Generates arriving patients following a non-homogeneous Poisson process."""
        patient_counter = 0
        while True:
            # Time-of-day surge multiplier (busier between 10:00 AM and 8:00 PM)
            hour_of_day = (self.env.now / 60.0) % 24
            surge_factor = 1.35 if 10 <= hour_of_day <= 20 else 0.75
            effective_rate_per_min = (self.arrival_rate * surge_factor) / 60.0

            inter_arrival = float(self.np_rng.exponential(scale=1.0 / effective_rate_per_min))
            yield self.env.timeout(inter_arrival)

            patient_counter += 1
            patient = Patient(
                patient_id=patient_counter,
                acuity=self._sample_acuity(),
                arrival_time=self.env.now,
            )
            self.patients.append(patient)
            self.env.process(self.patient_journey(patient))

    def telemetry_monitor(self, interval_minutes: float = 5.0):
        """Records periodic hospital state snapshots for time-series analytics & ML."""
        while True:
            snap = self.get_current_state()
            snap["hour"] = round(self.env.now / 60.0, 2)
            snap["total_arrivals_so_far"] = len(self.patients)
            self.snapshots.append(snap)
            yield self.env.timeout(interval_minutes)

    def run(self, duration_minutes: Optional[float] = None) -> pd.DataFrame:
        """Runs the simulation and returns time-series telemetry as a DataFrame."""
        sim_duration = (
            duration_minutes
            if duration_minutes is not None
            else self.config["simulation"]["default_duration_minutes"]
        )
        self.env.process(self.arrival_generator())
        self.env.process(self.telemetry_monitor(interval_minutes=5.0))
        self.env.run(until=sim_duration)
        return pd.DataFrame(self.snapshots)

    def get_summary_metrics(self) -> dict:
        """Computes high-level KPIs and resource utilization percentages."""
        sim_duration = max(1.0, self.env.now)
        completed = [p for p in self.patients if p.discharge_time is not None]
        waits_by_esi = {}
        for esi in range(1, 6):
            esi_patients = [p.er_wait_time for p in self.patients if p.acuity == esi and p.doctor_start is not None]
            waits_by_esi[esi] = round(float(np.mean(esi_patients)), 2) if esi_patients else 0.0

        utilization = {}
        for res_name, cap in self.res_counts.items():
            # Cap at 100% in case active patients are still inside at simulation end
            raw_util = (self._busy_time[res_name] / (cap * sim_duration)) * 100.0
            utilization[res_name] = round(min(100.0, raw_util), 1)

        return {
            "total_arrivals": len(self.patients),
            "completed_journeys": len(completed),
            "mean_er_wait_by_esi": waits_by_esi,
            "utilization_pct": utilization,
        }