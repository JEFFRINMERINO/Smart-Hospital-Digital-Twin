from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Patient:
    """Represents an individual patient moving through the hospital digital twin."""
    patient_id: int
    acuity: int  # ESI 1 (Critical) to 5 (Non-urgent)
    arrival_time: float

    # Journey timestamps (in simulation minutes)
    triage_start: Optional[float] = None
    triage_end: Optional[float] = None
    er_bed_assigned: Optional[float] = None
    doctor_start: Optional[float] = None
    doctor_end: Optional[float] = None
    ct_start: Optional[float] = None
    ct_end: Optional[float] = None
    admission_time: Optional[float] = None
    discharge_time: Optional[float] = None

    # Clinical pathway flags
    needed_ct: bool = False
    disposition: str = "PENDING"  # DISCHARGED_ER, ADMITTED_ICU, ADMITTED_WARD
    events_log: List[dict] = field(default_factory=list)

    @property
    def er_wait_time(self) -> float:
        """Total minutes waited from arrival until seeing an ER doctor."""
        if self.doctor_start is None:
            return 0.0
        return max(0.0, self.doctor_start - self.arrival_time)

    @property
    def total_length_of_stay(self) -> float:
        """Total minutes spent inside the hospital."""
        if self.discharge_time is None:
            return 0.0
        return max(0.0, self.discharge_time - self.arrival_time)