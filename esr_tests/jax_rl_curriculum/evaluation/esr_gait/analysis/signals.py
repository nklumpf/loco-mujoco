"""Central registry for signals used in gait/literature comparison."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SignalSpec:
    key: str
    column: str
    unit: str
    literature_key: Optional[str] = None
    mass_normalize: bool = False
    flip: bool = False


SIGNALS = [
    SignalSpec("ankle_angle", "ankle_left_angle_deg", "angle_deg", "ankle_angle", False, False),
    SignalSpec("ankle_moment", "ankle_left_moment", "moment_Nm_kg", "ankle_moment", True, True),
    SignalSpec("ankle_power", "ankle_left_power", "power_W_kg", "ankle_power", True, True),
    SignalSpec("knee_angle", "knee_left_angle_deg", "angle_deg", "knee_angle", False, True),
    SignalSpec("knee_moment", "knee_left_moment", "moment_Nm_kg", "knee_moment", True, False),
    SignalSpec("knee_power", "knee_left_power", "power_W_kg", "knee_power", True, False),
    SignalSpec("hip_angle", "hip_left_angle_deg", "angle_deg", "hip_angle", False, True),
    SignalSpec("hip_moment", "hip_left_moment", "moment_Nm_kg", "hip_moment", True, True),
    SignalSpec("hip_power", "hip_left_power", "power_W_kg", "hip_power", True, True),
]

BY_COLUMN = {s.column: s for s in SIGNALS}
