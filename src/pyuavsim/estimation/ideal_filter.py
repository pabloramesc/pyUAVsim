"""Map true aircraft state directly to an ideal state estimate."""

import numpy as np

from pyuavsim.aircraft.aircraft_state import AircraftState
from .estimation_filter import EstimatedState


class IdealFilter:
    """Produce exact state estimates without sensor noise or delay."""

    def update(self, state: AircraftState) -> EstimatedState:
        """Return the estimated flight variables directly from the true state."""
        vn, ve, _ = state.ned_velocity
        return EstimatedState(
            roll=state.roll,
            pitch=state.pitch,
            yaw=state.yaw,
            p=state.p,
            q=state.q,
            r=state.r,
            airspeed=state.airspeed,
            altitude=state.altitude,
            pn=state.pn,
            pe=state.pe,
            pd=state.pd,
            groundspeed=np.hypot(vn, ve).item(),
            course_angle=state.course_angle,
        )
