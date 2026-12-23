from pyuavsim.aircraft.control_inputs import ControlInputs


class ActuatorSystem:
    """Ideal actuators that immediately apply the commanded controls."""

    def reset(self) -> None:
        """Reset actuator state."""

    def update(self, control: ControlInputs, dt: float) -> ControlInputs:
        """Return an independent copy of the commanded controls."""
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")
        return ControlInputs(control.delta, max_angle=control.max_angle)
