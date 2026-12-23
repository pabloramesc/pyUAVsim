from pyuavsim.aircraft.actuator_commands import ActuatorCommands


class ActuatorSystem:
    """Ideal actuators that immediately apply the commanded controls."""

    def reset(self) -> None:
        """Reset actuator state."""

    def update(self, control: ActuatorCommands, dt: float) -> ActuatorCommands:
        """Return an independent copy of the commanded controls."""
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")
        return ActuatorCommands(control.values)
