"""Actual positions and propeller speed supplied to the aircraft models."""

from dataclasses import dataclass

from pyuavsim.aircraft.actuator_commands import ActuatorCommands


@dataclass(frozen=True, eq=False)
class ActuatorState:
    """Realized surface deflections, applied throttle and optional shaft speed (rad/s)."""

    aileron: float
    elevator: float
    rudder: float
    throttle: float
    propeller_speed: float | None = None

    @property
    def controls(self) -> ActuatorCommands:
        """Represent the applied control channels using the existing command type."""
        return ActuatorCommands(
            aileron=self.aileron,
            elevator=self.elevator,
            rudder=self.rudder,
            throttle=self.throttle,
        )
