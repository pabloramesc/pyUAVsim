"""Represent fixed-wing actuator commands."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class ActuatorCommands:
    """Surface deflections in radians and normalized throttle."""

    values: np.ndarray

    def __init__(
        self,
        values: np.ndarray | None = None,
        *,
        aileron: float | None = None,
        elevator: float | None = None,
        rudder: float | None = None,
        throttle: float | None = None,
    ) -> None:
        channels = (aileron, elevator, rudder, throttle)
        if values is None:
            values = np.array([0.0 if value is None else value for value in channels])
        elif any(value is not None for value in channels):
            raise ValueError("Specify either values or named actuator channels.")
        if not isinstance(values, np.ndarray):
            raise ValueError("type must be a numpy array!")
        if values.shape != (4,):
            raise ValueError("shape must be (4,)")
        object.__setattr__(self, "values", np.copy(values))

    @property
    def aileron(self) -> float:
        return self.values[0]

    @property
    def elevator(self) -> float:
        return self.values[1]

    @property
    def rudder(self) -> float:
        return self.values[2]

    @property
    def throttle(self) -> float:
        return self.values[3]

    # Retain the former channel names for existing callers.
    delta_a = aileron
    delta_e = elevator
    delta_r = rudder
    delta_t = throttle

    def __str__(self) -> str:
        return (
            f"Actuator Commands:\n"
            f"- Aileron             : {np.degrees(self.aileron):.2f} deg\n"
            f"- Elevator            : {np.degrees(self.elevator):.2f} deg\n"
            f"- Rudder              : {np.degrees(self.rudder):.2f} deg\n"
            f"- Throttle            : {self.throttle * 100:.1f}% (0% to 100%)"
        )
