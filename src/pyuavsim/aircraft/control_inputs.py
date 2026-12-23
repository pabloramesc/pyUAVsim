"""Represent aircraft control surface and throttle inputs."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class ControlInputs:
    values: np.ndarray

    def __init__(
        self, values: np.ndarray | None = None
    ) -> None:
        """Initialize de ControlDeltas class.

        Args:
            values: Initial control input array, defaults to zero.

        Notes:
            Deltas array (4 variables):
            - delta_a: aileron deflection angle (rads)
            - delta_e: elevator deflection angle (rads)
            - delta_r: rudder deflection angle (rads)
            - delta_t: throttle setting between 0.0 and 1.0 (adimensional)
        """
        if values is None:
            values = np.zeros(4)
        self._check_values(values)
        object.__setattr__(self, "values", np.copy(values))

    @property
    def delta_a(self) -> float:
        """Aileron deflection angle in rads."""
        return self.values[0]

    @property
    def delta_e(self) -> float:
        """Elevator deflection angle in rads."""
        return self.values[1]

    @property
    def delta_r(self) -> float:
        """Rudder deflection angle in rads."""
        return self.values[2]

    @property
    def delta_t(self) -> float:
        """Throttle setting between 0.0 and 1.0."""
        return self.values[3]

    def _check_values(self, values: np.ndarray) -> None:
        if not isinstance(values, np.ndarray):
            raise ValueError("type must be a numpy array!")
        if values.shape != (4,):
            raise ValueError("shape must be (4,)")

    def __str__(self) -> str:
        """Return a string representation of the control deltas.

        Returns:
            A string representation of the control deltas
        """
        return (
            f"Control Deltas:\n"
            f"- Aileron (delta_a)    : {np.degrees(self.delta_a):.2f} deg\n"
            f"- Elevator (delta_e)   : {np.degrees(self.delta_e):.2f} deg\n"
            f"- Rudder (delta_r)     : {np.degrees(self.delta_r):.2f} deg\n"
            f"- Throttle (delta_t)   : {self.delta_t * 100:.1f}% (0% to 100%)"
        )
