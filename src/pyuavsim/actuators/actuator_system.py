"""Coordinate ideal and dynamic fixed-wing actuator channels."""

import math

import numpy as np

from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.aircraft.actuator_state import ActuatorState
from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.environment import EnvironmentConditions

from .brushless import BrushlessMotor
from .servo import Servo


class ActuatorSystem:
    """Apply commands using optional servo and motor models.

    A channel with no model applies its command immediately.
    """

    def __init__(
        self,
        *,
        aileron: Servo | None = None,
        elevator: Servo | None = None,
        rudder: Servo | None = None,
        motor: BrushlessMotor | None = None,
    ) -> None:
        self.aileron = aileron
        self.elevator = elevator
        self.rudder = rudder
        self.motor = motor

    def reset(self) -> None:
        """Reset the individual actuator states."""
        for actuator in (self.aileron, self.elevator, self.rudder, self.motor):
            if actuator is not None:
                actuator.reset()

    def initialize(
        self, state: AircraftState, control: ActuatorCommands
    ) -> ActuatorCommands | ActuatorState:
        """Set the initial actuator states at the aircraft trim condition."""
        if not np.isfinite(control.values).all():
            raise ValueError("Actuator commands must be finite.")
        if self.motor is not None:
            self.motor.initialize(control.throttle, state.airspeed, state.rho)
        for servo, position in zip(
            (self.aileron, self.elevator, self.rudder), control.values[:3]
        ):
            if servo is not None:
                servo.reset(position)
        return self._snapshot(control)

    def update(
        self,
        control: ActuatorCommands,
        dt: float,
        *,
        state: AircraftState | None = None,
        env: EnvironmentConditions | None = None,
    ) -> ActuatorCommands | ActuatorState:
        """Advance actuator states using the current aircraft and environment."""
        if not 0.0 < dt < math.inf:
            raise ValueError("dt must be finite and positive.")
        if not np.isfinite(control.values).all():
            raise ValueError("Actuator commands must be finite.")
        if self.motor is not None:
            if state is None:
                raise ValueError("Motor dynamics require the aircraft state.")
            if env is not None:
                state = AircraftState(
                    x=state.x, x_dot=state.x_dot, use_quat=state.use_quat, env=env
                )
            self.motor.update(control.throttle, dt, airspeed=state.airspeed, rho=state.rho)

        for servo, command in zip(
            (self.aileron, self.elevator, self.rudder), control.values[:3]
        ):
            if servo is not None:
                servo.update(command, dt)
        return self._snapshot(control)

    def _snapshot(self, control: ActuatorCommands) -> ActuatorCommands | ActuatorState:
        """Return the realized channels or an independent ideal command."""
        if all(
            actuator is None
            for actuator in (self.aileron, self.elevator, self.rudder, self.motor)
        ):
            return ActuatorCommands(control.values)
        positions = [
            servo.position if servo is not None else command
            for servo, command in zip(
                (self.aileron, self.elevator, self.rudder), control.values[:3]
            )
        ]
        throttle = control.throttle
        if self.motor is not None:
            throttle = min(max(throttle, 0.0), 1.0)
        return ActuatorState(
            *positions,
            throttle=throttle,
            propeller_speed=self.motor.speed if self.motor is not None else None,
        )
