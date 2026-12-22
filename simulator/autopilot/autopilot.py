"""
Copyright (c) 2024 Pablo Ramirez Escudero

This software is released under the MIT License.
https://opensource.org/licenses/MIT
"""

import numpy as np

from simulator.aircraft.aircraft_state import AircraftState
from simulator.aircraft.control_deltas import ControlDeltas
from simulator.autopilot.autopilot_config import AutopilotConfig
from simulator.autopilot.autopilot_status import AutopilotStatus
from simulator.autopilot.flight_control import FlightCommand, FlightControl
from simulator.estimation.estimation_filter import EstimatedState

AUTOPILOT_MODES = ["manual", "fbw", "cruise", "auto"]


class Autopilot:
    """Compute aircraft control inputs from flight commands and state feedback."""

    def __init__(
        self, config: AutopilotConfig, initial_control: ControlDeltas | None = None
    ) -> None:
        self.config = config
        self.flight_control = FlightControl(config)
        self.mode: str | None = None
        self._initial_control = ControlDeltas(
            initial_control.delta if initial_control is not None else None,
            max_angle=np.deg2rad(45.0),
        )
        self.reset()

    def reset(self) -> None:
        """Reset the controller history and restore initial control inputs."""
        self.flight_control.reset()
        self.status = AutopilotStatus()
        self.control_deltas = ControlDeltas(
            self._initial_control.delta, self._initial_control.max_angle
        )
        self._hold_course = False
        self._hold_altitude = False

    def update(
        self,
        state: EstimatedState | AircraftState,
        commands: FlightCommand,
        dt: float,
    ) -> ControlDeltas:
        """Update flight control targets and compute the commanded control inputs.

        Direct roll and pitch commands take precedence over course and altitude.
        Omitted commands retain their previous targets and control modes.
        """
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")

        if self.status.pos_ned is None:
            self.status.target_airspeed = state.airspeed
        self.status.update_aircraft_state(state)
        self._update_targets(state, commands, dt)

        control = ControlDeltas(max_angle=self._initial_control.max_angle)
        control.delta_a = self.flight_control.roll_hold_with_aileron(
            self.status.target_roll, state.roll, state.p
        )
        control.delta_e = self.flight_control.pitch_hold_with_elevator(
            self.status.target_pitch, state.pitch, state.q
        )
        control.delta_r = self.flight_control.yaw_damper_with_rudder(state.r, dt)
        control.delta_r += self.flight_control.turn_coordination_with_rudder(
            state.yaw_rate, state.groundspeed, state.roll, dt
        )
        control.delta_t = self.flight_control.airspeed_hold_with_throttle(
            self.status.target_airspeed, state.airspeed, dt
        )
        self.control_deltas = control
        return control

    def _update_targets(
        self,
        state: EstimatedState | AircraftState,
        commands: FlightCommand,
        dt: float,
    ) -> None:
        if commands.roll is not None:
            self.status.target_roll = commands.roll
            self._hold_course = False
        elif commands.course is not None:
            self.status.target_course = commands.course
            self._hold_course = True

        if commands.pitch is not None:
            self.status.target_pitch = commands.pitch
            self._hold_altitude = False
        elif commands.altitude is not None:
            self.status.target_altitude = commands.altitude
            self._hold_altitude = True

        if commands.airspeed is not None:
            self.status.target_airspeed = commands.airspeed

        if self._hold_course:
            self.status.target_roll = self.flight_control.course_hold_with_roll(
                self.status.target_course, state.course_angle, dt
            )
        if self._hold_altitude:
            self.status.target_pitch = self.flight_control.altitude_hold_with_pitch(
                self.status.target_altitude, state.altitude, dt
            )

    def set_mode(self, mode: str) -> None:
        if mode in AUTOPILOT_MODES:
            self.mode = mode
        else:
            raise ValueError("invalid autopilot mode!")

    def run_manual_mode(self, joystick: ControlDeltas) -> ControlDeltas:
        return ControlDeltas(joystick.delta, 0.25 * np.pi)

    def run_fbw_mode(
        self, dt: float, state: AircraftState, joystick: ControlDeltas
    ) -> ControlDeltas:
        # TODO: Implement fly-by-wire control.
        raise NotImplementedError("Fly-by-wire mode is not implemented.")

    def run_cruise_mode(
        self, dt: float, state: AircraftState, joystick: ControlDeltas
    ) -> ControlDeltas:
        # TODO: Implement cruise control.
        raise NotImplementedError("Cruise mode is not implemented.")

    def run_auto_mode(self, dt: float, state: AircraftState) -> ControlDeltas:
        # TODO: Implement automatic mode dispatch.
        raise NotImplementedError("Automatic mode is not implemented.")
