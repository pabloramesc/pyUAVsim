"""Implement aircraft autopilot modes and feedback control."""

import numpy as np

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.autopilot.autopilot_config import AutopilotConfig
from pyuavsim.autopilot.autopilot_status import AutopilotStatus
from pyuavsim.autopilot.flight_control import FlightCommand, FlightControl
from pyuavsim.autopilot.mixer import FixedWingMixer
from pyuavsim.estimation.estimation_filter import EstimatedState

AUTOPILOT_MODES = ["manual", "fbw", "cruise", "auto"]


class Autopilot:
    """Compute aircraft control inputs from flight commands and state feedback."""

    def __init__(
        self,
        config: AutopilotConfig,
        initial_control: ActuatorCommands | None = None,
        *,
        mixer: FixedWingMixer | None = None,
    ) -> None:
        self.config = config
        self.flight_control = FlightControl(config)
        self.mixer = mixer if mixer is not None else FixedWingMixer()
        self.mode: str | None = None
        self._initial_control = (
            np.copy(initial_control.values) if initial_control is not None else np.zeros(4)
        )
        self.reset()

    def reset(self) -> None:
        """Reset the controller history and restore initial control inputs."""
        self.flight_control.reset()
        self.status = AutopilotStatus()
        self.control_deltas = self._limited_control(self._initial_control)
        self._hold_course = False
        self._hold_altitude = False

    def update(
        self,
        state: EstimatedState | AircraftState,
        commands: FlightCommand,
        dt: float,
    ) -> ActuatorCommands:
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

        delta_a = self.flight_control.roll_hold_with_aileron(
            self.status.target_roll, state.roll, state.p
        )
        delta_e = self.flight_control.pitch_hold_with_elevator(
            self.status.target_pitch, state.pitch, state.q
        )
        delta_r = self.flight_control.yaw_damper_with_rudder(state.r, dt)
        delta_r += self.flight_control.turn_coordination_with_rudder(
            state.yaw_rate, state.groundspeed, state.roll, dt
        )
        delta_t = self.flight_control.airspeed_hold_with_throttle(
            self.status.target_airspeed, state.airspeed, dt
        )
        commands = self.mixer.mix(delta_a, delta_e, delta_r, delta_t)
        control = self._limited_control(commands.values)
        self.control_deltas = control
        return control

    def _limited_control(self, delta: np.ndarray) -> ActuatorCommands:
        """Apply configured limits to control outputs."""
        lower = np.array([
            self.config.min_aileron, self.config.min_elevator,
            self.config.min_rudder, self.config.min_throttle,
        ])
        upper = np.array([
            self.config.max_aileron, self.config.max_elevator,
            self.config.max_rudder, self.config.max_throttle,
        ])
        return ActuatorCommands(np.clip(delta, lower, upper))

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

    def run_manual_mode(self, joystick: ActuatorCommands) -> ActuatorCommands:
        values = np.copy(joystick.values)
        values[:3] = np.clip(values[:3], -0.25 * np.pi, 0.25 * np.pi)
        values[3] = np.clip(values[3], 0.0, 1.0)
        return ActuatorCommands(values)

    def run_fbw_mode(
        self, dt: float, state: AircraftState, joystick: ActuatorCommands
    ) -> ActuatorCommands:
        # TODO: Implement fly-by-wire control.
        raise NotImplementedError("Fly-by-wire mode is not implemented.")

    def run_cruise_mode(
        self, dt: float, state: AircraftState, joystick: ActuatorCommands
    ) -> ActuatorCommands:
        # TODO: Implement cruise control.
        raise NotImplementedError("Cruise mode is not implemented.")

    def run_auto_mode(self, dt: float, state: AircraftState) -> ActuatorCommands:
        # TODO: Implement automatic mode dispatch.
        raise NotImplementedError("Automatic mode is not implemented.")
