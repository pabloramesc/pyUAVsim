"""Implement aircraft autopilot modes and feedback control."""

from dataclasses import dataclass

import numpy as np

from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.autopilot.autopilot_config import AutopilotConfig
from pyuavsim.autopilot.autopilot_status import AutopilotStatus
from pyuavsim.autopilot.flight_control import FlightControl
from pyuavsim.estimation.estimation_filter import EstimatedState


@dataclass
class FlightCommand:
    """Data structure for holding flight control commands.

    Attributes:
        roll: The target roll angle for the vehicle.
        pitch: The target pitch angle for the vehicle.
        course: The target course angle for the vehicle.
        altitude: The target altitude for the vehicle.
        airspeed: The target airspeed for the vehicle.
        actuators: Physical actuator commands for direct control.
    """

    roll: float | None = None
    pitch: float | None = None
    course: float | None = None
    altitude: float | None = None
    airspeed: float | None = None
    actuators: ActuatorCommands | None = None


AUTOPILOT_MODES = ["direct", "stabilized", "navigation"]


class Autopilot:
    """Select control loops and compute physical actuator commands."""

    def __init__(
        self,
        config: AutopilotConfig,
        *,
        mode: str = "navigation",
    ) -> None:
        self.config = config
        self.flight_control = FlightControl(config)
        self.mode: str | None = None
        self.set_mode(mode)

    def reset(self) -> None:
        """Reset the controller history."""
        self.flight_control.reset()

    def initialize(self, trim_state: AircraftState, trim_control: ActuatorCommands) -> None:
        """Initialize flight control using the aircraft's trim conditions."""
        self.flight_control.initialize(trim_state, trim_control)

    def set_mode(self, mode: str) -> None:
        """Select a control mode and clear controller history on a mode change."""
        if mode not in AUTOPILOT_MODES:
            raise ValueError(f"Unsupported autopilot mode: {mode}")
        if mode != self.mode:
            self.flight_control.reset()
            self.mode = mode

    def update(
        self,
        state: EstimatedState | AircraftState,
        commands: FlightCommand,
        dt: float,
    ) -> tuple[ActuatorCommands, AutopilotStatus]:
        """Compute actuator commands and a snapshot of the autopilot status."""
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")
        if not isinstance(commands, FlightCommand):
            raise ValueError("Autopilot requires FlightCommand.")

        match self.mode:
            case "direct":
                if not isinstance(commands.actuators, ActuatorCommands):
                    raise ValueError("Direct mode requires ActuatorCommands in FlightCommand.actuators.")
                targets = FlightCommand()
                control = self._limited_control(commands.actuators.values)

            case "stabilized":
                self._validate_references(commands, "roll", "pitch", "airspeed")
                targets = FlightCommand(
                    roll=commands.roll, pitch=commands.pitch, airspeed=commands.airspeed
                )
                control = self._stabilized_control(
                    state, targets.roll, targets.pitch, targets.airspeed, dt
                )

            case "navigation":
                self._validate_references(commands, "course", "altitude", "airspeed")
                targets = FlightCommand(
                    course=commands.course, altitude=commands.altitude, airspeed=commands.airspeed
                )
                targets.roll = self.flight_control.course_hold_with_roll(
                    targets.course, state.course_angle, dt
                )
                targets.pitch = self.flight_control.altitude_hold_with_pitch(
                    targets.altitude, state.altitude, dt
                )
                control = self._stabilized_control(
                    state, targets.roll, targets.pitch, targets.airspeed, dt
                )

            case _:
                raise ValueError(f"Unsupported autopilot mode: {self.mode}")

        targets.actuators = control

        status = AutopilotStatus.from_command(state, targets, mode=self.mode)

        return control, status

    def _validate_references(self, commands: FlightCommand, *fields: str) -> None:
        """Require complete finite references for the selected mode."""
        for field in fields:
            value = getattr(commands, field)
            if value is None or not np.isfinite(value):
                raise ValueError(f"{self.mode} mode requires a finite {field} reference.")

    def _stabilized_control(
        self,
        state: EstimatedState | AircraftState,
        roll: float,
        pitch: float,
        airspeed: float,
        dt: float,
    ) -> ActuatorCommands:
        delta_a = self.flight_control.roll_hold_with_aileron(roll, state.roll, state.p)
        delta_e = self.flight_control.pitch_hold_with_elevator(pitch, state.pitch, state.q)
        delta_r = self.flight_control.yaw_damper_with_rudder(state.r, dt)
        delta_r += self.flight_control.turn_coordination_with_rudder(
            state.yaw_rate, state.groundspeed, state.roll, dt
        )
        delta_t = self.flight_control.airspeed_hold_with_throttle(airspeed, state.airspeed, dt)
        return self._limited_control(np.array([delta_a, delta_e, delta_r, delta_t]))

    def _limited_control(self, control: np.ndarray) -> ActuatorCommands:
        """Apply configured limits to actuator commands."""
        lower = np.array([
            self.config.min_aileron, self.config.min_elevator,
            self.config.min_rudder, self.config.min_throttle,
        ])
        upper = np.array([
            self.config.max_aileron, self.config.max_elevator,
            self.config.max_rudder, self.config.max_throttle,
        ])
        return ActuatorCommands(np.clip(control, lower, upper))
