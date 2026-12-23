"""Represent autopilot status and control targets."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.estimation.estimation_filter import EstimatedState
from pyuavsim.math.angles import diff_angle_pi

if TYPE_CHECKING:
    from pyuavsim.autopilot.autopilot import FlightCommand


@dataclass
class AutopilotStatus:
    """Class to represent and manage the status of the autopilot system.

    Attributes:
        roll: Current roll angle of the aircraft.
        target_roll: Desired roll angle for the aircraft.
        course: Current course angle of the aircraft.
        target_course: Desired course angle for the aircraft.
        beta: Current sideslip angle of the aircraft.
        target_beta: Desired sideslip angle for the aircraft.
        pitch: Current pitch angle of the aircraft.
        target_pitch: Desired pitch angle for the aircraft.
        altitude: Current altitude of the aircraft.
        target_altitude: Desired altitude for the aircraft.
        airspeed: Current airspeed of the aircraft.
        target_airspeed: Desired airspeed for the aircraft.
    """

    # aircraft's NED position
    pos_ned: np.ndarray | None = None

    ##### FLIGHT CONTROL #####
    roll: float = 0.0
    target_roll: float = 0.0
    course: float = 0.0
    target_course: float = 0.0
    beta: float = float("nan")
    target_beta: float = 0.0
    pitch: float = 0.0
    target_pitch: float = 0.0
    altitude: float = 0.0
    target_altitude: float = 0.0
    airspeed: float = 0.0
    target_airspeed: float = 0.0
    mode: str | None = None

    # ##### PATH FOLLOWER #####
    # active_follower: str = "none"
    # follower_info: str = "none"
    # follower_status: str = "none"
    # lateral_distance: float = None
    # angular_position: float = None

    # ##### ROUTE MANAGER #####
    # route_status: str = "wait"
    # target_wp: int = None
    # dist_to_wp: float = None

    # ##### MISSION CONTROL #####
    # mission_status: str = "wait"
    # is_on_wait_orbit: bool = False
    # is_action_running: bool = False

    # ##### ACTION MANAGER #####
    # action_code: str = "--"

    @classmethod
    def from_command(
        cls,
        state: EstimatedState | AircraftState,
        command: "FlightCommand",
        *,
        mode: str | None = None,
    ) -> "AutopilotStatus":
        """Create a status snapshot from feedback and resolved flight targets."""
        status = cls(
            mode=mode,
            target_roll=command.roll if command.roll is not None else np.nan,
            target_pitch=command.pitch if command.pitch is not None else np.nan,
            target_course=command.course if command.course is not None else np.nan,
            target_altitude=command.altitude if command.altitude is not None else np.nan,
            target_airspeed=command.airspeed if command.airspeed is not None else np.nan,
        )
        status.update_aircraft_state(state)
        return status

    def update_aircraft_state(self, state: EstimatedState | AircraftState) -> None:
        """Update the autopilot status based on the current aircraft state.

        Args:
            state: The current state of the aircraft.
        """
        self.pos_ned = state.ned_position.copy()
        self.roll = state.roll
        self.course = state.course_angle
        self.beta = getattr(state, "beta", float("nan"))
        self.pitch = state.pitch
        self.altitude = state.altitude
        self.airspeed = state.airspeed

    def update_control_targets(self, **kwargs) -> None:
        """Update the target values for the flight control system.

        Args:
            kwargs: Key-value pairs where keys are target names and values are the new
                targets. Possible keys include `target_roll`, `target_course`,
                `target_beta`, `target_pitch`, `target_altitude`, and `target_airspeed`.
        """
        valid_keys = {
            "target_roll",
            "target_course",
            "target_beta",
            "target_pitch",
            "target_altitude",
            "target_airspeed",
        }
        for key, value in kwargs.items():
            if key in valid_keys and value is not None:
                setattr(self, key, value)
            elif key not in valid_keys:
                raise ValueError(f"Invalid target: {key}")
            
    # def update_path_follower(self, path_follower: PathFollower) -> None:
    #     self.active_follower = path_follower.active_follower_type
    #     self.follower_info = path_follower.active_follower_info
    #     self.follower_status = path_follower.active_follower_status
    #     self.lateral_distance: float = None
    #     self.angular_position: float = None

    @property
    def roll_error(self) -> float:
        """The roll angle error in radians."""
        return diff_angle_pi(self.target_roll, self.roll)

    @property
    def course_error(self) -> float:
        """The course angle error in radians."""
        return diff_angle_pi(self.target_course, self.course)

    @property
    def beta_error(self) -> float:
        """The sideslip angle error in radians."""
        return diff_angle_pi(self.target_beta, self.beta)

    @property
    def pitch_error(self) -> float:
        """The pitch angle error in radians."""
        return diff_angle_pi(self.target_pitch, self.pitch)

    @property
    def altitude_error(self) -> float:
        """The altitude error in meters."""
        return self.target_altitude - self.altitude

    @property
    def airspeed_error(self) -> float:
        """The airspeed error in m/s."""
        return self.target_airspeed - self.airspeed

    def __str__(self) -> str:
        """Returns a string representation of the autopilot status.

        Returns:
            A formatted string displaying the current and target values for each
            autopilot parameter.
        """
        return (
            f"Autopilot Status:\n"
            f"- Roll: {self.roll:.2f} rad, Target Roll: {self.target_roll:.2f} rad, Error: {self.roll_error:.2f} rad\n"
            f"- Course: {self.course:.2f} rad, Target Course: {self.target_course:.2f} rad, Error: {self.course_error:.2f} rad\n"
            f"- Sideslip Angle: {self.beta:.2f} rad, Target Sideslip Angle: {self.target_beta:.2f} rad, Error: {self.beta_error:.2f} rad\n"
            f"- Pitch: {self.pitch:.2f} rad, Target Pitch: {self.target_pitch:.2f} rad, Error: {self.pitch_error:.2f} rad\n"
            f"- Altitude: {self.altitude:.2f} m, Target Altitude: {self.target_altitude:.2f} m, Error: {self.altitude_error:.2f} m\n"
            f"- Airspeed: {self.airspeed:.2f} m/s, Target Airspeed: {self.target_airspeed:.2f} m/s, Error: {self.airspeed_error:.2f} m/s"
        )
