"""Coordinate mission execution and flight commands."""

from copy import deepcopy

import numpy as np

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.autopilot.autopilot_config import AutopilotConfig
from pyuavsim.autopilot.autopilot import FlightCommand
from pyuavsim.autopilot.path_follower import (
    LinePathParams,
    OrbitPathParams,
    PathFollower,
)
from pyuavsim.autopilot.path_navigator import (
    DubinPathNavigator,
    FilletPathNavigator,
    LinePathNavigator,
    PathNavCommand,
    PathNavigator,
)
from pyuavsim.autopilot.route_manager import RouteManager
from pyuavsim.autopilot.waypoint_actions_manager import WaypointActionsManager
from pyuavsim.autopilot.waypoints import Waypoint, WaypointsList
from pyuavsim.estimation.estimation_filter import EstimatedState

NAV_PATH_TYPES = ["lines", "fillets", "dubins"]
MISSION_CONTROL_STATUS = ["wait", "init", "nav", "exe", "end", "fail"]


class MissionControl:
    """Manage waypoints and path following for the selected path type.

    Attributes:
        config: Configuration parameters for the autopilot.
        nav_type: The type of path navigation strategy ('lines', 'fillets', or
            'dubins').
    """

    def __init__(
        self,
        config: AutopilotConfig,
        nav_type: str = "lines",
    ) -> None:
        """Configure mission guidance and navigation."""
        self.config = config
        self.nav_type = nav_type
        self._waypoints: WaypointsList | None = None
        self._initial_airspeed: float | None = None

        self.flight_cmd = FlightCommand()
        self.path_cmd = PathNavCommand()
        self.path_follower = PathFollower(config)
        self.route_manager = RouteManager(config)
        self.actions_manager = WaypointActionsManager(
            self.route_manager, self.flight_cmd
        )
        self.path_navigator = self._create_path_navigator(self.nav_type)
        self.reset()

    def initialize(self, waypoints: WaypointsList, airspeed: float) -> None:
        """Load a route and set the initial airspeed target."""
        if len(waypoints) < 3:
            raise ValueError("'waypoints' must contain at least 3 waypoints!")
        if not 0.0 < airspeed < float("inf"):
            raise ValueError("airspeed must be finite and positive.")
        self._waypoints = deepcopy(waypoints)
        self._initial_airspeed = airspeed
        self.reset()

    def reset(self) -> None:
        """Restore the configured route, targets and mission progress."""
        if self._waypoints is None:
            self.route_manager.reset()
        else:
            self.route_manager.set_waypoints(deepcopy(self._waypoints))
        self.path_navigator = self._create_path_navigator(self.nav_type)
        self.path_follower.reset()
        self.actions_manager.reset()
        self.path_cmd.reset()
        self.flight_cmd = FlightCommand(airspeed=self._initial_airspeed)
        self.actions_manager.flight_cmd = self.flight_cmd

        self.status = "wait" if self._waypoints is None else "init"
        self.is_on_wait_orbit = False
        self.is_action_running = False
        self.target_waypoint: Waypoint | None = None
        self.t = 0.0
        self.pos_ned: np.ndarray | None = None
        self.course: float | None = None

    def update(
        self, state: EstimatedState | AircraftState, dt: float
    ) -> FlightCommand:
        """Update guidance from the current aircraft state and elapsed time."""
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")

        self._validate_status()
        pos_ned = state.ned_position
        course = state.course_angle
        self.t += dt
        self.pos_ned, self.course = pos_ned, course

        if self.status == "init":
            self.route_manager.restart(pos_ned)
        self.target_waypoint = self.route_manager.get_waypoint()
        self._update_actions_manager(pos_ned, dt)
        if not self.is_action_running:
            self._update_navigation(pos_ned, course)

        course_ref, altitude_ref = self.path_follower.update(pos_ned, course)
        self.flight_cmd.course = course_ref
        self.flight_cmd.altitude = altitude_ref
        return self.flight_cmd

    def enter_wait_orbit(self, pos_ned: np.ndarray) -> None:
        """Set the vehicle in a holding pattern at the desired position.

        Args:
            pos_ned: The orbit center position in North-East-Down (NED) coordinates.
        """
        if self.is_on_wait_orbit:
            return
        self._enter_orbit_path(pos_ned)
        self.is_on_wait_orbit = True

    def _validate_status(self) -> None:
        """Ensure mission status is valid."""
        if self.status not in MISSION_CONTROL_STATUS:
            raise ValueError(f"Invalid mission control status: {self.status}!")
        elif self.status == "wait":
            raise ValueError("Mission control is waiting for a route.")

    def _enter_orbit_path(self, orbit_center: np.ndarray) -> None:
        """Configure the path follower to enter an orbit mode."""
        orbit_radius = self.config.wait_orbit_radius
        params = OrbitPathParams(orbit_center, orbit_radius)
        self.path_follower.follow_orbit(params)
        self._update_path_cmd("orbit", params)

    def _create_path_navigator(self, nav_type: str) -> PathNavigator:
        """Create a line, fillet or dubin path navigator according to the type string provided."""
        if nav_type == "lines":
            return LinePathNavigator(self.config, self.route_manager)
        elif nav_type == "fillets":
            return FilletPathNavigator(self.config, self.route_manager)
        elif nav_type == "dubins":
            return DubinPathNavigator(self.config, self.route_manager)
        else:
            raise ValueError(f"Not valid path navigator type: {nav_type}!")

    def _update_navigation(self, pos_ned: np.ndarray, course: float) -> None:
        """Update navigation command based on the current route manager status."""

        if self.route_manager.status in ["init", "run"]:
            path_cmd = self.path_navigator.navigate_path(pos_ned, course)
            self._set_path_if_needed(path_cmd)
            self.status = "nav"

        elif self.route_manager.status in ["end", "fail"]:
            self.enter_wait_orbit(pos_ned)
            self.status = self.route_manager.status

        else:
            raise ValueError(
                f"Not valid route manager status: {self.route_manager.status}!"
            )

    def _update_actions_manager(self, pos_ned: np.ndarray, dt: float) -> None:
        """Update actions manager and set action running flag according to action status."""

        path_cmd = self.actions_manager.update(pos_ned, dt)

        if self.actions_manager.status == "wait":
            self.is_action_running = False

        elif self.actions_manager.status == "done":
            self.is_action_running = False
            # force set path for navigation
            path_cmd = self.path_navigator.navigate_path(pos_ned, 0.0)
            self._set_path_follower(path_cmd)

        elif self.actions_manager.status == "run":
            self.is_action_running = True
            self.status = "exe"
            self._set_path_if_needed(path_cmd)

        elif self.actions_manager.status == "fail":
            self.enter_wait_orbit(pos_ned)
            self.is_action_running = False
            self.status = "fail"

        else:
            raise ValueError(
                f"Not valid actions manager status: {self.actions_manager.status}!"
            )

    def _set_path_if_needed(self, path_cmd: PathNavCommand) -> None:
        """Set a new path for the path follower if necessary."""
        if path_cmd.is_new_path:
            self._set_path_follower(path_cmd)

    def _set_path_follower(self, path_cmd: PathNavCommand) -> None:
        """Configure the path follower based on the path type."""

        if path_cmd.path_type is None:
            self.route_manager.force_fail_mode()

        elif path_cmd.path_type == "line":
            params: LinePathParams = path_cmd.path_params
            self.path_follower.follow_line(params)
            self._update_path_cmd("line", params)

        elif path_cmd.path_type == "orbit":
            params: OrbitPathParams = path_cmd.path_params
            self.path_follower.follow_orbit(params)
            self._update_path_cmd("orbit", params)

        else:
            raise ValueError(f"Not valid path type: {path_cmd.path_type}!")

        path_cmd.is_new_path = False

    def _update_path_cmd(self, path_type: str, params) -> None:
        """Helper method to update the path command."""
        self.path_cmd.path_type = path_type
        self.path_cmd.path_params = params
        self.path_cmd.is_new_path = False
