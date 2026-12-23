"""Waypoint mission definition."""

from pathlib import Path

from pyuavsim.autopilot.waypoints import WaypointsList, load_waypoints_from_txt


class WaypointMission:
    """A route that can be used by a vehicle's mission guidance."""

    def __init__(self, waypoints: WaypointsList) -> None:
        self.waypoints = waypoints

    @classmethod
    def from_file(cls, filename: str | Path) -> "WaypointMission":
        return cls(load_waypoints_from_txt(filename))
