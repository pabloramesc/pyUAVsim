import numpy as np
import pytest

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.autopilot.autopilot_config import AutopilotConfig
from pyuavsim.autopilot.mission_control import MissionControl
from pyuavsim.autopilot.waypoints import Waypoint, WaypointsList
from pyuavsim.estimation.estimation_filter import EstimatedState


def estimated_state(pn=0.0, pe=0.0, pd=-50.0):
    return EstimatedState(
        roll=0.0, pitch=0.0, yaw=0.0, p=0.0, q=0.0, r=0.0,
        airspeed=25.0, altitude=-pd, pn=pn, pe=pe, pd=pd,
        groundspeed=25.0, course_angle=0.0,
    )


def waypoints(action=None, *params):
    route = WaypointsList()
    route.add_waypoint(Waypoint(1, 0.0, 0.0, 50.0))
    route.add_waypoint(Waypoint(2, 400.0, 0.0, 50.0, action, *params))
    route.add_waypoint(Waypoint(3, 800.0, 0.0, 50.0))
    return route


def test_initialize_replaces_route_and_reset_replays_it():
    mission = MissionControl(AutopilotConfig())
    assert mission.status == "wait"
    with pytest.raises(ValueError, match="waiting"):
        mission.update(estimated_state(), dt=0.1)

    first_route = waypoints()
    mission.initialize(first_route, airspeed=25.0)
    mission.update(estimated_state(), dt=0.1)
    new_route = waypoints("SET_AIRSPEED", 35.0)
    mission.initialize(new_route, airspeed=30.0)
    assert mission.status == "init"
    assert mission.t == 0.0
    assert mission.flight_cmd.airspeed == 30.0

    with pytest.raises(ValueError, match="waypoints"):
        mission.initialize(WaypointsList(), airspeed=20.0)
    with pytest.raises(ValueError, match="airspeed"):
        mission.initialize(first_route, airspeed=0.0)
    mission.reset()
    assert mission.flight_cmd.airspeed == 30.0
    assert mission.route_manager.get_waypoint(1).action is not None


def test_mission_uses_estimated_state_and_runtime_timestep():
    mission = MissionControl(AutopilotConfig())
    mission.initialize(waypoints(), airspeed=25.0)
    command = mission.update(estimated_state(), dt=0.1)
    assert mission.status == "nav"
    assert mission.target_waypoint.id == 2
    assert command.course == pytest.approx(0.0)
    assert command.altitude == pytest.approx(50.0)
    assert command.airspeed == pytest.approx(25.0)

    mission.update(estimated_state(pn=410.0), dt=0.2)
    assert mission.route_manager.target_index == 2
    assert mission.t == pytest.approx(0.3)

    x = np.zeros(12)
    x[:3] = [450.0, 0.0, -50.0]
    x[3] = 25.0
    command = mission.update(AircraftState(x), dt=0.1)
    assert command.altitude == pytest.approx(50.0)


def test_reset_restores_route_and_initial_targets():
    route = waypoints("SET_AIRSPEED", 30.0)
    mission = MissionControl(AutopilotConfig())
    mission.initialize(route, airspeed=25.0)
    mission.update(estimated_state(), dt=0.1)
    command = mission.update(estimated_state(pn=400.0), dt=0.1)
    assert command.airspeed == pytest.approx(30.0)
    assert mission.route_manager.get_waypoint(1).action.is_done()
    assert not route.get_waypoint(2).action.is_done()

    mission.reset()
    assert mission.t == 0.0
    assert mission.status == "init"
    assert mission.flight_cmd.airspeed == pytest.approx(25.0)
    assert mission.flight_cmd.altitude is None
    assert mission.flight_cmd.course is None
    assert not mission.route_manager.get_waypoint(1).action.is_done()

    mission.update(estimated_state(), dt=0.1)
    assert mission.path_follower.active_follower_type == "line"
    command = mission.update(estimated_state(pn=400.0), dt=0.1)
    assert command.airspeed == pytest.approx(30.0)


def test_timed_orbit_uses_update_timestep():
    mission = MissionControl(AutopilotConfig())
    mission.initialize(waypoints("ORBIT_TIME", 0.5), airspeed=25.0)
    mission.update(estimated_state(), dt=0.1)
    orbit = estimated_state(pn=400.0)
    mission.update(orbit, dt=0.2)
    assert mission.status == "exe"
    assert mission.path_follower.active_follower_type == "orbit"
    assert mission.route_manager.get_waypoint(1).action.elapsed_time == pytest.approx(0.2)

    mission.update(orbit, dt=0.4)
    assert mission.status == "nav"
    assert mission.route_manager.target_index == 2
    assert mission.t == pytest.approx(0.7)


def test_reset_removes_generated_start_waypoint():
    route = waypoints()
    mission = MissionControl(AutopilotConfig())
    mission.initialize(route, airspeed=25.0)
    start = estimated_state(pn=-200.0, pd=-80.0)
    mission.update(start, dt=0.1)
    np.testing.assert_allclose(
        mission.route_manager.get_waypoint_coords(0), start.ned_position
    )
    assert len(mission.route_manager.waypoints) == 4
    assert len(route) == 3

    mission.reset()
    assert len(mission.route_manager.waypoints) == 3
    mission.update(estimated_state(), dt=0.1)
    assert mission.target_waypoint.id == 2
