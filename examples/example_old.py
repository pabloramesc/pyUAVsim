"""Legacy UAV mission simulation example."""

import time

from pyuavsim.aircraft import (
    AircraftDynamics,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.autopilot import Autopilot, AutopilotConfig
from pyuavsim.autopilot.mission_control import MissionControl
from pyuavsim.autopilot.waypoints import load_waypoints_from_txt
from pyuavsim.cli.sim_console_old import SimConsoleOld as SimConsole
from pyuavsim.gui import AttitudePositionPanel

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(aerosonde_params, use_quat=True)
state, trim_control = uav.trim(Va=25.0)

config = AutopilotConfig()
config.calculate_control_gains(aerosonde_params, state, trim_control)
autopilot = Autopilot(config)
control = trim_control

waypoints_file = r"config/go_waypoint.wp"
waypoints_list = load_waypoints_from_txt(waypoints_file)
mission = MissionControl(config)
mission.initialize(waypoints_list, airspeed=25.0)

cli = SimConsole()
gui = AttitudePositionPanel(use_blit=False, pos_3d=True)

t_sim = 0.0  # simulation time
k_sim = 0  # simulation steps
t0 = time.time()
while True:
    t_sim += dt
    k_sim += 1

    applied_control = control
    state = uav.update(state, applied_control, dt)

    flight_cmd = mission.update(state, dt)
    control, status = autopilot.update(state, flight_cmd, dt)

    gui.add_data(state=state)

    t_real = time.time() - t0
    if t_sim > t_real:
        cli.clear()
        cli.print_time(t_sim, t_real, dt, k_sim)
        cli.print_aircraft_state(state)
        cli.print_control_deltas(applied_control)
        cli.print_autopilot_status(status)
        cli.print_mission_status(mission)
        cli.print_waypoints_table(mission.route_manager)
        gui.update(state=state, pause=0.01)
