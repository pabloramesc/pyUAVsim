"""
 Copyright (c) 2024 Pablo Ramirez Escudero
 
 This software is released under the MIT License.
 https://opensource.org/licenses/MIT
"""

import time

from simulator.aircraft import (
    AircraftDynamics,
    ControlDeltas,
    load_airframe_parameters_from_yaml,
)
from simulator.autopilot import Autopilot, AutopilotConfig
from simulator.autopilot.mission_control import MissionControl
from simulator.autopilot.waypoints import load_waypoints_from_txt
from simulator.cli.sim_console_old import SimConsoleOld as SimConsole
from simulator.gui import AttitudePositionPanel

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(dt, aerosonde_params, use_quat=True)
x_trim, delta_trim = uav.trim(Va=25.0)

config = AutopilotConfig()
trim_control = ControlDeltas(delta_trim)
config.calculate_control_gains(aerosonde_params, uav.state, trim_control)
autopilot = Autopilot(config, initial_control=trim_control)

waypoints_file = r"config/go_waypoint.wp"
waypoints_list = load_waypoints_from_txt(waypoints_file)
mission = MissionControl(config, waypoints_list, airspeed=25.0)

cli = SimConsole()
gui = AttitudePositionPanel(use_blit=False, pos_3d=True)

t_sim = 0.0  # simulation time
k_sim = 0  # simulation steps
t0 = time.time()
while True:
    t_sim += dt
    k_sim += 1

    uav.update(autopilot.control_deltas)  # update simulation states

    flight_cmd = mission.update(uav.state, dt)
    autopilot.update(uav.state, flight_cmd, dt)

    gui.add_data(state=uav.state)

    t_real = time.time() - t0
    if t_sim > t_real:
        cli.clear()
        cli.print_time(t_sim, t_real, dt, k_sim)
        cli.print_aircraft_state(uav.state)
        cli.print_control_deltas(uav.control_deltas)
        cli.print_autopilot_status(autopilot.status)
        cli.print_mission_status(mission)
        cli.print_waypoints_table(mission.route_manager)
        gui.update(state=uav.state, pause=0.01)
