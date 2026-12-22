"""
 Copyright (c) 2024 Pablo Ramirez Escudero
 
 This software is released under the MIT License.
 https://opensource.org/licenses/MIT
"""

import time

import numpy as np

from simulator.aircraft import (
    AircraftDynamics,
    AircraftState,
    ControlDeltas,
    load_airframe_parameters_from_yaml,
)
from simulator.autopilot import Autopilot, AutopilotConfig, FlightCommand
from simulator.cli import SimConsole
from simulator.gui import AttitudePositionPanel

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(dt, aerosonde_params, use_quat=True)
uav.trim(25.0, np.deg2rad(10.0), 500, update=True, verbose=False)

x_trim, delta_trim = uav.trim(Va=uav.state.airspeed, update=False, verbose=False)
config = AutopilotConfig()
trim_control = ControlDeltas(delta_trim)
config.calculate_control_gains(
    aerosonde_params, AircraftState(x_trim, use_quat=True), trim_control
)
ap = Autopilot(config, initial_control=trim_control)

cli = SimConsole()
gui = AttitudePositionPanel(use_blit=True, pos_3d=True)

t_sim = 0.0  # simulation time
k_sim = 0  # simulation steps
t0 = time.time()
while True:
    t_sim += dt
    k_sim += 1

    commands = FlightCommand(course=np.deg2rad(180.0), altitude=1e3)
    control = ap.update(uav.state, commands, dt)

    uav.update(control)

    gui.add_data(state=uav.state)

    if k_sim % 10 == 0:  # update interface each 10 steps
        t_real = time.time() - t0
        cli.clear()
        cli.print_time(t_sim, t_real, dt, k_sim)
        cli.print_aircraft_state(uav.state)
        cli.print_control_deltas(uav.control_deltas)
        cli.print_autopilot_status(ap.status)
        gui.update(state=uav.state, pause=0.01)
