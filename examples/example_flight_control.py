"""Demonstrate aircraft flight control."""

import time

import numpy as np

from pyuavsim.aircraft import (
    AircraftDynamics,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand
from pyuavsim.cli import SimConsole
from pyuavsim.gui import AttitudePositionPanel

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(aerosonde_params, use_quat=True)
state, _ = uav.trim(25.0, np.deg2rad(10.0), 500, verbose=False)

state_trim, trim_control = uav.trim(Va=state.airspeed, verbose=False)
config = AutopilotConfig()
config.calculate_control_gains(
    aerosonde_params, state_trim, trim_control
)
ap = Autopilot(config)

cli = SimConsole()
gui = AttitudePositionPanel(use_blit=True, pos_3d=True)

t_sim = 0.0  # simulation time
k_sim = 0  # simulation steps
t0 = time.time()
while True:
    t_sim += dt
    k_sim += 1

    commands = FlightCommand(course=np.deg2rad(180.0), altitude=1e3, airspeed=state_trim.airspeed)
    control, status = ap.update(state, commands, dt)

    state = uav.update(state, control, dt)

    gui.add_data(state=state)

    if k_sim % 10 == 0:  # update interface each 10 steps
        t_real = time.time() - t0
        cli.clear()
        cli.print_time(t_sim, t_real, dt, k_sim)
        cli.print_aircraft_state(state)
        cli.print_control_deltas(control)
        cli.print_autopilot_status(status)
        gui.update(state=state, pause=0.01)
