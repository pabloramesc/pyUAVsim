"""Simulate the aircraft phugoid oscillation."""

import time

import numpy as np

from pyuavsim.aircraft import AircraftDynamics, AircraftState, ActuatorCommands, load_airframe_parameters_from_yaml
from pyuavsim.cli import SimConsole
from pyuavsim.gui import AttitudePositionPanel
from pyuavsim.utils import wait_animation

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
x0 = np.array(
    [
        0.0,  # pd
        0.0,  # pe
        0.0,  # pn
        5.0,  # u
        0.0,  # v
        0.0,  # w
        1.0,  # q0
        0.0,  # q1
        0.0,  # q2
        0.0,  # q3
        0.0,  # p
        0.0,  # q
        0.0,  # r
    ]
)
uav = AircraftDynamics(aerosonde_params, use_quat=True)
state = AircraftState(x0, use_quat=True)
control = ActuatorCommands()

cli = SimConsole()
gui = AttitudePositionPanel(use_blit=True)

sim_time = 0.0  # simulation time
sim_iter = 0  # simulation steps
real_t0 = time.time()
while True:
    sim_time += dt
    sim_iter += 1

    state = uav.update(state, control, dt)  # update simulation states
    
    gui.add_data(state, sim_time)

    if sim_iter % 10 == 0:  # update interface each 10 steps
        real_time = time.time() - real_t0
        cli.print_aircraft_state(sim_time, real_time, state)
        gui.update(state, pause=0.01)
