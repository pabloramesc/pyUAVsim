"""Demonstrate the main simulation status panel."""

import time

import numpy as np
from matplotlib import pyplot as plt

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.cli import SimConsole
from pyuavsim.gui import MainStatusPanel

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(aerosonde_params)
state, control = uav.trim(25.0, np.deg2rad(10.0), 500.0)

cli = SimConsole()
gui = MainStatusPanel(use_blit=True)

sim_step = 0
t_sim = 0.0
t0 = time.time()
while True:
    sim_step += 1
    t_sim += dt
    
    state = uav.update(state, control, dt)

    gui.add_data(state, t_sim)

    if sim_step % 10 == 0:
        t_real = time.time() - t0
        cli.print_aircraft_state(t_sim, t_real, state)
        gui.update(state, pause=0.01)