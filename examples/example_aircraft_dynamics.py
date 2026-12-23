"""Demonstrate aircraft dynamics simulation."""

import numpy as np

from pyuavsim.aircraft import AircraftDynamics, AircraftState, load_airframe_parameters_from_yaml
from pyuavsim.cli import SimConsole
from pyuavsim.gui import AttitudePosition3DView

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(aerosonde_params)
state = AircraftState()

gui = AttitudePosition3DView()

cli = SimConsole()

t = 0.0
while True:
    t += dt
    fx = 100.0
    fy = 0.0
    fz = 0.0
    l = 0.0
    m = 1.0
    n = 0.0

    u = np.array([fx, fy, fz, l, m, n])
    x = uav.kinematics_dynamics(state.x, u, dt)
    state = AircraftState(x=x, x_dot=uav.state_derivatives(x, u), wind=state.wind)

    cli.print_aircraft_state(t, state, style="table")

    gui.update(state.x, pause=0.01)
