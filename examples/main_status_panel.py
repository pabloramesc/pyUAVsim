"""Display aircraft state and trim controls during an open-loop climbing turn."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.gui.main_status_panel import MainStatusPanel

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
aircraft = AircraftDynamics(params, use_quat=True)
state, control = aircraft.trim(Va=25.0, gamma=np.deg2rad(10.0), R_orb=500.0)
panel = MainStatusPanel(use_blit=True)
panel.fig.suptitle("Open-loop climbing turn")
print("Close the plot to stop the simulation.")

step = 0
while plt.fignum_exists(panel.fig.number):
    step += 1
    state = aircraft.update(state, control, dt)
    panel.add_data(step * dt, state)
    if step % 10 == 0:
        panel.update(state, control)
    if step % 100 == 0:
        print(
            f"t={step * dt:6.1f} s"
            f" | altitude={state.altitude:7.1f} m"
            f" | airspeed={state.airspeed:5.1f} m/s"
            f" | roll={np.rad2deg(state.roll):6.1f} deg"
        )
