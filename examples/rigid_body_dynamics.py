"""Integrate rigid-body motion under a constant body-frame force and moment."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AircraftDynamics, AircraftState, load_airframe_parameters_from_yaml
from pyuavsim.gui import AttitudePositionPanel

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
aircraft = AircraftDynamics(params, use_quat=True)

# Body-frame forces (N) followed by moments (Nm).
forces_moments = np.array([10.0, 0.0, 0.0, 0.1, 0.0, 0.0])

panel = AttitudePositionPanel()
panel.fig.suptitle("Rigid-body motion under constant loads")
print("Close the plot to stop the simulation.")

step = 0
while plt.fignum_exists(panel.fig.number):
    step += 1
    x = aircraft.kinematics_dynamics(state.x, forces_moments, dt)
    state = AircraftState(x, x_dot=aircraft.state_derivatives(x, forces_moments), use_quat=True)
    panel.add_data(state)
    if step % 10 == 0:
        panel.update(state, pause=0.01)
    if step % 100 == 0:
        print(
            f"t={step * dt:6.1f} s"
            f" | speed={np.linalg.norm(state.body_velocity):7.2f} m/s"
            f" | roll={np.rad2deg(state.roll):6.1f} deg"
        )
