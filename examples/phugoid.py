"""Observe the open-loop phugoid response to a 10% airspeed perturbation."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AircraftDynamics, AircraftState, load_airframe_parameters_from_yaml
from pyuavsim.environment import Environment

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
time = np.arange(0.0, 120.0, dt)
aircraft = AircraftDynamics(params, use_quat=True)
environment = Environment(atmosphere="isa")
trim_state, control = aircraft.trim(
    Va=25.0, pos_ned=[0.0, 0.0, -1000.0],
    atmosphere=environment.atmosphere.sample(1000.0),
)

# Perturb the body velocity while holding the trim control inputs fixed.
x = trim_state.x.copy()
x[3:6] *= 1.1
state = AircraftState(x, use_quat=True, conditions=trim_state.conditions)
response = np.empty((time.size, 3))
for k in range(time.size):
    response[k] = [state.airspeed, state.altitude, np.rad2deg(state.pitch)]
    state = aircraft.update(state, control, dt, environment.update(state, dt))

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")
fig.suptitle("Open-loop phugoid response")
labels = ["Airspeed (m/s)", "Altitude (m)", "Pitch (deg)"]
references = [trim_state.airspeed, trim_state.altitude, np.rad2deg(trim_state.pitch)]
print(f"{'Variable':<20} {'Minimum':>10} {'Maximum':>10}")
for ax, values, label, reference in zip(axes, response.T, labels, references):
    ax.plot(time, values, label="Response")
    ax.axhline(reference, color="0.4", linestyle="--", label="Trim")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    print(f"{label:<20} {values.min():10.2f} {values.max():10.2f}")
axes[0].legend()
axes[-1].set_xlabel("Time (s)")
plt.show()
