"""Validate the initial trim and subsequent open-loop flight conditions."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
aircraft = AircraftDynamics(params, use_quat=True)
dt = 0.01
time = np.arange(0.0, 100.0 + dt, dt)
Va = 25.0
altitude = 0.0
cases = [
    ("Level flight", 0.0, np.inf),
    ("Straight climb", 10.0, np.inf),
    ("Level turn", 0.0, 100.0),
    ("Climbing turn", 10.0, 100.0),
]

fig, axes = plt.subplots(5, 1, sharex=True, figsize=(10, 10), layout="constrained")
fig.suptitle("Open-loop trim validation (fixed actuator commands)")

for label, gamma_deg, radius in cases:
    gamma = np.deg2rad(gamma_deg)
    state, control = aircraft.trim(
        Va, gamma, radius, verbose=False, pos_ned=[0.0, 0.0, -altitude]
    )
    target_yaw_rate = Va * np.cos(gamma) / radius
    initial_roll = state.roll

    # Evaluate the physical equations independently of the ideal trim derivative.
    forces_moments = aircraft.forces_moments(state, control)
    actual_derivative = aircraft.state_derivatives(state.x, forces_moments)
    residual = actual_derivative - state.x_dot
    print(f"\n{label} (Va={Va:g} m/s, gamma={gamma_deg:g} deg, R={radius:g} m)")
    print(f"  Initial body acceleration residual: {np.linalg.norm(residual[3:6]):.3e} m/s²")
    print(f"  Initial angular acceleration residual: {np.linalg.norm(residual[-3:]):.3e} rad/s²")
    print(f"  Initial bank: {np.rad2deg(initial_roll):.2f} deg, throttle: {control.throttle:.1%}")

    errors = []
    for k, t in enumerate(time):
        expected_altitude = altitude + Va * np.sin(gamma) * t
        errors.append([
            state.airspeed - Va,
            np.rad2deg(state.path_angle - gamma),
            state.altitude - expected_altitude,
            np.rad2deg(state.roll - initial_roll),
            np.rad2deg(state.yaw_rate - target_yaw_rate),
        ])
        if k < time.size - 1:
            state = aircraft.update(state, control, dt)

    errors = np.array(errors)
    print(f"  Final airspeed: {state.airspeed:.2f} m/s, altitude: {state.altitude:.2f} m")
    print(f"  Final flight path angle: {np.rad2deg(state.path_angle):.2f} deg, bank: {np.rad2deg(state.roll):.2f} deg")
    print(f"  Maximum airspeed error: {np.max(np.abs(errors[:, 0])):.2f} m/s")
    print(f"  Maximum altitude error: {np.max(np.abs(errors[:, 2])):.2f} m")
    for ax, error in zip(axes, errors.T):
        ax.plot(time, error, label=label)

labels = [
    "Airspeed error (m/s)",
    "Path angle error (deg)",
    "Altitude error (m)",
    "Bank change (deg)",
    "Yaw rate error (deg/s)",
]
for ax, label in zip(axes, labels):
    ax.axhline(0, color="0.4", linestyle="--", linewidth=0.8)
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend(ncol=2)
axes[-1].set_xlabel("Time (s)")
plt.show()
