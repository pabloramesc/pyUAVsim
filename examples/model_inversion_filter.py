"""Compare model-inversion estimates with ground truth during a climbing turn."""

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.estimation import ModelInversionFilter
from pyuavsim.sensors.sensor_system import StandardSensorSystem

np.random.seed(0)  # Reproducible simulation noise.
params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
time = np.arange(0.0, 100.0, dt)
aircraft = AircraftDynamics(params, use_quat=True)
state, control = aircraft.trim(Va=25.0, R_orb=100.0, gamma=np.deg2rad(10.0))
sensors = StandardSensorSystem()
estimator = ModelInversionFilter()

# Field names are shared by AircraftState and EstimatedState.
groups = {
    "Attitude": [("roll", "Roll", "deg"), ("pitch", "Pitch", "deg"), ("yaw", "Yaw", "deg")],
    "Angular rates": [
        ("p", "Roll rate", "deg/s"),
        ("q", "Pitch rate", "deg/s"),
        ("r", "Yaw rate", "deg/s"),
    ],
    "Air data": [("airspeed", "Airspeed", "m/s"), ("altitude", "Altitude", "m")],
    "GPS position": [("pn", "North", "m"), ("pe", "East", "m"), ("pd", "Down", "m")],
    "Ground velocity": [("groundspeed", "Ground speed", "m/s"), ("course_angle", "Course", "deg")],
}
fields = [field for group in groups.values() for field, _, _ in group]
truth = np.empty((time.size, len(fields)))
estimates = np.empty_like(truth)

for k in tqdm(range(time.size), desc="Estimating state", unit="step"):
    estimate = estimator.update(sensors.update(state, dt), dt)
    truth[k] = [getattr(state, field) for field in fields]
    estimates[k] = [getattr(estimate, field) for field in fields]
    state = aircraft.update(state, control, dt)

print("\nEstimation errors over the complete flight")
print(f"{'Variable':<16} {'RMSE':>12} {'Bias':>12}  Unit")
column = 0
for title, variables in groups.items():
    fig, axes = plt.subplots(
        len(variables), 1, sharex=True,
        figsize=(10, 2.4 * len(variables)), layout="constrained",
    )
    fig.suptitle(title)
    for ax, (_, label, unit) in zip(axes, variables):
        actual = truth[:, column]
        estimated = estimates[:, column]
        error = estimated - actual
        if unit == "deg":
            # Use circular errors and a continuous angle for plotting.
            error = (error + np.pi) % (2 * np.pi) - np.pi
            actual = np.rad2deg(np.unwrap(actual))
            error = np.rad2deg(error)
            estimated = actual + error
        elif unit == "deg/s":
            actual, estimated, error = np.rad2deg([actual, estimated, error])
        print(f"{label:<16} {np.sqrt(np.mean(error**2)):12.3f} {np.mean(error):12.3f}  {unit}")
        ax.plot(time, actual, label="Ground truth")
        ax.plot(time, estimated, "--", label="Estimate")
        ax.set_ylabel(f"{label} ({unit})")
        ax.grid(alpha=0.3)
        column += 1
    axes[0].legend()
    axes[-1].set_xlabel("Time (s)")

plt.show()
