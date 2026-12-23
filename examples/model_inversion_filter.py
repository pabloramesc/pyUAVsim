"""Evaluate model-inversion estimates during closed-loop orbit tracking."""

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand, OrbitPathFollower
from pyuavsim.environment import Environment
from pyuavsim.estimation import ModelInversionFilter
from pyuavsim.sensors.sensor_system import StandardSensorSystem

np.random.seed(0)  # Reproducible simulation noise.
params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
time = np.arange(0.0, 100.0, dt)
airspeed = 25.0
altitude = 100.0
radius = 200.0
center = np.array([0.0, 0.0, -altitude])
environment = Environment(atmosphere="isa")
aircraft = AircraftDynamics(params, use_quat=True)
# Start on the orbit, heading clockwise along its tangent.
state, trim_control = aircraft.trim(
    Va=airspeed, pos_ned=center + [radius, 0.0, 0.0], yaw=np.pi / 2,
    atmosphere=environment.atmosphere.sample(altitude),
)
config = AutopilotConfig()
config.calculate_control_gains(params, state, trim_control)
autopilot = Autopilot(config)
follower = OrbitPathFollower(config)
follower.set_path(center, radius, direction=1)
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
orbit_error = np.empty(time.size)

for k in tqdm(range(time.size), desc="Tracking orbit", unit="step"):
    estimate = estimator.update(sensors.update(state, dt), dt)
    truth[k] = [getattr(state, field) for field in fields]
    estimates[k] = [getattr(estimate, field) for field in fields]
    orbit_error[k] = follower.get_lateral_distance(state.ned_position) - radius

    # Ground-truth feedback keeps tracking performance independent of the estimator.
    course, altitude_command = follower.guidance(state.ned_position, state.course_angle)
    command = FlightCommand(course=course, altitude=altitude_command, airspeed=airspeed)
    control, _ = autopilot.update(state, command, dt)
    state = aircraft.update(state, control, dt, environment.update(state, dt))

print("\nOrbit tracking errors (ground-truth feedback)")
airspeed_error = truth[:, fields.index("airspeed")] - airspeed
altitude_error = truth[:, fields.index("altitude")] - altitude
print(f"Radial RMSE: {np.sqrt(np.mean(orbit_error**2)):.3f} m")
print(f"Airspeed RMSE: {np.sqrt(np.mean(airspeed_error**2)):.3f} m/s")
print(f"Altitude RMSE: {np.sqrt(np.mean(altitude_error**2)):.3f} m")

fig, (path_ax, error_ax) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
fig.suptitle("Orbit tracking")
angle = np.linspace(0.0, 2 * np.pi, 361)
east, north = fields.index("pe"), fields.index("pn")
path_ax.plot(
    center[1] + radius * np.sin(angle), center[0] + radius * np.cos(angle),
    "k:", label="Reference orbit",
)
path_ax.plot(truth[:, east], truth[:, north], label="Ground truth")
path_ax.plot(estimates[:, east], estimates[:, north], "--", label="Estimated position")
path_ax.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
path_ax.legend()
error_ax.plot(time, orbit_error)
error_ax.axhline(0, color="0.5", linestyle="--")
error_ax.set(xlabel="Time (s)", ylabel="Radial error (m)")
for ax in (path_ax, error_ax):
    ax.grid(alpha=0.3)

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
