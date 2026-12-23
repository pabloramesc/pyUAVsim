"""Compare model inversion, cascaded attitude/position EKFs and a coupled full-state EKF."""

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand, OrbitPathFollower
from pyuavsim.environment import Environment
from pyuavsim.estimation import AttitudePositionEKF, FullStateEKF, ModelInversionFilter
from pyuavsim.math.angles import diff_angle_pi
from pyuavsim.sensors.sensor_system import StandardSensorSystem

np.random.seed(0)
params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
time = np.arange(0.0, 100.0, dt)
airspeed, altitude, radius = 25.0, 100.0, 200.0
center = np.array([0.0, 0.0, -altitude])
environment = Environment(atmosphere="isa")
aircraft = AircraftDynamics(params, use_quat=True)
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
inversion = ModelInversionFilter()
cascaded_ekf = AttitudePositionEKF()
full_ekf = FullStateEKF()

groups = {
    "Attitude": [("roll", "Roll", "deg"), ("pitch", "Pitch", "deg"), ("yaw", "Yaw", "deg")],
    "Angular rates": [
        ("p", "Roll rate", "deg/s"), ("q", "Pitch rate", "deg/s"), ("r", "Yaw rate", "deg/s"),
    ],
    "Air data": [("airspeed", "Airspeed", "m/s"), ("altitude", "Altitude", "m")],
    "Position": [("pn", "North", "m"), ("pe", "East", "m"), ("pd", "Down", "m")],
    "Ground velocity": [("groundspeed", "Ground speed", "m/s"), ("course_angle", "Course", "deg")],
}
fields = [field for variables in groups.values() for field, _, _ in variables]
labels = ("Model inversion", "Attitude-position EKFs", "Full-state EKF")
styles = ("--", ":", "-.")
truth = np.empty((time.size, len(fields)))
estimates = np.empty((len(labels), *truth.shape))
true_wind = np.empty((time.size, 2))
wind = np.empty((2, time.size, 2))
orbit_error = np.empty(time.size)

for k in tqdm(range(time.size), desc="Comparing estimators", unit="step"):
    readings = sensors.update(state, dt)
    direct = inversion.update(readings, dt)
    separate = cascaded_ekf.update(readings, dt)
    integrated = full_ekf.update(readings, dt)
    truth[k] = [getattr(state, field) for field in fields]
    for i, estimate in enumerate((direct, separate, integrated)):
        estimates[i, k] = [getattr(estimate, field) for field in fields]
    true_wind[k] = state.wind[:2]
    wind[:, k] = [cascaded_ekf.horizontal_wind, full_ekf.horizontal_wind]
    orbit_error[k] = follower.get_lateral_distance(state.ned_position) - radius

    # Ground-truth feedback keeps the reference flight identical for all estimators.
    course, height = follower.guidance(state.ned_position, state.course_angle)
    command = FlightCommand(course=course, altitude=height, airspeed=airspeed)
    control, _ = autopilot.update(state, command, dt)
    state = aircraft.update(state, control, dt, environment.update(state, dt))

print(f"\nOrbit radial RMSE: {np.sqrt(np.mean(orbit_error**2)):.3f} m")
print("Full-state estimation RMSE")
print(f"{'Variable':<16}" + "".join(f"{label:>24}" for label in labels) + "  Unit")
column = 0
for title, variables in groups.items():
    fig, axes = plt.subplots(
        len(variables), 1, sharex=True, figsize=(10, 2.4 * len(variables)), layout="constrained",
    )
    fig.suptitle(title)
    for ax, (_, label, unit) in zip(axes, variables):
        actual = truth[:, column]
        filtered = estimates[:, :, column]
        if unit == "deg":
            errors = np.rad2deg(diff_angle_pi(filtered, actual))
            actual = np.rad2deg(np.unwrap(actual))
            filtered = actual + errors
        else:
            if unit == "deg/s":
                actual, filtered = np.rad2deg(actual), np.rad2deg(filtered)
            errors = filtered - actual
        rmse = np.sqrt(np.mean(errors**2, axis=1))
        print(f"{label:<16}" + "".join(f"{value:24.3f}" for value in rmse) + f"  {unit}")
        ax.plot(time, actual, label="Ground truth", color="black")
        for values, name, style in zip(filtered, labels, styles):
            ax.plot(time, values, style, label=name)
        ax.set_ylabel(f"{label} ({unit})")
        ax.grid(alpha=0.3)
        column += 1
    axes[0].legend(fontsize="small")
    axes[-1].set_xlabel("Time (s)")

fig, (path_ax, error_ax) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
fig.suptitle("Orbit position estimation")
east, north = fields.index("pe"), fields.index("pn")
angle = np.linspace(0.0, 2 * np.pi, 361)
path_ax.plot(
    center[1] + radius * np.sin(angle), center[0] + radius * np.cos(angle),
    "k:", label="Reference orbit",
)
path_ax.plot(truth[:, east], truth[:, north], label="Ground truth", color="black")
for values, label, style in zip(estimates, labels, styles):
    path_ax.plot(values[:, east], values[:, north], style, label=label)
    error = np.linalg.norm(values[:, [east, north]] - truth[:, [east, north]], axis=1)
    error_ax.plot(time, error, style, label=label)

path_ax.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
error_ax.set(xlabel="Time (s)", ylabel="Horizontal position error (m)")
for ax in (path_ax, error_ax):
    ax.legend(fontsize="small")
    ax.grid(alpha=0.3)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5), layout="constrained")
fig.suptitle("Horizontal wind estimation")
for j, (ax, label) in enumerate(zip(axes, ("North wind (m/s)", "East wind (m/s)"))):
    ax.plot(time, true_wind[:, j], label="Ground truth", color="black")
    for values, name, style in zip(wind, labels[1:], styles[1:]):
        ax.plot(time, values[:, j], style, label=name)
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend()
axes[-1].set_xlabel("Time (s)")

plt.show()
