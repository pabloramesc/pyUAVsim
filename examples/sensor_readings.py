"""Compare delivered sensor measurements with ideal samples during flight."""

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.environment import Environment
from pyuavsim.sensors.sensor_system import StandardSensorSystem

np.random.seed(0)  # Reproducible simulation noise.
params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
time = np.arange(0.0, 100.0, dt)
aircraft = AircraftDynamics(params, use_quat=True)
environment = Environment(atmosphere="isa")
state, control = aircraft.trim(
    Va=25.0, R_orb=100.0, gamma=np.deg2rad(10.0),
    atmosphere=environment.atmosphere.sample(0.0),
)
sensors = StandardSensorSystem()

# Log each sensor in its native units, including its ideal and noisy values.
groups = {
    "accel": ("Accelerometer", ["X (g)", "Y (g)", "Z (g)"]),
    "gyro": ("Gyroscope", ["p (deg/s)", "q (deg/s)", "r (deg/s)"]),
    "baro": ("Barometer", ["Absolute pressure (kPa)"]),
    "airspeed": ("Pitot tube", ["Differential pressure (kPa)"]),
    "compass": ("Compass", ["Heading (deg)"]),
    "gps": ("GPS", ["North (m)", "East (m)", "Altitude (m)", "Ground speed (m/s)", "Course (deg)"]),
}
ideal = {name: [] for name in groups}
measured = {name: [] for name in groups}
sample_times = {name: [] for name in groups}
delivery_times = {name: [] for name in groups}

for t in tqdm(time, desc="Sampling sensors", unit="step"):
    readings = sensors.update(state, dt)
    for name in groups:
        reading = getattr(readings, name)
        # Record each delivered sample once; held readings are not new observations.
        if reading.is_new:
            ideal[name].append(reading.ideal_data)
            measured[name].append(reading.data)
            sample_times[name].append(reading.sample_time)
            delivery_times[name].append(t)
    state = aircraft.update(state, control, dt, environment.update(state, dt))

print("\nSensor errors relative to ideal samples")
print(f"{'Sensor / channel':<38} {'RMSE':>10} {'Bias':>10}")
for name, (title, labels) in groups.items():
    actual = np.array(ideal[name])
    values = np.array(measured[name])
    error = values - actual
    fig, axes = plt.subplots(
        len(labels), 1, sharex=True, squeeze=False,
        figsize=(10, 2.3 * len(labels) + 1), layout="constrained",
    )
    fig.suptitle(f"{title} ({len(actual)} samples)")
    for j, (ax, label) in enumerate(zip(axes[:, 0], labels)):
        if label.endswith("(deg)"):
            error[:, j] = (error[:, j] + 180.0) % 360.0 - 180.0
            actual[:, j] = np.rad2deg(np.unwrap(np.deg2rad(actual[:, j])))
            values[:, j] = actual[:, j] + error[:, j]
        channel_error = error[:, j]
        rmse = np.sqrt(np.mean(channel_error**2))
        print(f"{title + ' / ' + label:<38} {rmse:10.3f} {np.mean(channel_error):10.3f}")
        ax.plot(sample_times[name], actual[:, j], label="Ideal sample")
        ax.plot(
            delivery_times[name], values[:, j], ".-",
            markersize=2, linewidth=0.8, alpha=0.7, label="Measurement",
        )
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Simulation time (s)")

plt.show()
