"""Show servo and brushless motor step responses on a static test bench."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.actuators import BrushlessMotor, Servo
from pyuavsim.aircraft import load_airframe_parameters_from_yaml

params = load_airframe_parameters_from_yaml(
    Path(__file__).resolve().parents[1] / "config/aerosonde_parameters.yaml"
)
servo = Servo()
motor = BrushlessMotor(params)
airspeed = 0.0
rho = 1.225
dt = 0.002
time = np.arange(0.0, 1.0, dt)

active = (time >= 0.1) & (time < 0.6)
servo_command = np.where(active, np.deg2rad(30.0), 0.0)
throttle = np.where(active, 0.6, 0.0)

positions = [servo.update(command, dt) for command in servo_command]
speeds = [motor.update(command, dt, airspeed=airspeed, rho=rho) for command in throttle]
steady_speeds = [
    max(0.0, motor.propulsion.propeller_speed(params.Vmax * command, airspeed, rho))
    for command in throttle
]

fig, axes = plt.subplots(2, 1, sharex=True)
axes[0].step(time, np.rad2deg(servo_command), "--", where="post", label="Command")
axes[0].plot(time + dt, np.rad2deg(positions), label="Servo")
axes[0].set_ylabel("Deflection (deg)")
axes[1].step(
    time, np.array(steady_speeds) * 60.0 / (2.0 * np.pi), "--",
    where="post", label="Steady state",
)
axes[1].plot(time + dt, np.array(speeds) * 60.0 / (2.0 * np.pi), label="Motor")
axes[1].set_ylabel("Shaft speed (RPM)")
axes[1].set_xlabel("Time (s)")
for ax in axes:
    ax.legend()
    ax.grid()
fig.tight_layout()
plt.show()
