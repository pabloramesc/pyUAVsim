"""Plot propeller thrust and motor torque over airspeed and throttle."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import PropulsionModel, load_airframe_parameters_from_yaml

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
model = PropulsionModel(params)
airspeed = np.linspace(0.0, 30.0, 1000)
throttles = np.linspace(0.1, 1.0, 8)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, layout="constrained")
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(throttles)))
for throttle, color in zip(throttles, colors):
    voltage = params.Vmax * throttle
    thrust = [model.propulsion_force(voltage, va) for va in airspeed]
    torque = [model.propulsion_moment(voltage, va) for va in airspeed]
    label = f"{throttle:.0%} ({voltage:.1f} V)"
    axes[0].plot(airspeed, thrust, color=color, label=label)
    axes[1].plot(airspeed, torque, color=color, label=label)

for ax, ylabel in zip(axes, ("Thrust (N)", "Motor torque (Nm)")):
    ax.set(xlabel="Airspeed (m/s)", ylabel=ylabel)
    ax.axhline(0, color="0.5", linewidth=0.7)
    ax.grid(alpha=0.3)
axes[0].legend(title="Throttle", fontsize="small")
fig.suptitle("Aerosonde propulsion model")
plt.show()
