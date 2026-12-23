"""Compare linear and nonlinear lift and drag coefficients."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AerodynamicModel, load_airframe_parameters_from_yaml

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
model = AerodynamicModel(params)
alpha_deg = np.linspace(-90, 90, 361)
alpha = np.deg2rad(alpha_deg)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, coefficient, models, label in [
    (axes[0], model.lift_coefficient_vs_alpha, ("accurate", "linear"), r"Lift coefficient $C_L$"),
    (axes[1], model.drag_coefficient_vs_alpha, ("quadratic", "linear"), r"Drag coefficient $C_D$"),
]:
    for variant, style in zip(models, ("-", "--")):
        values = [coefficient(a, model=variant) for a in alpha]
        ax.plot(alpha_deg, values, style, label=variant.capitalize())
    ax.set(xlabel="Angle of attack (deg)", ylabel=label)
    ax.axvline(0, color="0.5", linewidth=0.7)
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Aerosonde aerodynamic coefficients")
plt.show()
