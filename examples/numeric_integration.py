"""Compare three integrators against the analytical second-order step response."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.math.numeric_integration import crank_nicolson, euler, rk4

dt = 0.01
time = np.arange(0.0, 60.0, dt)
wn = 1.0  # Natural frequency (rad/s)
zeta = 0.1  # Damping ratio


def derivatives(t, state):
    """Return [y', y''] for a unit-step input."""
    y, dy = state
    return np.array([dy, wn**2 * (1.0 - y) - 2 * zeta * wn * dy])


# Analytical response of an underdamped second-order system.
wd = wn * np.sqrt(1 - zeta**2)
exact = 1 - np.exp(-zeta * wn * time) * (
    np.cos(wd * time) + zeta * wn / wd * np.sin(wd * time)
)
fig, (response_ax, error_ax) = plt.subplots(
    2, 1, sharex=True, figsize=(10, 7), layout="constrained",
)
response_ax.plot(time, exact, color="black", linewidth=2, label="Analytical")
print(f"{'Method':<24} {'RMSE':>12} {'Max error':>12}")
methods = [("Euler", euler), ("Runge-Kutta 4", rk4), ("Crank-Nicolson", crank_nicolson)]
for label, integrate in methods:
    state = np.zeros(2)
    response = np.zeros(time.size)
    for k in range(1, time.size):
        state += integrate(derivatives, time[k - 1], state, dt)
        response[k] = state[0]
    error = response - exact
    response_ax.plot(time, response, "--", label=label)
    error_ax.plot(time, np.abs(error), label=label)
    print(f"{label:<24} {np.sqrt(np.mean(error**2)):12.3e} {np.max(np.abs(error)):12.3e}")

overshoot = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
response_ax.axhline(
    1 + overshoot, color="0.5", linestyle=":", label=f"Peak ({overshoot:.1%} overshoot)",
)
response_ax.set(title="Unit-step response", ylabel="Response")
error_ax.set(xlabel="Time (s)", ylabel="Absolute error", yscale="log")
for ax in (response_ax, error_ax):
    ax.grid(alpha=0.3)
    ax.legend()
plt.show()
