"""Prototype of translational Dryden gusts using the Beard and McLain model."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from pyuavsim.math.lti_systems import zpk2tf
from pyuavsim.math.transfer_function import TransferFunction


def dryden_parameters(h: float, turbulence: str) -> tuple[np.ndarray, np.ndarray]:
    """Return length scales (m) and turbulence standard deviations (m/s).

    Interpolate Table 4.1 of Beard and McLain using altitude above ground.
    Parameters stay constant outside 50–600 m. The severe multiplier is an
    empirical extension of the light and moderate cases in the table.
    """
    if not np.isfinite(h) or h < 0:
        raise ValueError("Altitude must be finite and nonnegative.")
    factors = {"light": 1.0, "moderate": 2.0, "severe": 4.0}
    if turbulence not in factors:
        raise ValueError(f"Invalid turbulence level '{turbulence}'.")

    altitudes = [50.0, 600.0]
    L_uv = np.interp(h, altitudes, [200.0, 533.0])
    L_w = np.interp(h, altitudes, [50.0, 533.0])
    sigma_uv = np.interp(h, altitudes, [1.06, 1.50])
    sigma_w = np.interp(h, altitudes, [0.70, 1.50])
    lengths = np.array([L_uv, L_uv, L_w])
    sigma = factors[turbulence] * np.array([sigma_uv, sigma_uv, sigma_w])
    return lengths, sigma


def generate_dryden_gusts(
    t: np.ndarray,
    Va: float,
    h: float,
    turbulence: str = "light",
) -> np.ndarray:
    """Return N-by-3 gust velocities at constant airspeed Va and altitude h.

    The filters start from zero and are driven by independent white noise.
    Time samples must be strictly increasing and resolve the filter dynamics.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all():
        raise ValueError("Time must be a finite 1D array with at least two samples.")
    dt = np.diff(t)
    if not np.all(dt > 0):
        raise ValueError("Time samples must be strictly increasing.")
    if not np.isfinite(Va) or Va <= 0:
        raise ValueError("Airspeed must be finite and positive.")

    lengths, sigma = dryden_parameters(h, turbulence)
    a_u, a_v, a_w = Va / lengths
    sigma_u, sigma_v, sigma_w = sigma

    Hu = TransferFunction(*zpk2tf([], [-a_u], sigma_u * np.sqrt(2 * a_u)))
    Hv = TransferFunction(*zpk2tf([-a_v / np.sqrt(3)], [-a_v] * 2, sigma_v * np.sqrt(3 * a_v)))
    Hw = TransferFunction(*zpk2tf([-a_w / np.sqrt(3)], [-a_w] * 2, sigma_w * np.sqrt(3 * a_w)))

    # The input is held over each integration interval. Scale its variance
    # by 1/dt so the continuous-time white-noise intensity is independent of dt.
    noise = np.zeros((3, t.size))
    noise[:, :-1] = np.random.normal(size=(3, t.size - 1)) / np.sqrt(dt)

    return np.column_stack([
        model.simulate(samples, t)
        for model, samples in zip((Hu, Hv, Hw), noise)
    ])


def plot_gusts(gusts: np.ndarray, t: np.ndarray) -> None:
    """Plot the three gust velocity components."""
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")
    fig.suptitle("Dryden gust velocities")
    for ax, axis, values in zip(axes, "uvw", gusts.T):
        ax.plot(t, values)
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.set_ylabel(f"{axis} gust (m/s)")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")


def plot_spectra(gusts: np.ndarray, dt: float, Va: float, lengths: np.ndarray, sigma: np.ndarray) -> None:
    """Compare Welch estimates with the theoretical one-sided Dryden PSDs."""
    frequency, measured = welch(gusts, fs=1.0 / dt, nperseg=4096, axis=0)
    omega = 2 * np.pi * frequency
    a_u, a_v, a_w = Va / lengths
    sigma_u, sigma_v, sigma_w = sigma
    # Convert the continuous-time filter spectra to one-sided PSDs per Hz.
    expected = np.column_stack([
        4 * sigma_u**2 * a_u / (a_u**2 + omega**2),
        2 * sigma_v**2 * a_v * (a_v**2 + 3 * omega**2) / (a_v**2 + omega**2)**2,
        2 * sigma_w**2 * a_w * (a_w**2 + 3 * omega**2) / (a_w**2 + omega**2)**2,
    ])
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    fig.suptitle("Dryden power spectral densities")
    for i, (ax, axis) in enumerate(zip(axes, "uvw")):
        ax.loglog(frequency[1:], measured[1:, i], label="Welch estimate")
        ax.loglog(frequency[1:], expected[1:, i], "--", label="Theoretical")
        ax.set_ylabel(f"{axis} PSD ((m/s)²/Hz)")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    axes[-1].set_xlabel("Frequency (Hz)")


if __name__ == "__main__":
    np.random.seed(0)
    Va = 25.0
    h = 1000.0
    turbulence = "severe"
    dt = 0.1
    t = np.arange(0.0, 3600.0, dt)
    lengths, sigma = dryden_parameters(h, turbulence)
    gusts = generate_dryden_gusts(t, Va, h, turbulence)

    # Discard the first five slowest filter time constants for validation.
    burn_in = 5 * max(lengths) / Va
    steady = t >= burn_in
    steady_gusts = gusts[steady]
    print(f"{turbulence.capitalize()} Dryden gusts at {Va:g} m/s and {h:g} m altitude")
    print(f"Discarded initial {burn_in:.1f} s transient.")
    print(f"{'Axis':<8} {'Mean (m/s)':>12} {'Std (m/s)':>12} {'Target (m/s)':>14}")
    for axis, values, target in zip("uvw", steady_gusts.T, sigma):
        print(f"{axis:<8} {np.mean(values):12.3f} {np.std(values):12.3f} {target:14.3f}")

    window = steady & (t < burn_in + 300.0)
    plot_gusts(gusts[window], t[window])
    plot_spectra(steady_gusts, dt, Va, lengths, sigma)
    plt.show()
