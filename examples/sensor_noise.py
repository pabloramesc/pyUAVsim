"""Compare iterative and batch generation of sensor noise."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.sensors.noise_models import get_brown_noise, get_pink_noise, get_white_noise

np.random.seed(0)  # Reproducible simulation noise.
fs = 1000.0  # Hz
time = np.arange(0.0, 60.0, 1.0 / fs)
n = time.size
noise_density = 8.4553e-3
bias_instability = 2.6309e-3
random_walk = 5.7262e-5
correlation_time = 1600.0

white = np.array([get_white_noise(noise_density, fs) for _ in time])
white_batch = get_white_noise(noise_density, fs, nlen=n)
pink = np.empty(n)
brown = np.empty(n)
pink_prev = brown_prev = 0.0
for k in range(n):
    pink_prev = pink[k] = get_pink_noise(bias_instability, correlation_time, fs, pink_prev)
    brown_prev = brown[k] = get_brown_noise(random_walk, fs, brown_prev)
pink_batch = get_pink_noise(bias_instability, correlation_time, fs, nlen=n)
brown_batch = get_brown_noise(random_walk, fs, nlen=n)

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
fig.suptitle("Sensor noise models")
print(f"{'Noise':<12} {'Iterative RMS':>16} {'Batch RMS':>16}")
series = [("White", white, white_batch), ("Pink", pink, pink_batch), ("Brown", brown, brown_batch)]
for ax, (label, iterative, batch) in zip(axes, series):
    ax.plot(time, iterative, linewidth=0.8, label="Iterative")
    ax.plot(time, batch, linewidth=0.8, alpha=0.8, label="Batch")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    print(f"{label:<12} {np.sqrt(np.mean(iterative**2)):16.5g} {np.sqrt(np.mean(batch**2)):16.5g}")
axes[0].legend()
axes[-1].set_xlabel("Time (s)")
plt.show()
