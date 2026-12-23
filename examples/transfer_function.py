"""Plot the step, impulse and frequency responses of a second-order system."""

import matplotlib.pyplot as plt

from pyuavsim.math.transfer_function import TransferFunction

wn = 10.0  # Natural frequency (rad/s)
zeta = 0.7  # Damping ratio
system = TransferFunction([wn**2], [1.0, 2 * zeta * wn, wn**2])
print(f"Natural frequency: {wn:g} rad/s, damping ratio: {zeta:g}")
print(f"Poles: {system.poles}")
print(f"Zeros: {system.zeros}")

fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
fig.suptitle("Second-order transfer function responses")
responses = [
    (axes[0, 0], "Step response", system.step),
    (axes[0, 1], "Impulse response", system.impulse),
]
for ax, title, response in responses:
    time, values = response()
    ax.plot(time, values)
    ax.set(title=title, xlabel="Time (s)", ylabel="Amplitude")

frequency, magnitude, phase = system.bode()
axes[1, 0].semilogx(frequency, magnitude)
axes[1, 0].set(title="Bode magnitude", xlabel="Frequency (rad/s)", ylabel="Magnitude (dB)")
axes[1, 1].semilogx(frequency, phase)
axes[1, 1].set(title="Bode phase", xlabel="Frequency (rad/s)", ylabel="Phase (deg)")
for ax in axes.flat:
    ax.grid(alpha=0.3, which="both")
plt.show()
