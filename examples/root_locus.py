"""Explore the closed-loop poles of a transfer function as gain varies."""

import matplotlib.pyplot as plt

from pyuavsim.math.root_locus import root_locus
from pyuavsim.math.transfer_function import TransferFunction

system = TransferFunction([1, 3], [1, 3, 5, 1])
print(f"Open-loop poles: {system.poles}")
print(f"Open-loop zeros: {system.zeros}")
poles, gains = root_locus(system, figsize=(7, 6), show=False)
print(f"Calculated {len(gains):,} gain values from {gains.min():g} to {gains.max():g}.")
plt.title("Root locus of (s + 3) / (s³ + 3s² + 5s + 1)")
plt.tight_layout()
plt.show()
