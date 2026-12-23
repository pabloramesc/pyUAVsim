"""Visualize straight-line and circular guidance course fields."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.autopilot import AutopilotConfig, LinePathFollower, OrbitPathFollower
from pyuavsim.plot.path_followers import LineFollowerPlotter, OrbitFollowerPlotter

config = AutopilotConfig()
origin = np.array([2000.0, 1000.0, -50.0])
line = LinePathFollower(config)
line.set_path(origin, np.array([1.0, 1.0, 0.0]))
orbit = OrbitPathFollower(config)
orbit.set_path(center=origin, radius=500.0, direction=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
LineFollowerPlotter(line, ax=axes[0]).plot_course_field(distance=1000.0)
OrbitFollowerPlotter(orbit, ax=axes[1]).plot_course_field()
