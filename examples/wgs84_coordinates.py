"""Visualize geographic coordinates on the WGS84 reference ellipsoid."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.environment.geo import geo_to_wgs84
from pyuavsim.environment.geo_constants import WGS84_POLAR_RADIUS

cities = [
    (34.0, -118.0, "Los Angeles"),
    (40.7, -74.0, "New York"),
    (51.5, -0.1, "London"),
    (35.7, 139.7, "Tokyo"),
]
latitude, longitude = np.meshgrid(np.linspace(-90, 90, 90), np.linspace(-180, 180, 180))
# Convert the ellipsoid and city coordinates to kilometers for readable axes.
x, y, z = geo_to_wgs84(latitude, longitude) / 1000.0
fig = plt.figure(figsize=(9, 8), layout="constrained")
ax = fig.add_subplot(projection="3d")
ax.plot_surface(x, y, z, color="lightblue", alpha=0.22, linewidth=0)

print(f"{'City':<16} {'Latitude':>10} {'Longitude':>10} {'X (km)':>11} {'Y (km)':>11} {'Z (km)':>11}")
for lat, lon, name in cities:
    coords = geo_to_wgs84(lat, lon) / 1000.0
    ax.scatter(*coords, color="tab:blue", s=30)
    ax.text(*coords, name, fontsize=9)
    print(f"{name:<16} {lat:10.2f} {lon:10.2f}" + "".join(f"{c:11.1f}" for c in coords))

angles = np.linspace(-180, 180, 181)
ax.plot(*(geo_to_wgs84(np.zeros_like(angles), angles) / 1000.0), color="tab:red", label="Equator")
meridian_latitude = np.linspace(-90, 90, 181)
meridian = geo_to_wgs84(meridian_latitude, np.zeros_like(meridian_latitude)) / 1000.0
ax.plot(*meridian, color="tab:green", label="Greenwich meridian")
polar_radius = WGS84_POLAR_RADIUS / 1000.0
ax.plot([0, 0], [0, 0], [-polar_radius, polar_radius], color="0.3", label="Earth's axis")
ax.set(
    title="WGS84 Earth-centered, Earth-fixed coordinates",
    xlabel="X (km)", ylabel="Y (km)", zlabel="Z (km)",
)
ax.set_box_aspect((1, 1, 1))
ax.legend(loc="upper left")
plt.show()
