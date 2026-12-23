"""Follow a circular path using the navigation-mode autopilot."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand, OrbitPathFollower
from pyuavsim.gui import AttitudePositionPanel
from pyuavsim.gui.flight_control_panel import FlightControlPanel

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
airspeed = 25.0
aircraft = AircraftDynamics(params, use_quat=True)
state, control = aircraft.trim(Va=airspeed)
config = AutopilotConfig()
config.calculate_control_gains(params, state, control)
autopilot = Autopilot(config)

follower = OrbitPathFollower(config)
follower.set_path(center=np.array([0.0, 0.0, -2000.0]), radius=200.0, direction=1)

trajectory = AttitudePositionPanel(pos_3d=True)
tracking = FlightControlPanel(use_blit=True)
trajectory.fig.suptitle("Orbit following")
tracking.fig.suptitle("Autopilot tracking")
for ax in tracking.fig.axes:
    ax.lines[1].set_linestyle("--")
    ax.legend(loc="best", fontsize="small")
print("Close either plot to stop the simulation.")

step = 0
while plt.fignum_exists(trajectory.fig.number) and plt.fignum_exists(tracking.fig.number):
    step += 1
    course, altitude = follower.guidance(state.ned_position, state.course_angle)
    command = FlightCommand(course=course, altitude=altitude, airspeed=airspeed)
    control, status = autopilot.update(state, command, dt)
    tracking.add_data(time=(step - 1) * dt, ap_status=status)
    state = aircraft.update(state, control, dt)
    trajectory.add_data(state)

    if step % 100 == 0:
        distance = follower.get_lateral_distance(state.ned_position)
        print(
            f"t={step * dt:6.1f} s"
            f" | orbit error={distance - follower.orbit_radius:8.1f} m"
            f" | altitude={state.altitude:7.1f} m"
            f" | airspeed={state.airspeed:5.1f} m/s"
        )
        trajectory.update(state)
        tracking.update()
