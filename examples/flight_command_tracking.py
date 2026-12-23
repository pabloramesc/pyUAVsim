"""Track constant airspeed, course and altitude commands from a climbing turn."""

import matplotlib.pyplot as plt
import numpy as np

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand
from pyuavsim.gui.flight_control_panel import FlightControlPanel

params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
dt = 0.01
aircraft = AircraftDynamics(params, use_quat=True)
state, _ = aircraft.trim(25.0, np.deg2rad(10.0), 500.0, verbose=False)
trim_state, trim_control = aircraft.trim(Va=state.airspeed, verbose=False)
config = AutopilotConfig()
config.calculate_control_gains(params, trim_state, trim_control)
autopilot = Autopilot(config)
command = FlightCommand(course=np.deg2rad(180.0), altitude=1000.0, airspeed=trim_state.airspeed)

panel = FlightControlPanel(use_blit=False)
panel.fig.suptitle("Flight command tracking")
for ax in panel.fig.axes:
    ax.lines[1].set_linestyle("--")
    ax.legend(loc="best", fontsize="small")
print(
    f"Target: course {np.rad2deg(command.course):.0f} deg, "
    f"altitude {command.altitude:.0f} m, airspeed {command.airspeed:.1f} m/s"
)
print("Close the plot to stop the simulation.")

step = 0
while plt.fignum_exists(panel.fig.number):
    control, status = autopilot.update(state, command, dt)
    panel.add_data(time=step * dt, ap_status=status)
    state = aircraft.update(state, control, dt)
    step += 1
    if step % 10 == 0:
        panel.update()
    if step % 100 == 0:
        print(
            f"t={step * dt:6.1f} s"
            f" | course={np.rad2deg(state.course_angle) % 360:6.1f} deg"
            f" | altitude={state.altitude:7.1f} m"
            f" | airspeed={state.airspeed:5.1f} m/s"
        )
