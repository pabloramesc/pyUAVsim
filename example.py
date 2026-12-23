"""
Copyright (c) 2024 Pablo Ramirez Escudero

This software is released under the MIT License.
https://opensource.org/licenses/MIT
"""

import time

from pyuavsim.actuators import ActuatorSystem
from pyuavsim.aircraft import (
    AircraftDynamics,
    ControlInputs,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.autopilot import Autopilot, AutopilotConfig
from pyuavsim.autopilot.mission_control import MissionControl
from pyuavsim.autopilot.waypoints import load_waypoints_from_txt
from pyuavsim.cli import SimConsole
from pyuavsim.estimation import ModelInversionFilter
from pyuavsim.gui import AttitudePositionPanel
from pyuavsim.sensors.sensor_system import StandardSensorSystem
from pyuavsim.utils.simulation_data import SimulationData

aerosonde_params = load_airframe_parameters_from_yaml(
    file_path=r"config/aerosonde_parameters.yaml"
)

waypoints_file = r"config/go_waypoint.wp"
waypoints_list = load_waypoints_from_txt(waypoints_file)

dt = 0.01

# Aircraft and trim
uav = AircraftDynamics(dt=dt, params=aerosonde_params, use_quat=True)
x_trim, delta_trim = uav.trim(Va=25.0)

# Autopilot configuration
config = AutopilotConfig()
config.calculate_control_gains(
    params=aerosonde_params, state_trim=uav.state, deltas_trim=ControlInputs(delta_trim)
)

# Subsytems
sensors = StandardSensorSystem()
estimator = ModelInversionFilter()
mission = MissionControl(config, waypoints_list, airspeed=25.0)
controller = Autopilot(config, initial_control=ControlInputs(delta_trim))
actuators = ActuatorSystem()


cli = SimConsole()
gui = AttitudePositionPanel(use_blit=False, pos_3d=True)

t_sim = 0.0  # simulation time
k_sim = 0  # simulation steps
t0 = time.time()
while True:
    t_sim += dt
    k_sim += 1

    measurements = sensors.update(uav.state, dt)
    estimated_state = estimator.update(measurements, dt)
    flight_cmd = mission.update(estimated_state, dt)
    control = controller.update(estimated_state, flight_cmd, dt)

    effective_control = actuators.update(control, dt)
    uav.update(effective_control)
    gui.add_data(state=uav.state)

    t_real = time.time() - t0
    if t_sim > t_real:
        cli.update(
            SimulationData(
                dt_sim=dt,
                t_sim=t_sim,
                k_sim=k_sim,
                uav_state=uav.state,
                control_deltas=controller.control_deltas,
                autopilot_status=controller.status,
                mission_control=mission,
            )
        )
        gui.update(state=uav.state, pause=0.01)
