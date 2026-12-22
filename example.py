"""
Copyright (c) 2024 Pablo Ramirez Escudero

This software is released under the MIT License.
https://opensource.org/licenses/MIT
"""

import time

from simulator.aircraft import (
    AircraftDynamics,
    ControlDeltas,
    load_airframe_parameters_from_yaml,
)
from simulator.autopilot import Autopilot, AutopilotConfig
from simulator.autopilot.mission_control import MissionControl
from simulator.autopilot.waypoints import load_waypoints_from_txt
from simulator.cli import SimConsole
from simulator.estimation import ModelInversionFilter
from simulator.gui import AttitudePositionPanel
from simulator.sensors.sensor_system import StandardSensorSystem
from simulator.utils.simulation_data import SimulationData

params_file = r"config/aerosonde_parameters.yaml"
aerosonde_params = load_airframe_parameters_from_yaml(params_file)

dt = 0.01
uav = AircraftDynamics(dt, aerosonde_params, use_quat=True)
x_trim, delta_trim = uav.trim(Va=25.0)

sensors = StandardSensorSystem()
estimator = ModelInversionFilter()
# The model-inversion attitude estimate is not yet stable for full control feedback.
use_estimated_feedback = False
config = AutopilotConfig()
trim_control = ControlDeltas(delta_trim)
config.calculate_control_gains(aerosonde_params, uav.state, trim_control)
autopilot = Autopilot(config, initial_control=trim_control)

waypoints_file = r"config/go_waypoint.wp"
waypoints_list = load_waypoints_from_txt(waypoints_file)
mission = MissionControl(config, waypoints_list, airspeed=25.0)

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
    control_state = estimated_state if use_estimated_feedback else uav.state
    control = autopilot.update(control_state, flight_cmd, dt)

    uav.update(control)
    gui.add_data(state=uav.state)

    t_real = time.time() - t0
    if t_sim > t_real:
        cli.update(
            SimulationData(
                dt_sim=dt,
                t_sim=t_sim,
                k_sim=k_sim,
                uav_state=uav.state,
                control_deltas=autopilot.control_deltas,
                autopilot_status=autopilot.status,
                mission_control=mission,
            )
        )
        gui.update(state=uav.state, pause=0.01)
