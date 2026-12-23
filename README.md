# Python UAV Simulator

A Python unmanned aircraft simulator based on the book *Small Unmanned Aircraft: Theory and Practice* by Randy Beard and Tim McLain.

For more information visit [uavbook](https://github.com/randybeard/mavsim_public).

## Overview

The Python UAV Simulator provides a comprehensive environment for simulating the behavior of unmanned aerial vehicles (UAVs). It allows users to explore aircraft dynamics, sensor readings, autopilot behavior, and actuator responses in a controlled simulation framework.

![screenshot](pics/screenshot_03.png)

## Getting Started

Clone the repository:

```bash
git clone https://github.com/pabloramesc/pyUAVsim.git
cd pyUAVsim
```

Create a virtual environment (Python 3.12 or newer) and install the `pyuavsim` package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the configurable example:

```bash
python example.py
```

### Quick start

Run an Aerosonde waypoint mission using the default simulation components.

```python
from pyuavsim import FixedWing, Simulator, WaypointMission

vehicle = FixedWing(model="aerosonde")
mission = WaypointMission.from_file("config/go_waypoint.wp")

sim = Simulator(vehicle, command_source=mission)
sim.run(realtime=True, render=True)
```

See [example.py](example.py) for configurable components and
[example_components.py](example_components.py) for the component-level simulation loop.

## Description

The simulator is composed of four main modules, each with distinct responsibilities and submodules. These modules are organized into three levels: Physical, Electrical, and Software.

![diagram](pics/diagram.png)

### Physical Level (Aircraft)

**Forces and Moments**:
Takes the current aircraft state and control deltas from the actuators.
Computes the forces (fx, fy, fz) and moments (l, m, n) acting on the aircraft.

**Kinematics and Dynamics**:
Uses the current state and forces and moments to compute the new state of the aircraft.

### Electrical Level

**Sensors**:
Simulates sensor readings and noise based on the true aircraft state.
Includes IMU (Inertial Measurement Unit), GPS, barometer, etc.

**Actuators**:
Takes autopilot control commands and computes the state of the actuators (servos and DC motors).
Outputs the control deltas for the aircraft simulator, closing the loop in the simulation.

### Software Level (Autopilot)

**Estimation Filters**:
Applies filters (e.g., Low Pass Filter, Kalman Filter) to sensor readings to estimate the aircraft state.

**Controll and Navigation**:
Uses the estimated state along with mission parameters or joystick/controller input to manage attitude control, path following (line or orbit), path managing, and path planning.

## Development

- [x] Main aircraft data handlers: `AircraftParameters`, `AircrafState` ...
- [x] Aircraft forces and moments (gravity, aerodynamic and propulsion) simulation
- [x] Aircraft kinematics and dynamics integration to calculate new state
- [x] Multi functional visualization tool based on Matplotlib
- [x] Trim calculation
- [x] Quaternions support
- [ ] Wind and atmospheric models integration
- [x] Realistic sensor data simulation including IMU, GPS, and barometer.
- [ ] Actuators simulation (servos and DC motor) with realistic transfer functions
- [x] Estimation filters for airtcraft's state estimation
- [x] Implement all autopilot layers: flight control, path following, path navigator and route manager.
- [x] Mission parametes (waypoints) support
- [ ] Add TECS (Total Energy Control System)
- [ ] Add LQR (Linear-Quadratic Regulator) controller
- [ ] Add PX4 fixed-wing controller
- [ ] Add auto-tuning method
- [ ] Implement Genetic Algorithm optimization
- [ ] Real-time external joystick/controller and autopilot modes (manual, FBW, auto...) support
- [ ] Unity or Unreal Engine 3D visualization framework

## Tests

Install the development dependencies and run the tests with an HTML coverage report:

```bash
python -m pip install -e '.[dev]'
python -m pytest --cov=pyuavsim --cov-report html
```

## License

This project is licensed under the MIT - see the [LICENSE](LICENSE) file for details.
