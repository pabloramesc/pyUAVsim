# pyUAVsim

A lightweight, modular, and comprehensive Python simulator for education and research in aerial robotics, featuring interchangeable physical, sensor and actuator models, as well as estimation, guidance and control components.

## Motivation

Bridge the gap between educational flight simulators, which prioritize simplicity and readability, and general-purpose research simulators, which provide extensive capabilities at the cost of increased complexity.

The framework should facilitate the understanding, implementation, modification and evaluation of flight dynamics, system identification, state estimation, guidance and control algorithms.

## Existing simulators

| Simulator    | Strengths                                           | Limitations                                         |
| ------------ | --------------------------------------------------- | --------------------------------------------------- |
| MAVSim       | Educational, readable, textbook-based               | Primarily fixed-wing; chapter-oriented architecture |
| RotorPy      | Modular, research-oriented, aerodynamic modeling    | Primarily multirotor                                |
| PyFlyt       | Multi-airframe, RL integration                      | Dependency on PyBullet physics                      |
| JSBSim       | Extensive flight dynamics capabilities              | Greater architectural and configuration complexity  |
| **pyUAVsim** | **Readability, modularity, multi-airframe support** | Proposed project                                    |

## Flexible architecture

```mermaid
flowchart LR
    subgraph CMD["Command"]
        direction TB
        A[Mission]
        A2[Joystick]
        A3[Agent]
        A ~~~ A2 ~~~ A3
    end

    subgraph CTRL["Control"]
        direction TB
        B[Guidance]
        C[Flight Controller]
        D[Control Allocator]
        B --> C --> D
    end

    subgraph PHY["Physics"]
        direction TB
        E[Actuator System]
        F[Force & Moment Models]
        G[Rigid Body Dynamics]
        E --> F --> G
    end

    subgraph FB["Feedback"]
        direction TB
        H[Sensor System]
        I[State Estimator]
        H --> I
    end

    CMD     -->|Command| CTRL
    CTRL    -->|Control| PHY
    PHY     -->|True State| FB
    FB      -->|Estimated State| CTRL

    classDef generic fill:#dcfce7,stroke:#16a34a,color:#166534,stroke-width:2px
    class G,H,I generic
```

Green: generic reusable modules

### Control pipelines

| Control mode                     | Pipeline                                    |
| -------------------------------- | ------------------------------------------- |
| Autonomous mission               | Mission → Guidance → Controller → Allocator |
| Position control                 | Position controller → Allocator             |
| Velocity control                 | Velocity controller → Allocator             |
| Attitude control                 | Attitude controller → Allocator             |
| Angular rate control             | Rate controller → Allocator                 |
| Virtual control / Wrench control | Allocator                                   |
| Direct actuator control          | Actuators                                   |

Each airframe exposes only its supported control modes.

### Airframe actuator channels

| Airframe    | Example channels                                                   |
| ----------- | ------------------------------------------------------------------ |
| Fixed-wing  | `aileron`, `elevator`, `rudder`, `throttle`                        |
| V-tail      | `aileron`, `left_tail`, `right_tail`, `throttle`                   |
| Multirotor  | `motor_1`, ..., `motor_n`                                          |
| Ornithopter | `flapping`, `elevator`, `rudder`                                   |
| Helicopter  | `collective`, `cyclic_pitch`, `cyclic_roll`, `tail_pitch`, `motor` |
| VTOL        | Configuration-dependent combination                                |

### Reusable components

| Category                  | Components                                          |
| ------------------------- | --------------------------------------------------- |
| Dynamics                  | Rigid-body dynamics, numerical integrators          |
| Environment               | Atmosphere, gravity, wind, turbulence               |
| Sensors                   | IMU, GPS, barometer, magnetometer, pitot tube       |
| Noise                     | Gaussian noise, random walk, sensor bias            |
| Estimation                | Low-pass filter, EKF, UKF                           |
| Control                   | PID, LQR, MPC                                       |
| Actuators                 | Servo, brushless motor, ideal actuator              |
| Guidance                  | Trajectory tracker, path follower, waypoint manager |
| Forces                    | Gravity, propeller, rotor and drag models           |
| Optimization and analysis | Trim solvers, linearization, stability analysis     |
| Input                     | Joystick, keyboard, RL agent, external API          |
| Simulation                | Clock, scheduler, logging, visualization            |

### State management

Distributed state ownership approach, where each component maintains its own internal state.

- **Rigid-body state:** 12 states or 13 with quaternions.
- **Additional physical states:** actuator dynamics, unsteady aerodynamics, rotor inflow, wing phase.
- **Internal subsystem states:** sensor biases, estimator covariance, PID integrals and mission progress.

## Proposed use cases

The following syntax illustrates the intended user-facing API, not necessarily the final implementation.

### 1. Fixed-wing autonomous mission

Aerosonde model, waypoint navigation, onboard state estimation, real-time clock and visualization.

```python
from pyuavsim import Simulator, FixedWing, WaypointMission

vehicle = FixedWing(model="aerosonde")
mission = WaypointMission.from_file("waypoints.csv")

sim = Simulator(vehicle, command_source=mission)

sim.run(realtime=True, render=True)
```

### 2. Fixed-wing manual flight

Stabilized flight using joystick inputs, with real-time visualization and flight telemetry.

```python
vehicle = FixedWing(model="aerosonde")
joystick = Joystick(mode="stabilized")

sim = Simulator(vehicle, command_source=joystick)

sim.run(realtime=True, render=True)
```

### 3. Multirotor autonomous mission

Quadrotor waypoint tracking using onboard estimation and cascaded flight control.

```python
vehicle = Multirotor(model="quad_x")
mission = WaypointMission.from_file("waypoints.csv")

sim = Simulator(vehicle, command_source=mission)

sim.run(realtime=True, render=True)
```

Notice that only the vehicle definition changes compared with the fixed-wing example.

### 4. Multirotor manual flight

```python
vehicle = Multirotor(model="quad_x")
joystick = Joystick(mode="velocity")

sim = Simulator(vehicle, command_source=joystick)

sim.run(realtime=True, render=True)
```

### 5. Direct actuator control

Suitable for low-level control algorithms, system identification and actuator testing.

```python
vehicle = Multirotor(model="quad_x")
sim = Simulator(vehicle, dt=0.01)

commands = ActuatorCommand({
    "motor_1": 420.0,
    "motor_2": 430.0,
    "motor_3": 420.0,
    "motor_4": 430.0,
})

state = sim.step(commands)
```

### 6. Custom aerodynamic models

Comparison of analytical, oscillatory and data-driven aerodynamic models.

```python
vehicle = Ornithopter(
    aerodynamics=NeuralAerodynamicModel("model.pt"),
)

sim = Simulator(vehicle)
sim.run(duration=10.0)
```

This is particularly valuable for model validation and system identification in your research.

### 7. Reinforcement learning

```python
vehicle = Multirotor(model="quad_x")

env = UAVEnv(
    vehicle=vehicle,
    control_mode="motor_speed",
    task=HoverTask(),
)

obs, info = env.reset()
```

Provide a Gymnasium-compatible wrapper without making Gymnasium a mandatory dependency of the core simulator.

### 8. Additional use cases

- Model predictive control.
- System identification and aerodynamic model validation.
- Controller tuning and optimization.
- Linearization and flight stability analysis.
- Parameter uncertainty and Monte Carlo simulations.
- SLAM and visual navigation.
- SITL integration with external autopilots.

## Roadmap

### Phase 1 — Modular fixed-wing simulator**

- Refactor existing architecture and component interfaces.
- Separate rigid-body dynamics from force and moment models.
- Decouple sensors, estimation, guidance and control.
- Implement generic actuator models.
- Complete wind and turbulence models.
- Complete EKF implementation.
- Implement LQR and TECS controllers.
- Support autonomous, manual and direct control modes.
- Validate against existing simulation results and textbook examples.
- Document basic usage and component interfaces.

### Phase 2 — Multirotor

- Introduce multirotor dynamics and aerodynamic models.
- Implement geometry-based control allocation.
- Implement position, velocity, attitude and rate control.
- Support arbitrary rotor configurations where practical.
- Refine abstractions based on the second airframe.
- Validate against analytical and experimental benchmarks.
- Implement Gymnasium integration.

### Phase 3 — Ornithopter

- Implement oscillatory aerodynamic models.
- Introduce additional physical states and coupled integration.
- Support harmonic regression and neural network dynamics models.
- Implement ornithopter-specific controllers.
- Support system identification and model comparison.
- Explore CFD-derived aerodynamic coefficients and surrogate models.
- Validate using experimental flight data.

### Phase 4 — Other airframes

- V-tail configurations.
- VTOL and transition dynamics.
- Helicopters.
- Other unconventional aerial vehicles.

### Phase 5 — External integrations

- Camera and LiDAR models.
- SLAM and perception algorithms.
- ROS 2 interface.
- MAVLink interface.
- ArduPilot SITL compatibility.
- PX4 SITL compatibility.
- Optional external visualization and physics backends.
