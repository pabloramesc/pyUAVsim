"""Simulate aircraft equations of motion and trim conditions."""

import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from pyuavsim.aircraft.aerodynamic_model import AerodynamicModel
from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.airframe_parameters import AirframeParameters
from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.aircraft.actuator_state import ActuatorState
from pyuavsim.aircraft.propulsion_model import PropulsionModel
from pyuavsim.environment.atmosphere import AtmosphericConditions
from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT, EARTH_GRAVITY_VECTOR
from pyuavsim.environment.environment import EnvironmentConditions
from pyuavsim.math.kinematics import euler_kinematics, quaternion_kinematics
from pyuavsim.math.numeric_integration import rk4
from pyuavsim.math.rotation import rot_matrix_quat, rot_matrix_zyx


class AircraftDynamics:
    def __init__(
        self, params: AirframeParameters, use_quat: bool = False
    ) -> None:
        """Initialize the aircraft dynamics model.

        Args:
            params: Airframe parameters.
            use_quat: Use quaternion attitude representation instead of Euler angles.
        """
        self.use_quat = use_quat
        self.params = params
        self.aerodynamics = AerodynamicModel(params)
        self.propulsion = PropulsionModel(params)

    def update(
        self,
        state: AircraftState,
        control: ActuatorCommands | ActuatorState,
        dt: float,
        env: EnvironmentConditions | None = None,
    ) -> AircraftState:
        """Propagate the aircraft state through one simulation step.

        Args:
            state: Current aircraft state.
            control: Control inputs applied during the step.
            dt: Integration timestep in seconds.
            env: Local environmental conditions held during this step.
                Defaults to the conditions in the current state.

        Returns:
            New aircraft state, including its derivative and environmental conditions.
        """
        if state.use_quat != self.use_quat:
            raise ValueError("Aircraft state orientation must match the dynamics model.")
        if env is not None:
            state = AircraftState(
                x=state.x, x_dot=state.x_dot, use_quat=state.use_quat,
                env=env,
            )
        u = self.forces_moments(state, control)
        x = self.kinematics_dynamics(state.x, u, dt)
        x_dot = self.state_derivatives(x, u)
        return AircraftState(
            x=x, x_dot=x_dot, use_quat=self.use_quat, env=state.env
        )

    def forces_moments(
        self, state: AircraftState, deltas: ActuatorCommands | ActuatorState
    ) -> np.ndarray:
        """Calcuate external forces and moments acting on the aircraft due to gravity, aerodynamics and propulsion.

        Args:
            state: Current aircraft's state
            deltas: Current control deltas

        Returns:
            Total external forces and moments array in body frame: [fx, fy, fx, l, m, n]
        """
        # gravity force in body frame
        fg = state.R_vb @ (EARTH_GRAVITY_VECTOR * self.params.m)
        ug = np.concatenate([fg, np.zeros(3)])  # gravity doesn't generate any moment

        # aerodynamic forces and moments
        controls = deltas.controls if isinstance(deltas, ActuatorState) else deltas
        ua = self.aerodynamics.calculate_forces_moments(state, controls)

        # propulsion forces and moments
        up = self.propulsion.calculate_forces_moments(state, deltas)

        # total forces and moments
        return ug + ua + up

    def kinematics_dynamics(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """Integrate the kinematic and dynamic equations to calculate the new state.

        Args:
            x: Aircraft's state vector. The structure of this array depends on the
                orientation representation selected by `use_quat`: If euler angles are
                used, the array contains 12 elements: [pn, pe, pd, u, v, w, roll, pitch,
                yaw, p, q, r]. If quaternions are used, the array contains 13 elements:
                [pn, pe, pd, u, v, w, q0, q1, q2, q3, p, q, r]. By default None
            u: 6-size array with external forces and moments in body frame [fx, fy, fz,
                l, m, n].
            dt: Integration timestep in seconds.

        Returns:
            12-size array with updated state after integration: [pn, pe, pd, u, v, w,
            roll, pitch, yaw, p, q, r].

        Notes:
            The aircraft's state array `x` elements:
            - pn: Position North (meters)
            - pe: Position East (meters)
            - pd: Position Down (meters)
            - u: Velocity in body frame x-direction (m/s)
            - v: Velocity in body frame y-direction (m/s)
            - w: Velocity in body frame z-direction (m/s)
            - roll: Roll angle (radians)
            - pitch: Pitch angle (radians)
            - yaw: Yaw angle (radians)
            - p: Roll rate (radians/s)
            - q: Pitch rate (radians/s)
            - r: Yaw rate (radians/s)
            - q0, q1, q2, q3: Quaternions representing the aircraft's orientation

            The external forces and moments array `u` elements:
            - fx: External force in body frame x-direction (N)
            - fy: External force in body frame y-direction (N)
            - fz: External force in body frame z-direction (N)
            - l: External moment around body x-axis (Nm)
            - m: External moment around body y-axis (Nm)
            - n: External moment around body z-axis (Nm)
        """
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")
        func = lambda t, y: self.state_derivatives(y, u)
        dx = rk4(func, 0.0, x, dt)
        x2 = x + dx
        if self.use_quat:  # normalize quaternion after integration step
            quat_norm = np.linalg.norm(x2[6:10])
            if quat_norm > 0.0:
                x2[6:10] = x2[6:10] / quat_norm
        return x2

    def state_derivatives(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """State transition or dynamics function for numeric integration: dx/dt = f(x, u)

        Args:
            x: Aircraft's state vector. The structure of this array depends on the
                orientation representation selected by `use_quat`: If euler angles are
                used, the array contains 12 elements: [pn, pe, pd, u, v, w, roll, pitch,
                yaw, p, q, r] If quaternions are used, the array contains 13 elements:
                [pn, pe, pd, u, v, w, q0, q1, q2, q3, p, q, r] By default None
            u: 6-size array with external forces and moments: [fx, fy, fz, l, m, n]

        Returns:
            12-size array with time derivative of the aircraft's state: dx/dt

        Notes:
            The aircraft's state array `x` elements:
            - pn: Position North (meters)
            - pe: Position East (meters)
            - pd: Position Down (meters)
            - u: Velocity in body frame x-direction (m/s)
            - v: Velocity in body frame y-direction (m/s)
            - w: Velocity in body frame z-direction (m/s)
            - roll: Roll angle (radians)
            - pitch: Pitch angle (radians)
            - yaw: Yaw angle (radians)
            - p: Roll rate (radians/s)
            - q: Pitch rate (radians/s)
            - r: Yaw rate (radians/s)
            - q0, q1, q2, q3: Quaternions representing the aircraft's orientation

            The external forces and moments array `u` elements:
            - fx: External force in body frame x-direction (N)
            - fy: External force in body frame y-direction (N)
            - fz: External force in body frame z-direction (N)
            - l: External moment around body x-axis (Nm)
            - m: External moment around body y-axis (Nm)
            - n: External moment around body z-axis (Nm)
        """
        if self.use_quat:
            return self._state_derivatives_quat(x, u)
        else:
            return self._state_derivatives_euler(x, u)

    def _state_derivatives_quat(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """State transition function for quaternion representation of attitude.

        Args:
            x: 13-size array with aircraft's state vector: [pn, pe, pd, u, v, w, q0, q1,
                q2, q3, p, q, r]
            u: 6-size array with external forces and moments: [fx, fy, fz, l, m, n]

        Returns:
            13-size array with time derivative of the aircraft's state: dx/dt
        """
        x_dot = np.zeros(13)

        # Calculate position kinematics:
        # d[pn pe pd]/dt = R_bv * [u v w]
        R_bv = rot_matrix_quat(
            x[6:10]
        ).T  # transformation matrix from body frame to vehicle frame
        x_dot[0:3] = R_bv @ x[3:6]

        # Calculate position dynamics:
        # d[u v w]/dt = -[p q r] x [u v w] + 1/m * [fx fy fz]
        # u_dot = (r * v - q * w) + fx / m
        # v_dot = (p * w - r * u) + fy / m
        # w_dot = (q * u - p * v) + fz / m
        x_dot[3:6] = -np.cross(x[10:13], x[3:6]) + u[0:3] / self.params.m

        # Calculate attitude kinematics:
        # q_dot = 1/2 * Omega([p q r]) * q
        Omega = quaternion_kinematics(x[10:13])
        x_dot[6:10] = 0.5 * Omega @ x[6:10]

        # Calculate attitude dynamics:
        # d[p q r]/dt = J^-1 * (-[p q r] x (J * [p q r]) + [l m n])
        # p_dot = (Gamma1 * p * q - Gamma2 * q * r + Gamma3 * l + Gamma4 * n)
        # q_dot = (Gamma5 * p * r - Gamma6 * (p**2 - r**2) + m / Jy)
        # r_dot = (Gamma7 * p * q - Gamma1 * q * r + Gamma4 * l+ Gamma8 * n)
        x_dot[10:13] = self.params.Jinv @ (
            -np.cross(x[10:13], (self.params.J @ x[10:13])) + u[3:6]
        )

        return x_dot

    def _state_derivatives_euler(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """State transition function for euler angles representation of attitude.

        Args:
            x: 12-size array with aircraft's state vector: [pn, pe, pd, u, v, w, roll,
                yaw, pitch, p, q, r]
            u: 6-size array with external forces and moments: [fx, fy, fz, l, m, n]

        Returns:
            12-size array with time derivative of the aircraft's state: dx/dt
        """
        x_dot = np.zeros(12)

        # Calculate position kinematics:
        # d[pn pe pd]/dt = R_bv * [u v w]
        R_bv = rot_matrix_zyx(
            x[6:9]
        ).T  # transformation matrix from body frame to vehicle frame
        x_dot[0:3] = R_bv @ x[3:6]

        # Calculate position dynamics:
        # d[u v w]/dt = -[p q r] x [u v w] + 1/m * [fx fy fz]
        # u_dot = (r * v - q * w) + fx / m
        # v_dot = (p * w - r * u) + fy / m
        # w_dot = (q * u - p * v) + fz / m
        x_dot[3:6] = -np.cross(x[9:12], x[3:6]) + u[0:3] / self.params.m

        # Calculate attitude kinematics:
        # d[roll yaw pitch]/dt = R_euler * [p q r]
        R_euler = euler_kinematics(x[6:9])
        x_dot[6:9] = R_euler @ x[9:12]

        # Calculate attitude dynamics:
        # d[p q r]/dt = J^-1 * (-[p q r] x (J * [p q r]) + [l m n])
        # p_dot = (Gamma1 * p * q - Gamma2 * q * r + Gamma3 * l + Gamma4 * n)
        # q_dot = (Gamma5 * p * r - Gamma6 * (p**2 - r**2) + m / Jy)
        # r_dot = (Gamma7 * p * q - Gamma1 * q * r + Gamma4 * l+ Gamma8 * n)
        x_dot[9:12] = self.params.Jinv @ (
            -np.cross(x[9:12], (self.params.J @ x[9:12])) + u[3:6]
        )

        return x_dot

    def trim(
        self,
        Va: float,
        gamma: float = 0.0,
        R_orb: float = np.inf,
        verbose: bool = True,
        *,
        pos_ned: ArrayLike | None = None,
        yaw: float = 0.0,
        atmosphere: AtmosphericConditions | None = None,
    ) -> tuple[AircraftState, ActuatorCommands]:
        """Calculate the state and control inputs for steady flight.

        Args:
            Va: The trim airspeed value in m/s
            gamma: The trim path angle in radians, by default 0.0
            R_orb: The trim orbit radius in meters, by default np.inf
            verbose: Print trim calculation progress and results.
            pos_ned: Initial north, east, and down position in meters. Defaults to zero.
            yaw: Initial yaw angle in radians. Defaults to zero.
            atmosphere: Local atmospheric conditions for steady flight in calm wind.

        Returns:
            The trimmed aircraft state, including its ideal derivative, and control inputs.
            Warns if the optimizer fails or the resulting state is not in equilibrium.
        """
        pos_ned = np.zeros(3) if pos_ned is None else np.asarray(pos_ned, dtype=float)
        if pos_ned.shape != (3,) or not np.isfinite(pos_ned).all():
            raise ValueError("pos_ned must contain three finite NED coordinates.")
        if not np.isfinite(yaw):
            raise ValueError("yaw must be finite.")

        if verbose:
            print("Calculating trim states and deltas...")
            print(f"Trim conditions: Va={Va} m/s, gamma={gamma} rad, R_orb={R_orb} m")

        yaw_rate = Va * np.cos(gamma) / R_orb
        env = EnvironmentConditions(
            atmosphere=AtmosphericConditions() if atmosphere is None else atmosphere
        )

        # Optimize alpha, roll, pitch and the four actuator commands. The
        # velocity and angular rates follow from the requested trim conditions.
        def unpack(y: np.ndarray) -> tuple[AircraftState, ActuatorCommands]:
            alpha, roll, pitch = y[:3]
            x = np.zeros(12)
            x[:3] = pos_ned
            x[3:6] = [Va * np.cos(alpha), 0.0, Va * np.sin(alpha)]
            x[6:9] = [roll, pitch, yaw]
            x[9:12] = yaw_rate * np.array([
                -np.sin(pitch),
                np.sin(roll) * np.cos(pitch),
                np.cos(roll) * np.cos(pitch),
            ])
            return AircraftState(x, env=env), ActuatorCommands(y[3:])

        def objective(y: np.ndarray) -> float:
            state, control = unpack(y)
            forces_moments = self.forces_moments(state, control)
            x_dot = self._state_derivatives_euler(state.x, forces_moments)
            return np.sum(x_dot[3:6] ** 2) + np.sum(x_dot[9:12] ** 2)

        def path_constraint(y: np.ndarray) -> float:
            state, _ = unpack(y)
            return state.path_angle - gamma

        initial = np.zeros(7)
        initial[1] = np.arctan(Va**2 / (EARTH_GRAVITY_CONSTANT * R_orb))
        initial[2] = gamma
        initial[-1] = 0.5

        result = minimize(
            objective,
            x0=initial,
            method="SLSQP",
            tol=1e-12,
            constraints={"type": "eq", "fun": path_constraint},
            bounds=[(None, None)] * 6 + [(0.0, 1.0)],
            options={"maxiter": 1000, "disp": verbose},
        )
        state_trim, control_trim = unpack(result.x)
        residual = np.sqrt(result.fun)
        success = (
            result.success
            and residual <= 1e-4
            and abs(state_trim.path_angle - gamma) <= 1e-6
        )
        if not success:
            warnings.warn(
                f"Trim calculation did not reach equilibrium: {result.message}. "
                f"Acceleration residual: {residual:.3e}.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Return the ideal derivative in the requested attitude representation.
        x_trim = state_trim.x
        x_dot_trim = np.zeros_like(x_trim)
        x_dot_trim[:3] = state_trim.ned_velocity
        x_dot_trim[8] = yaw_rate

        if self.use_quat:
            quat = state_trim.quaternions
            rates = state_trim.angular_rates
            x_trim = np.concatenate([x_trim[:6], quat, rates])
            q_dot_trim = 0.5 * quaternion_kinematics(rates) @ quat
            x_dot_trim = np.concatenate([x_dot_trim[:6], q_dot_trim, x_dot_trim[9:12]])
            x_dot_trim[:3] = rot_matrix_quat(quat).T @ x_trim[3:6]

        state_trim = AircraftState(
            x_trim, x_dot=x_dot_trim, use_quat=self.use_quat, env=env
        )

        if verbose:
            if success:
                print("Trim calculation success!")
                print(state_trim)
                print(control_trim)
            else:
                print("Trim calculation failed!")

        return state_trim, control_trim
