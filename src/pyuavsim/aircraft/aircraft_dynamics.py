"""Simulate aircraft equations of motion and trim conditions."""

import numpy as np
from scipy.optimize import minimize

from pyuavsim.aircraft.aerodynamic_model import AerodynamicModel
from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.airframe_parameters import AirframeParameters
from pyuavsim.aircraft.control_inputs import ControlInputs
from pyuavsim.aircraft.propulsion_model import PropulsionModel
from pyuavsim.environment.constants import EARTH_GRAVITY_VECTOR
from pyuavsim.math.kinematics import euler_kinematics, quaternion_kinematics
from pyuavsim.math.numeric_integration import rk4
from pyuavsim.math.rotation import euler2quat, rot_matrix_quat, rot_matrix_zyx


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
        self, state: AircraftState, control: ControlInputs, dt: float
    ) -> AircraftState:
        """Propagate the aircraft state through one simulation step.

        Args:
            state: Current aircraft state.
            control: Control inputs applied during the step.
            dt: Integration timestep in seconds.

        Returns:
            New aircraft state, including its derivative and wind vector.
        """
        if state.use_quat != self.use_quat:
            raise ValueError("Aircraft state orientation must match the dynamics model.")
        u = self.forces_moments(state, control)
        x = self.kinematics_dynamics(state.x, u, dt)
        x_dot = self.state_derivatives(x, u)
        return AircraftState(x=x, x_dot=x_dot, wind=state.wind, use_quat=self.use_quat)

    def forces_moments(self, state: AircraftState, deltas: ControlInputs) -> np.ndarray:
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
        ua = self.aerodynamics.calculate_forces_moments(state, deltas)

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
    ) -> tuple[AircraftState, ControlInputs]:
        """Calculate the state and control inputs for steady flight.

        Args:
            Va: The trim airspeed value in m/s
            gamma: The trim path angle in radians, by default 0.0
            R_orb: The trim orbit radius in meters, by default np.inf
            verbose: Print trim calculation progress and results.

        Returns:
            The trimmed aircraft state and control inputs.
        """
        if verbose:
            print("Calculating trim states and deltas...")
            print(f"Trim conditions: Va={Va} m/s, gamma={gamma} rad, R_orb={R_orb} m")

        # desired derivative state for the trim conditions
        x_dot_trim = np.zeros(12)
        x_dot_trim[0] = +Va * np.cos(gamma)  # horizontal speed: d(pn)/dt
        x_dot_trim[1] = 0.0  # zero side speed: d(pe)/dt
        x_dot_trim[2] = -Va * np.sin(gamma)  # climb rate: d(pd)/dt
        x_dot_trim[8] = Va / R_orb * np.cos(gamma)  # turn rate: d(yaw)/dt

        # cuadratic error between desired x_dot_trim and dynamics function
        def objective(y: np.ndarray) -> float:
            x = y[0:12].copy()
            x[2] = 0.0  # Trim is calculated at sea level.
            state = AircraftState(x, use_quat=False)
            deltas = ControlInputs(y[12:16])
            u = self.forces_moments(state, deltas)
            x_dot = self._state_derivatives_euler(state.x, u)
            err = sum((x_dot_trim - x_dot) ** 2)
            return err

        # initial guesses for x_trim and delta_trim
        g = 9.80665  # gravity acceleration (m/s^2)
        x0_trim = np.zeros(12)
        x0_trim[3] = Va  # initial body velocity u (alpha = 0, beta = 0)
        x0_trim[6] = np.arctan2(Va**2, g * R_orb)  # initial roll angle
        x0_trim[7] = gamma  # initial pitch angle
        delta0_trim = np.zeros(4)
        delta0_trim[3] = 0.5

        # equality constrains
        def cons_eq_x(y: np.ndarray) -> np.ndarray:
            u, v, w = y[3:6]
            vel_mag = np.sqrt(u**2 + v**2 + w**2)
            return np.array(
                [
                    vel_mag - Va,  # velocity magnitude equals to airspeed
                    v - 0.0,  # zero side velocity
                ]
            )

        # inequality constrains
        def cons_ineq_u(y: np.ndarray) -> np.ndarray:
            delta_t = y[15]
            return np.array(
                [
                    delta_t - 0.0,  # delta_t > 0.0
                    1.0 - delta_t,  # delta_t < 1.0
                ]
            )

        # minimize calculate trim variables
        result = minimize(
            objective,
            x0=np.concatenate([x0_trim, delta0_trim]),
            method="SLSQP",
            tol=1e-9,
            constraints=[
                {"type": "eq", "fun": cons_eq_x},
                {"type": "ineq", "fun": cons_ineq_u},
            ],
            options={"maxiter": 1000, "disp": verbose},
        )
        state_trim = AircraftState(result.x[0:12], use_quat=False)
        deltas_trim = ControlInputs(result.x[12:16])

        if verbose:
            if result.success:
                print("Trim calculation success! Plotting results...")
                print(state_trim)
                print(deltas_trim)
            else:
                print("Trim calculation failed!")

        # compute trimmed states
        alpha = state_trim.alpha
        beta = state_trim.beta
        roll = state_trim.roll
        pitch = alpha + gamma
        if self.use_quat:
            quat = euler2quat(np.array([roll, pitch, 0.0]))
            x_trim = np.zeros(13)
            x_trim[0] = 0.0  # pn
            x_trim[1] = 0.0  # pe
            x_trim[2] = 0.0  # pd
            x_trim[3] = Va * np.cos(alpha) * np.cos(beta)  # u
            x_trim[4] = Va * np.sin(beta)  # v
            x_trim[5] = Va * np.sin(alpha) * np.cos(beta)  # w
            x_trim[6] = quat[0]  # q0
            x_trim[7] = quat[1]  # q1
            x_trim[8] = quat[2]  # q2
            x_trim[9] = quat[3]  # q3
            x_trim[10] = -Va / R_orb * np.sin(pitch)  # p
            x_trim[11] = Va / R_orb * np.sin(roll) * np.cos(pitch)  # q
            x_trim[12] = Va / R_orb * np.cos(roll) * np.cos(pitch)  # r
        else:
            x_trim = np.zeros(12)
            x_trim[0] = 0.0  # pn
            x_trim[1] = 0.0  # pe
            x_trim[2] = 0.0  # pd
            x_trim[3] = Va * np.cos(alpha) * np.cos(beta)  # u
            x_trim[4] = Va * np.sin(beta)  # v
            x_trim[5] = Va * np.sin(alpha) * np.cos(beta)  # w
            x_trim[6] = roll  # roll
            x_trim[7] = pitch  # pitch
            x_trim[8] = 0.0  # yaw
            x_trim[9] = -Va / R_orb * np.sin(pitch)  # p
            x_trim[10] = Va / R_orb * np.sin(roll) * np.cos(pitch)  # q
            x_trim[11] = Va / R_orb * np.cos(roll) * np.cos(pitch)  # r

        return AircraftState(x_trim, use_quat=self.use_quat), deltas_trim
