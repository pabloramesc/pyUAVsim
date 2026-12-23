import numpy as np

from ..environment.isa import isa_altitude, isa_density
from ..math.angles import wrap_angle_2pi
from ..sensors.sensor_reading import SensorReading, StandardSensorReadings
from .alpha_filter import AlphaFilter
from .estimation_filter import EstimatedState, EstimationFilter


class ModelInversionFilter(EstimationFilter):
    """Estimate flight variables from filtered standard sensor measurements."""

    def __init__(self) -> None:
        self.accel_lpf = AlphaFilter(tau=0.05)
        self.gyro_lpf = AlphaFilter(tau=0.05)
        self.baro_lpf = AlphaFilter(tau=0.1)
        self.airspeed_lpf = AlphaFilter(tau=0.1)
        self.compass_lpf = AlphaFilter(tau=0.2)
        self.gps_lpf = AlphaFilter(tau=0.0)
        self._sample_times: dict[AlphaFilter, float] = {}

    def reset(self) -> None:
        for lpf in (
            self.accel_lpf,
            self.gyro_lpf,
            self.baro_lpf,
            self.airspeed_lpf,
            self.compass_lpf,
            self.gps_lpf,
        ):
            lpf.reset()
        self._sample_times.clear()

    def update(self, readings: StandardSensorReadings, dt: float) -> EstimatedState:
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")

        gyro = self._filter_reading(self.gyro_lpf, readings.gyro, dt)
        p, q, r = np.deg2rad(gyro)

        baro = self._filter_reading(self.baro_lpf, readings.baro, dt)
        airspeed = self._filter_reading(self.airspeed_lpf, readings.airspeed, dt)
        altitude, Va = self._estimate_altitude_airspeed(baro.item(), airspeed.item())

        accel = self._filter_reading(self.accel_lpf, readings.accel, dt)
        roll, pitch = self._estimate_attitude_from_accel(accel)

        heading = self._estimate_heading_from_compass(readings.compass, dt)
        pn, pe, h_gps, Vg, course = self._estimate_gps(readings.gps, dt)

        return EstimatedState(
            roll=roll,
            pitch=pitch,
            yaw=wrap_angle_2pi(heading),
            p=p,
            q=q,
            r=r,
            airspeed=Va,
            altitude=altitude,
            pn=pn,
            pe=pe,
            pd=-h_gps,
            groundspeed=Vg,
            course_angle=wrap_angle_2pi(course),
        )

    def _filter_reading(
        self,
        lpf: AlphaFilter,
        reading: SensorReading,
        dt: float,
        data: np.ndarray | None = None,
    ) -> np.ndarray:
        """Filter each sample once, using its actual sampling interval."""
        previous_time = self._sample_times.get(lpf)
        if previous_time is not None and reading.sample_time <= previous_time:
            assert lpf.value is not None
            return lpf.value

        sample_dt = dt if previous_time is None else reading.sample_time - previous_time
        filtered = lpf.update(reading.data if data is None else data, sample_dt)
        self._sample_times[lpf] = reading.sample_time
        return filtered

    def _estimate_altitude_airspeed(
        self, baro: float, airspeed: float
    ) -> tuple[float, float]:
        """Convert filtered absolute and differential pressure to flight variables."""
        altitude = isa_altitude(baro * 1e3)
        Va = np.sqrt(2 * max(airspeed, 0.0) * 1e3 / isa_density(altitude))
        return altitude, Va.item()

    def _estimate_attitude_from_accel(self, accel: np.ndarray) -> tuple[float, float]:
        """Estimate roll and pitch from the normalized specific force."""
        acc_norm = np.linalg.norm(accel) + 1e-6
        ax, ay, az = accel / acc_norm
        roll = np.arctan2(-ay, -az)
        pitch = np.arcsin(ax)
        return roll, pitch

    def _estimate_heading_from_compass(self, reading: SensorReading, dt: float) -> float:
        """Filter heading using sine and cosine components to handle wrapping."""
        psi = np.deg2rad(reading.data.item())
        components = np.array([np.sin(psi), np.cos(psi)])
        psi_sin, psi_cos = self._filter_reading(
            self.compass_lpf, reading, dt, components
        )
        return np.arctan2(psi_sin, psi_cos)

    def _estimate_gps(
        self, reading: SensorReading, dt: float
    ) -> tuple[float, float, float, float, float]:
        """Estimate position and horizontal ground velocity from GPS."""
        pn, pe, h_gps, Vg, course_deg = reading.data
        course_rad = np.deg2rad(course_deg)
        vn, ve = Vg * np.cos(course_rad), Vg * np.sin(course_rad)

        components = np.array([pn, pe, h_gps, vn, ve])
        pn, pe, h_gps, vn, ve = self._filter_reading(
            self.gps_lpf, reading, dt, components
        )

        Vg_lpf = np.sqrt(vn**2 + ve**2)
        course_lpf = np.arctan2(ve, vn)
        return pn, pe, h_gps, Vg_lpf, course_lpf
