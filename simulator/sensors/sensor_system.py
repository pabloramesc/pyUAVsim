from ..aircraft.aircraft_state import AircraftState
from .accel import Accel, AccelParams
from .airspeed import Airspeed, AirspeedParams
from .baro import Baro, BaroParams
from .compass import Compass, CompassParams
from .gps import GPS, GPSParams
from .gyro import Gyro, GyroParams
from .sensor import Sensor
from .sensor_reading import StandardSensorReadings


class StandardSensorSystem:
    def __init__(
        self,
        acc_params: AccelParams | None = None,
        gyr_params: GyroParams | None = None,
        baro_params: BaroParams | None = None,
        airspeed_params: AirspeedParams | None = None,
        compass_params: CompassParams | None = None,
        gps_params: GPSParams | None = None,
    ) -> None:
        self.t = 0.0

        acc_params = acc_params or AccelParams()
        self.acc = Accel(acc_params)

        gyr_params = gyr_params or GyroParams()
        self.gyr = Gyro(gyr_params)

        baro_params = baro_params or BaroParams()
        self.baro = Baro(baro_params)

        airspeed_params = airspeed_params or AirspeedParams()
        self.airspeed = Airspeed(airspeed_params)

        compass_params = compass_params or CompassParams()
        self.compass = Compass(compass_params)

        gps_params = gps_params or GPSParams()
        self.gps = GPS(gps_params)

        self.sensors: list[Sensor] = [
            self.acc,
            self.gyr,
            self.baro,
            self.airspeed,
            self.compass,
            self.gps,
        ]

    def reset(self, t: float = 0.0) -> None:
        """Reset the sensor clock and all individual sensors."""
        self.t = t
        for sensor in self.sensors:
            sensor.reset()

    def update(self, state: AircraftState, dt: float) -> StandardSensorReadings:
        """Sample the current aircraft state and advance the sensor clock."""
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")

        readings = StandardSensorReadings(
            accel=self.acc.update(state, self.t),
            gyro=self.gyr.update(state, self.t),
            baro=self.baro.update(state, self.t),
            airspeed=self.airspeed.update(state, self.t),
            compass=self.compass.update(state, self.t),
            gps=self.gps.update(state, self.t),
        )
        self.t += dt
        return readings
