from ..sensors.sensor_reading import StandardSensorReadings
from .estimation_filter import EstimatedState, EstimationFilter


class KalmanEstimator(EstimationFilter):
    """Full-state Kalman estimator pending implementation."""

    def reset(self) -> None:
        """Clear estimator state when the estimator is implemented."""

    def update(self, readings: StandardSensorReadings, dt: float) -> EstimatedState:
        raise NotImplementedError("Full-state Kalman estimation is not implemented.")
