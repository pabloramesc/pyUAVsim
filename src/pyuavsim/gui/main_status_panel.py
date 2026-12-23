"""Display the main simulation status panel."""

from typing import override

import numpy as np

from pyuavsim.aircraft import AircraftState, ActuatorCommands
from pyuavsim.gui.attitude_view import AttitudeView
from pyuavsim.gui.horizontal_bar_view import HorizontalBarView
from pyuavsim.gui.panel_base import Panel
from pyuavsim.gui.position_plot import PositionPlot
from pyuavsim.gui.time_series_plot import TimeSeriesPlot


class MainStatusPanel(Panel):
    """Display aircraft attitude, position, control deltas, altitude, and airspeed.

    Attributes:
        attitude_view: The attitude view component.
        position_plot: The position plot component.
        delta_a_view: The horizontal bar view for aileron deflection.
        delta_e_view: The horizontal bar view for elevator deflection.
        delta_r_view: The horizontal bar view for rudder deflection.
        delta_t_view: The horizontal bar view for throttle position.
        altitude_plot: The time series plot for altitude.
        airspeed_plot: The time series plot for airspeed.
    """

    def __init__(self, figsize=(10, 6), use_blit: bool = False, **kwargs) -> None:
        """Initialize the MainStatusPanel with various views and plots.

        Args:
            figsize: Figure size of the panel, by default (10, 6).
            use_blit: Whether to use blitting for rendering, by default False.
        """
        super().__init__(figsize, use_blit)
        self.attitude_view = AttitudeView(self.fig, pos=221)
        self.position_plot = PositionPlot(self.fig, pos=222, is_3d=False)
        self.delta_a_view = HorizontalBarView(
            self.fig, (8, 2, 9), "Aileron", (-1.0, +1.0)
        )
        self.delta_e_view = HorizontalBarView(
            self.fig, (8, 2, 11), "Elevator", (-1.0, +1.0)
        )
        self.delta_r_view = HorizontalBarView(
            self.fig, (8, 2, 13), "Rudder", (-1.0, +1.0)
        )
        self.delta_t_view = HorizontalBarView(
            self.fig, (8, 2, 15), "Throttle", (0.0, 1.0)
        )
        self.altitude_plot = TimeSeriesPlot(
            self.fig, pos=426, ylabel="Altitude (m)", title="Altitude & Airspeed Log"
        )
        self.airspeed_plot = TimeSeriesPlot(
            self.fig, pos=428, ylabel="Airspeed (m/s)", xlabel="Time (s)"
        )
        self.add_components(
            [
                self.attitude_view,
                self.position_plot,
                self.delta_a_view,
                self.delta_e_view,
                self.delta_r_view,
                self.delta_t_view,
                self.altitude_plot,
                self.airspeed_plot,
            ]
        )
        self.fig.subplots_adjust(wspace=0.4, hspace=0.4)

    def add_data(self, time: float, state: AircraftState) -> None:
        """Add data to the main status views and plots.

        Args:
            time: The current time.
            state: The current state of the aircraft.

        Raises:
            ValueError: If the required keyword argument 'time' or 'state' is not
                provided.
        """
        self.position_plot.add_data(state.ned_position)
        self.altitude_plot.add_data(np.array([state.altitude]), time)
        self.airspeed_plot.add_data(np.array([state.airspeed]), time)

    def update_plots(self) -> None:
        """Update the position, altitude, and airspeed plots."""
        self.position_plot.update_plot()
        self.altitude_plot.update_plot()
        self.airspeed_plot.update_plot()

    def update_views(self, state: AircraftState, deltas: ActuatorCommands) -> None:
        """Update the attitude and control deltas views.

        Args:
            state: The current state of the aircraft.
            deltas: The current control surface deflections.

        Raises:
            ValueError: If the required keyword argument 'state' or 'deltas' is not
                provided.
        """
        self.attitude_view.update_view(state.attitude_angles)
        self.delta_a_view.update_view(deltas.aileron)
        self.delta_e_view.update_view(deltas.elevator)
        self.delta_r_view.update_view(deltas.rudder)
        self.delta_t_view.update_view(deltas.throttle)

    @override
    def update(
        self, state: AircraftState, deltas: ActuatorCommands, pause: float = 0.01
    ) -> None:
        """Update attitude, control deltas, position, altitude, and airspeed views.

        Args:
            state: The current state of the aircraft.
            deltas: The current control surface deflections.
            pause: Time in seconds to pause the plot update, by default 0.01

        Raises:
            ValueError: If the required keyword argument 'state' or 'deltas' is not
                provided.
        """
        return super().update(state=state, deltas=deltas, pause=pause)
