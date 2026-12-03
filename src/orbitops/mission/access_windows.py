"""Satellite-to-ground-station access-window prediction.

Access windows are found by solving the elevation-mask crossing equation

    elevation(t) - station.min_elevation_deg = 0

for its sign changes over the analysis interval, then refining each crossing
epoch with a safeguarded bisection solve. The maximum-elevation instant inside
each pass is refined with a deterministic golden-section search on the elevation
itself, which avoids differentiating the elevation function.

Numerical method
----------------
- Sampling produces a coarse bracket; **event epochs are never taken from the
  sample grid**.
- Bisection is used rather than a SciPy root finder so that the production path
  stays free of a SciPy dependency. Bisection halves the bracket each iteration,
  so reaching a 1 ms event tolerance from a 60 s sample takes about 16
  propagations.
- Convergence is declared when the bracket is narrower than
  ``event_tolerance_seconds``. This is a *numerical* tolerance for the solver,
  not the physical accuracy of the prediction, which is dominated by the
  propagation model and (for SGP4) the element-set age.

Edge cases handled: a pass already active at the interval start, a pass still
active at the interval end, zero-access intervals, multiple passes, and short
passes whose duration is comparable to the sampling interval (reported as a
warning, because a coarse sampling grid can miss or mis-time such passes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from astropy.time import Time, TimeDelta

from ..core.propagation.sgp4 import TLE
from ..core.state import FramedState
from .analysis import RootFindError, bisect_root
from .ground_station import ASSUMPTIONS, GroundStation, TopocentricState, topocentric_state
from .models import AccessWindow, AccessWindows, MissionProvenance

__all__ = [
    "DEFAULT_EVENT_TOLERANCE_SECONDS",
    "DEFAULT_MAX_ITERATIONS",
    "AccessWindowError",
    "AccessWindowCalculator",
    "access_windows_from_input",
]

#: Default numerical tolerance for access event epochs.
DEFAULT_EVENT_TOLERANCE_SECONDS = 1e-3
#: Maximum bisection iterations before declaring non-convergence.
DEFAULT_MAX_ITERATIONS = 80

#: A pass shorter than this multiple of the sampling interval is flagged as a
#: potential short-pass sampling problem.
SHORT_PASS_SAMPLING_FACTOR = 2.0

#: Maximum golden-section iterations when locating maximum elevation.
_MAX_GOLDEN_ITERATIONS = 100


class AccessWindowError(ValueError):
    """Raised when access-window analysis cannot proceed."""

    pass


@dataclass(frozen=True)
class _Pass:
    """A raw pass bracket: rise and set epochs plus a peak estimate."""

    rise: Time
    setting: Time
    peak_epoch: Time
    peak_elevation_deg: float
    peak_slant_range_km: float
    azimuth_on_rise_deg: float
    azimuth_on_set_deg: float


class AccessWindowCalculator:
    """Computes access windows for one station from a TLE or a framed state.

    The calculator propagates on demand at arbitrary epochs, so event epochs
    are refined to the configured tolerance rather than being taken from the
    sampling grid.
    """

    def __init__(
        self,
        station: GroundStation,
        *,
        tle: TLE | None = None,
        initial_state: FramedState | None = None,
        start: Time,
        end: Time,
        sampling_interval_seconds: float,
        event_tolerance_seconds: float = DEFAULT_EVENT_TOLERANCE_SECONDS,
    ) -> None:
        if (tle is None) == (initial_state is None):
            raise AccessWindowError("Supply exactly one of 'tle' or 'initial_state'.")
        span = (end - start).sec
        if span < 0.0:
            raise AccessWindowError("Analysis end must not precede its start.")
        if not math.isfinite(sampling_interval_seconds) or sampling_interval_seconds <= 0:
            raise AccessWindowError(
                f"sampling_interval_seconds must be positive, got {sampling_interval_seconds}."
            )
        if event_tolerance_seconds <= 0.0:
            raise AccessWindowError(
                f"event_tolerance_seconds must be positive, got {event_tolerance_seconds}."
            )

        self.station = station
        self.tle = tle
        self.initial_state = initial_state
        self.start = start
        self.end = end
        self.sampling_interval_seconds = float(sampling_interval_seconds)
        self.event_tolerance_seconds = float(event_tolerance_seconds)

        if tle is not None:
            self.model = "sgp4"
            self.initial_epoch = tle.epoch
            self.input_reference = f"TLE {tle.satnum} ({tle.intldesg})"
            self.tle_epoch = tle.epoch
            self.tle_offset_seconds = (start - tle.epoch).sec
        else:
            if initial_state is None or initial_state.frame == "abstract":
                raise AccessWindowError(
                    "An abstract Phase 1A inertial state cannot be used for "
                    "access analysis. Label the state with an explicit frame "
                    "(GCRS or TEME) first."
                )
            self.model = "two-body"
            self.initial_epoch = initial_state.epoch
            self.input_reference = f"state in {initial_state.frame} at {initial_state.epoch.isot}"
            self.tle_epoch = None
            self.tle_offset_seconds = None

    # ------------------------------------------------------------------
    # Propagation and geometry
    # ------------------------------------------------------------------

    def _state_at(self, epoch: Time) -> FramedState:
        from ..core.frames import gcrs_to_itrs, teme_to_itrs
        from ..core.propagation import propagate_two_body, sgp4_propagate
        from ..core.state_vectors import StateVector

        if self.tle is not None:
            result = sgp4_propagate(self.tle, epoch)
            teme = FramedState(
                state=StateVector(*result.state.position, *result.state.velocity),
                frame="TEME",
                epoch=epoch,
                model="sgp4",
                provenance=self.input_reference,
            )
            return teme_to_itrs(teme)
        assert self.initial_state is not None
        dt = (epoch - self.initial_state.epoch).sec
        result = propagate_two_body(self.initial_state.position, self.initial_state.velocity, dt)
        source = FramedState(
            state=StateVector(*result.state.position, *result.state.velocity),
            frame=self.initial_state.frame,
            epoch=epoch,
            model="two-body",
            provenance=self.input_reference,
        )
        if source.frame == "ITRS":
            return source
        if source.frame == "GCRS":
            return gcrs_to_itrs(source)
        if source.frame == "TEME":
            return teme_to_itrs(source)
        raise AccessWindowError(f"Frame '{source.frame}' cannot be transformed to ITRS.")

    def topocentric_at(self, epoch: Time) -> TopocentricState:
        """Topocentric geometry of the spacecraft at an arbitrary epoch."""
        return topocentric_state(self.station, self._state_at(epoch), epoch)

    def elevation_at(self, epoch: Time) -> float:
        """Elevation angle of the spacecraft above the station horizon [deg]."""
        return self.topocentric_at(epoch).elevation_deg

    def _mask_function(self, epoch: Time) -> float:
        """Elevation minus the station's minimum elevation mask [deg]."""
        return self.elevation_at(epoch) - self.station.min_elevation_deg

    # ------------------------------------------------------------------
    # Root finding
    # ------------------------------------------------------------------

    def _bisect_crossing(self, earlier: Time, later: Time) -> Time:
        """Refine a single mask crossing to the event tolerance."""
        try:
            return bisect_root(
                self._mask_function,
                earlier,
                later,
                self.event_tolerance_seconds,
                max_iterations=DEFAULT_MAX_ITERATIONS,
            )
        except RootFindError as exc:
            raise AccessWindowError(str(exc)) from exc

    def _peak_elevation(self, earlier: Time, later: Time) -> tuple[Time, float, float]:
        """Locate the maximum-elevation instant inside a pass.

        Golden-section search maximises the elevation itself, so no derivative
        of the elevation function is required.
        """
        span = (later - earlier).sec
        if span <= 0.0:
            raise AccessWindowError("Peak search bracket is empty.")

        golden = (math.sqrt(5.0) - 1.0) / 2.0
        lower, upper = 0.0, span

        def elevation_at_offset(offset: float) -> float:
            return self.elevation_at(earlier + TimeDelta(offset, format="sec"))

        x1 = upper - golden * (upper - lower)
        x2 = lower + golden * (upper - lower)
        f1, f2 = elevation_at_offset(x1), elevation_at_offset(x2)
        for _ in range(_MAX_GOLDEN_ITERATIONS):
            if upper - lower <= self.event_tolerance_seconds:
                break
            if f1 < f2:
                lower, x1, f1 = x1, x2, f2
                x2 = lower + golden * (upper - lower)
                f2 = elevation_at_offset(x2)
            else:
                upper, x2, f2 = x2, x1, f1
                x1 = upper - golden * (upper - lower)
                f1 = elevation_at_offset(x1)

        offset = 0.5 * (lower + upper)
        peak_epoch = earlier + TimeDelta(offset, format="sec")
        observation = self.topocentric_at(peak_epoch)
        return peak_epoch, observation.elevation_deg, observation.slant_range_km

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def analyse(self) -> AccessWindows:
        """Compute all access windows in the analysis interval.

        Crossings are located on a sampling grid, refined by bisection, then
        paired into passes. A pass active at either interval boundary is reported
        with that boundary as its AOS or LOS rather than a fabricated crossing.
        """
        span = (self.end - self.start).sec
        count = max(0, int(math.floor(span / self.sampling_interval_seconds + 1e-9)))
        samples = [
            self.start + TimeDelta(index * self.sampling_interval_seconds, format="sec")
            for index in range(count + 1)
        ]
        residuals = [self._mask_function(epoch) for epoch in samples]
        above = [value >= 0.0 for value in residuals]

        # Bracketed crossings from the sampling grid.
        rise_brackets: list[tuple[Time, Time]] = []
        set_brackets: list[tuple[Time, Time]] = []
        for index in range(1, len(samples)):
            if above[index - 1] and not above[index]:
                set_brackets.append((samples[index - 1], samples[index]))
            elif not above[index - 1] and above[index]:
                rise_brackets.append((samples[index - 1], samples[index]))

        warnings: list[str] = []
        active_at_start = above[0]

        # Walk the transitions in time order. Each transition is either the
        # closing of an open pass (a set) or the opening of a new one (a rise).
        passes: list[_Pass] = []
        open_rise: Time | None = None
        open_rise_exact = False
        first_set_handled = False

        if active_at_start:
            open_rise = self.start
            open_rise_exact = True
            warnings.append(
                "An access window was already active at the analysis start; its "
                "AOS is reported at the interval start and is not an actual "
                "acquisition."
            )

        # Interleave the closing transitions with the opening ones in time order.
        closings = [(bracket[1], bracket) for bracket in set_brackets]
        openings = [(rise_bracket[1], rise_bracket) for rise_bracket in rise_brackets]
        timeline = sorted(closings + openings, key=lambda item: item[0].jd)

        for _key, bracket in timeline:
            is_closing = bracket in set_brackets
            if is_closing:
                if open_rise is None:
                    # A loss of signal with no matching acquisition in this
                    # interval: the pass began before the analysis started.
                    if not first_set_handled:
                        first_set_handled = True
                        open_rise = self.start
                        open_rise_exact = True
                        warnings.append(
                            "An access window was already active at the analysis "
                            "start; its AOS is reported at the interval start and "
                            "is not an actual acquisition."
                        )
                    else:
                        # Two consecutive losses with no rise between them should
                        # not occur; skip rather than fabricate a window.
                        continue
                setting = self._bisect_crossing(*bracket)
                if (setting - open_rise).sec > 0.0:
                    passes.append(self._complete_refined_pass(open_rise, setting, open_rise_exact))
                open_rise = None
                open_rise_exact = False
            else:
                if open_rise is not None:
                    # An acquisition while a pass is still open: the sampling
                    # grid split one pass. Keep the earlier opening.
                    continue
                open_rise = self._bisect_crossing(*bracket)
                open_rise_exact = False

        if open_rise is not None and (self.end - open_rise).sec > 0.0:
            passes.append(self._complete_refined_pass(open_rise, self.end, open_rise_exact))
            warnings.append(
                "The final access window was still active at the analysis end; "
                "its LOS is reported at the interval end and is not an actual "
                "loss of signal."
            )

        windows = tuple(
            AccessWindow(
                station_id=self.station.station_id,
                aos=pass_.rise,
                los=pass_.setting,
                max_elevation_epoch=pass_.peak_epoch,
                max_elevation_deg=pass_.peak_elevation_deg,
                max_elevation_slant_range_km=pass_.peak_slant_range_km,
                azimuth_at_aos_deg=pass_.azimuth_on_rise_deg,
                azimuth_at_los_deg=pass_.azimuth_on_set_deg,
                duration_seconds=(pass_.setting - pass_.rise).sec,
            )
            for pass_ in passes
        )

        if not windows:
            warnings.append(
                "No access windows found in the analysis interval for the "
                "configured elevation mask."
            )
        for pass_ in passes:
            duration = (pass_.setting - pass_.rise).sec
            if duration < SHORT_PASS_SAMPLING_FACTOR * self.sampling_interval_seconds:
                warnings.append(
                    f"Pass at {pass_.rise.isot} lasts {duration:.1f} s, which is "
                    f"less than {SHORT_PASS_SAMPLING_FACTOR:g}x the sampling "
                    "interval of "
                    f"{self.sampling_interval_seconds:g} s; short passes may be "
                    "missed or mis-timed by coarse sampling."
                )

        provenance = self._build_provenance(tuple(dict.fromkeys(warnings)))
        return AccessWindows(
            station_id=self.station.station_id,
            windows=windows,
            provenance=provenance,
        )

    def _complete_refined_pass(self, rise: Time, setting: Time, rise_is_exact: bool) -> _Pass:
        """Build a pass from refined crossing epochs and the peak elevation."""
        peak_epoch, peak_elevation, peak_range = self._peak_elevation(rise, setting)
        rise_observation = self.topocentric_at(rise)
        set_observation = self.topocentric_at(setting)
        return _Pass(
            rise=rise,
            setting=setting,
            peak_epoch=peak_epoch,
            peak_elevation_deg=peak_elevation,
            peak_slant_range_km=peak_range,
            azimuth_on_rise_deg=rise_observation.azimuth_deg,
            azimuth_on_set_deg=set_observation.azimuth_deg,
        )

    def _build_provenance(self, warnings: tuple[str, ...]) -> MissionProvenance:
        from ..core.time.time_systems import eop_quality

        return MissionProvenance(
            analysis_id="access_windows",
            propagation_model=self.model,
            input_reference=self.input_reference,
            initial_epoch=self.initial_epoch,
            analysis_start=self.start,
            analysis_end=self.end,
            time_scale=str(self.start.scale),
            reference_frame="ITRS",
            sampling_interval_seconds=self.sampling_interval_seconds,
            tle_epoch=self.tle_epoch,
            tle_offset_seconds=self.tle_offset_seconds,
            solar_ephemeris=None,
            iers_quality=eop_quality(self.start),
            event_tolerance_seconds=self.event_tolerance_seconds,
            assumptions=ASSUMPTIONS
            + (
                f"Elevation mask {self.station.min_elevation_deg} deg applied; "
                "event epochs refined by bisection to "
                f"{self.event_tolerance_seconds:g} s, which is the solver's "
                "numerical tolerance, not the physical prediction accuracy.",
            ),
            warnings=warnings,
        )


def access_windows_from_input(
    calculator: AccessWindowCalculator,
) -> AccessWindows:
    """Convenience wrapper for :meth:`AccessWindowCalculator.analyse`."""
    return calculator.analyse()
