"""Satellite-to-ground-station access-window prediction.

Access windows are found by solving the elevation-mask crossing equation

    elevation(t) - station.min_elevation_deg = 0

for its sign changes over the analysis interval, then refining each crossing
epoch with a safeguarded bisection solve. The maximum-elevation instant inside
each pass is refined with a deterministic golden-section search on the elevation
itself, which avoids differentiating the elevation function.

Detection resolution (not the same as event tolerance)
-------------------------------------------------------
Two independent resolution limits exist:

- **Event tolerance** (``event_tolerance_seconds``) controls how precisely a
  *bracketed* AOS/LOS epoch is located, by bisection. Values are never read off
  the sample grid.
- **Detection resolution** (``detection_resolution_seconds``) controls the
  shortest pass that is guaranteed to be *found* at all. Because a coarse grid
  can step entirely over a brief pass (both interval endpoints below the mask),
  any interval whose endpoints are both below the mask is recursively subdivided
  down to the detection resolution before the pass is declared absent.

**Detection guarantee.** After recursive refinement, every leaf interval of the
returned grid either has width at most ``h`` (the detection resolution) or
contains a sign change of the mask function. Therefore any above-mask excursion
of duration ``T >= h`` must contain at least one grid point above the mask:
were it entirely between two consecutive grid points, both of those points
would be below the mask, and the recursion would then have subdivided their
interval until its width reached ``h`` — leaving no room for an excursion of
duration ``h`` or more bounded by below-mask endpoints.

    shortest guaranteed detectable pass duration  =  h

This guarantee is unconditional: it requires no bound on the elevation rate.
The analysis also reports the observed maximum elevation rate as a diagnostic,
and warns for any detected pass whose duration is shorter than ``h``: such a
pass happened to be caught, but was not guaranteed to be.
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
        detection_resolution_seconds: float | None = None,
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

        # Detection resolution defaults to the sampling interval, which is the
        # historical (no refinement) behaviour. Passing a smaller value enables
        # recursive subdivision of intervals whose endpoints are below the mask.
        if detection_resolution_seconds is None:
            detection_resolution_seconds = sampling_interval_seconds
        if detection_resolution_seconds <= 0.0:
            raise AccessWindowError(
                f"detection_resolution_seconds must be positive, got {detection_resolution_seconds}."
            )
        if detection_resolution_seconds > sampling_interval_seconds:
            raise AccessWindowError(
                "detection_resolution_seconds cannot exceed sampling_interval_seconds."
            )

        self.station = station
        self.tle = tle
        self.initial_state = initial_state
        self.start = start
        self.end = end
        self.sampling_interval_seconds = float(sampling_interval_seconds)
        self.event_tolerance_seconds = float(event_tolerance_seconds)
        self.detection_resolution_seconds = float(detection_resolution_seconds)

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

    def _refined_samples(self) -> tuple[list[Time], list[float]]:
        """Sample epochs and mask residuals, refining below-mask intervals.

        Intervals whose endpoints are both below the mask are recursively
        subdivided (bisection on the time axis) until their width reaches
        ``detection_resolution_seconds`` or an above-mask sample is found. This
        makes a pass narrower than the sampling interval detectable.

        Returns:
            ``(epochs, residuals)`` sorted by epoch, duplicates removed.
        """
        span = (self.end - self.start).sec
        count = max(0, int(math.floor(span / self.sampling_interval_seconds + 1e-9)))
        coarse = [
            self.start + TimeDelta(index * self.sampling_interval_seconds, format="sec")
            for index in range(count + 1)
        ]

        grid: list[tuple[Time, float]] = []
        for index in range(1, len(coarse)):
            left, right = coarse[index - 1], coarse[index]
            grid.extend(self._scan_interval(left, right))
        grid.sort(key=lambda item: item[0].jd)

        # De-duplicate epochs (shared interval boundaries).
        deduped: list[tuple[Time, float]] = []
        for epoch, residual in grid:
            if deduped and deduped[-1][0].jd == epoch.jd:
                continue
            deduped.append((epoch, residual))
        return [item[0] for item in deduped], [item[1] for item in deduped]

    def _scan_interval(self, left: Time, right: Time) -> list[tuple[Time, float]]:
        """Sample [left, right], subdividing while both ends are below the mask."""
        f_left = self._mask_function(left)
        f_right = self._mask_function(right)

        # An already-crossing interval needs no refinement: the bracket is
        # valid on its own.
        if (f_left >= 0.0) != (f_right >= 0.0):
            return [(left, f_left), (right, f_right)]

        width = (right - left).sec
        if width <= self.detection_resolution_seconds:
            return [(left, f_left), (right, f_right)]

        middle = left + TimeDelta(width / 2.0, format="sec")
        f_middle = self._mask_function(middle)
        # The middle sample is always part of the grid.
        return (
            self._scan_interval(left, middle)
            + [(middle, f_middle)]
            + self._scan_interval(middle, right)
        )

    def _observed_elevation_rate(self, epochs: list[Time], residuals: list[float]) -> float:
        """Observed maximum |d(elevation)/dt| over the scanned grid [deg/s]."""
        rate = 0.0
        for index in range(1, len(epochs)):
            dt = (epochs[index] - epochs[index - 1]).sec
            if dt <= 0.0:
                continue
            slope = abs(residuals[index] - residuals[index - 1]) / dt
            rate = max(rate, slope)
        return rate

    def analyse(self) -> AccessWindows:
        """Compute all access windows in the analysis interval.

        Crossings are located on the detection-resolution sampling grid, refined
        by bisection, then paired into passes. A pass active at either interval
        boundary is reported with that boundary as its AOS or LOS rather than a
        fabricated crossing.
        """
        samples, residuals = self._refined_samples()
        above = [value >= 0.0 for value in residuals]

        # Observed elevation rate is reported as a diagnostic. The detection
        # guarantee itself is unconditional and equals the detection resolution.
        max_rate = self._observed_elevation_rate(samples, residuals)
        shortest_detectable = self.detection_resolution_seconds

        if not samples:
            # Zero-length analysis interval and nothing to scan.
            provenance = self._build_provenance(
                ("Analysis interval is zero-length; no samples were evaluated.",),
                max_rate,
                shortest_detectable,
            )
            return AccessWindows(
                station_id=self.station.station_id,
                windows=(),
                provenance=provenance,
                detection_resolution_seconds=self.detection_resolution_seconds,
                observed_elevation_rate_deg_s=max_rate,
                shortest_detectable_pass_seconds=shortest_detectable,
            )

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
            if duration < shortest_detectable:
                warnings.append(
                    f"Pass at {pass_.rise.isot} lasts {duration:.1f} s, which is "
                    "shorter than the detection resolution of "
                    f"{shortest_detectable:g} s; such a pass was detected but is "
                    "below the guaranteed detectable duration."
                )

        provenance = self._build_provenance(
            tuple(dict.fromkeys(warnings)), max_rate, shortest_detectable
        )
        return AccessWindows(
            station_id=self.station.station_id,
            windows=windows,
            provenance=provenance,
            detection_resolution_seconds=self.detection_resolution_seconds,
            observed_elevation_rate_deg_s=max_rate,
            shortest_detectable_pass_seconds=shortest_detectable,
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

    def _build_provenance(
        self,
        warnings: tuple[str, ...],
        max_rate: float,
        shortest_detectable: float,
    ) -> MissionProvenance:
        from ..core.time.time_systems import eop_quality

        guarantee = f"{shortest_detectable:g} s"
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
                f"Detection resolution {self.detection_resolution_seconds:g} s; "
                f"observed elevation rate {max_rate:.4f} deg/s; shortest "
                f"guaranteed detectable pass duration {guarantee}. This "
                "guarantee holds for any pass at least as long as the detection "
                "resolution, with no assumption on the elevation rate.",
            ),
            warnings=warnings,
        )


def access_windows_from_input(
    calculator: AccessWindowCalculator,
) -> AccessWindows:
    """Convenience wrapper for :meth:`AccessWindowCalculator.analyse`."""
    return calculator.analyse()
