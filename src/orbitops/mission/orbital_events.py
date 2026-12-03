"""Deterministic orbital event detection.

Detects orbital events from scalar event functions of the spacecraft state,
using direction-aware detection and numerical refinement of the event epochs.

Event functions
---------------
- **Ascending / descending node** — the z-component of the position changes
  sign across the reference-frame equator:

      g(t) = z(t) = 0

  The crossing is *ascending* when vz > 0 at the crossing, *descending* when
  vz < 0.

  *Which equator?* The equator used is **the one of the analysis frame**, and
  only that one. For a TLE-sourced analysis the frame is TEME (equator = the
  true equator of date, free of polar motion); for a state-sourced analysis the
  caller's frame is used, commonly ITRS (equator = the rotating equator,
  corrected for polar motion). A node detected in TEME is **not** a node in any
  other frame: re-projecting the same epoch into ITRS or GCRS moves the z = 0
  surface by the polar-motion amplitude and by precession/nutation respectively
  — both far larger than any event tolerance. The right ascension of the
  node is therefore deliberately omitted, and must be recomputed by the caller
  in the frame they intend. The frame actually used is recorded on every result
  as ``OrbitalEvents.provenance.reference_frame``, and the event position and
  velocity vectors are expressed in that same frame.

- **Perigee / apogee** — a radial turning point, where the radial velocity
  component is zero:

      g(t) = r · v = 0

  The event is a *perigee* when the radius is at a local minimum
  (r · v changes from negative to positive, i.e. the radius is growing after
  the event) and an *apogee* when the radius is at a local maximum. The sign of
  r · v after the event determines which.

Hyperbolic trajectories have no apogee: the radius grows without bound, so a
radial turning point with r · v going from positive to negative never occurs
after the first periapsis. Such an event is therefore only reported when it
exists in the data.

Circular orbits have no perigee or apogee: the radius is constant, so
r · v is identically zero and no isolated turning point exists. No events are
manufactured in that case.

Numerical refinement uses bisection on the scalar event function to
``event_tolerance_seconds``, the same convention as the other solvers.
"""

from __future__ import annotations

import math

from astropy.time import Time, TimeDelta

from ..core.propagation import propagate_two_body, sgp4_propagate
from ..core.propagation.sgp4 import TLE
from ..core.state import FramedState
from ..core.state_vectors import StateVector, dot_product, state_vector_magnitude
from .analysis import RootFindError, bisect_root
from .models import MissionProvenance, OrbitalEvent, OrbitalEvents

__all__ = [
    "DEFAULT_EVENT_TOLERANCE_SECONDS",
    "OrbitalEventError",
    "OrbitalEventDetector",
    "EVENT_KINDS",
]

#: Default event refinement tolerance, in seconds.
DEFAULT_EVENT_TOLERANCE_SECONDS = 1e-3
#: Maximum bisection iterations before declaring non-convergence.
_MAX_ITERATIONS = 80
#: Tolerance below which the eccentricity is treated as circular.
_CIRCULAR_TOL = 1e-8

#: Event kinds this detector can produce.
EVENT_KINDS = ("ascending_node", "descending_node", "perigee", "apogee")


class OrbitalEventError(ValueError):
    """Raised when orbital event detection cannot proceed."""

    pass


class OrbitalEventDetector:
    """Detects node crossings and radial turning points for a spacecraft.

    As with the other mission services, positions at intermediate epochs come
    from re-propagating through the same engine rather than interpolating
    sampled states.
    """

    def __init__(
        self,
        *,
        start: Time,
        end: Time,
        tle: TLE | None = None,
        initial_state: FramedState | None = None,
        sample_seconds: float = 60.0,
        event_tolerance_seconds: float = DEFAULT_EVENT_TOLERANCE_SECONDS,
    ) -> None:
        if (tle is None) == (initial_state is None):
            raise OrbitalEventError("Supply exactly one of 'tle' or 'initial_state'.")
        span = (end - start).sec
        if span < 0.0:
            raise OrbitalEventError("Analysis end must not precede its start.")
        if sample_seconds <= 0.0:
            raise OrbitalEventError("sample_seconds must be positive.")
        if event_tolerance_seconds <= 0.0:
            raise OrbitalEventError("event_tolerance_seconds must be positive.")

        self.tle = tle
        self.initial_state = initial_state
        self.start = start
        self.end = end
        self.sample_seconds = float(sample_seconds)
        self.event_tolerance_seconds = float(event_tolerance_seconds)

        if tle is not None:
            self.frame = "TEME"
            self.model = "sgp4"
            self.initial_epoch = tle.epoch
            self.input_reference = f"TLE {tle.satnum} ({tle.intldesg})"
            self.tle_epoch = tle.epoch
            self.tle_offset_seconds = (start - tle.epoch).sec
        else:
            assert initial_state is not None
            self.frame = initial_state.frame
            self.model = "two-body"
            self.initial_epoch = initial_state.epoch
            self.input_reference = f"state in {initial_state.frame} at {initial_state.epoch.isot}"
            self.tle_epoch = None
            self.tle_offset_seconds = None

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    def state_at(self, epoch: Time) -> FramedState:
        """Spacecraft state in the analysis frame at any epoch."""
        if self.tle is not None:
            result = sgp4_propagate(self.tle, epoch)
            return FramedState(
                state=StateVector(*result.state.position, *result.state.velocity),
                frame="TEME",
                epoch=epoch,
                model="sgp4",
                provenance=self.input_reference,
            )
        assert self.initial_state is not None
        dt = (epoch - self.initial_state.epoch).sec
        result = propagate_two_body(self.initial_state.position, self.initial_state.velocity, dt)
        return FramedState(
            state=StateVector(*result.state.position, *result.state.velocity),
            frame=self.frame,
            epoch=epoch,
            model="two-body",
            provenance=self.input_reference,
        )

    # ------------------------------------------------------------------
    # Scalar event functions
    # ------------------------------------------------------------------

    def _node_function(self, epoch: Time) -> float:
        return self.state_at(epoch).z

    def _radial_function(self, epoch: Time) -> float:
        state = self.state_at(epoch)
        return dot_product(state.position, state.velocity)

    def _radius(self, epoch: Time) -> float:
        return state_vector_magnitude(self.state_at(epoch).position)

    def radius(self, epoch: Time) -> float:
        """Orbit radius at an epoch [km]."""
        return self._radius(epoch)

    # ------------------------------------------------------------------
    # Event refinement
    # ------------------------------------------------------------------

    def _bisect(self, function, earlier: Time, later: Time) -> Time:
        """Refine a single root of ``function`` within [earlier, later]."""
        try:
            return bisect_root(
                function,
                earlier,
                later,
                self.event_tolerance_seconds,
                max_iterations=_MAX_ITERATIONS,
            )
        except RootFindError as exc:
            raise OrbitalEventError(str(exc)) from exc

    def _node_event(self, epoch: Time) -> OrbitalEvent:
        state = self.state_at(epoch)
        kind = "ascending_node" if state.vz > 0.0 else "descending_node"
        return OrbitalEvent(
            kind=kind,
            epoch=epoch,
            position=state.position,
            velocity=state.velocity,
            event_value=state.z,
        )

    def _radial_event(self, epoch: Time) -> OrbitalEvent:
        state = self.state_at(epoch)
        # Perigee if the radius is growing after the event, apogee if shrinking.
        step = min(1.0, self.event_tolerance_seconds * 10.0)
        after = self._radial_function(epoch + TimeDelta(step, format="sec"))
        before = self._radial_function(epoch - TimeDelta(step, format="sec"))
        if after < 0.0 and before > 0.0:
            kind = "apogee"
        else:
            kind = "perigee"
        return OrbitalEvent(
            kind=kind,
            epoch=epoch,
            position=state.position,
            velocity=state.velocity,
            event_value=dot_product(state.position, state.velocity),
        )

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def detect_nodes(self) -> tuple[OrbitalEvent, ...]:
        """Detect ascending and descending node crossings."""
        span = (self.end - self.start).sec
        count = max(0, int(math.floor(span / self.sample_seconds + 1e-9)))
        epochs = [
            self.start + TimeDelta(index * self.sample_seconds, format="sec")
            for index in range(count + 1)
        ]
        values = [self._node_function(epoch) for epoch in epochs]
        events: list[OrbitalEvent] = []
        for index in range(1, len(epochs)):
            if (values[index - 1] <= 0.0 <= values[index]) or (
                values[index - 1] >= 0.0 >= values[index]
            ):
                if values[index - 1] == 0.0 and values[index] == 0.0:
                    continue  # degenerate: the orbit stays in the z=0 plane
                epoch = self._bisect(self._node_function, epochs[index - 1], epochs[index])
                events.append(self._node_event(epoch))
        return tuple(events)

    def detect_radial_events(self) -> tuple[OrbitalEvent, ...]:
        """Detect perigee and apogee events (radial turning points)."""
        span = (self.end - self.start).sec
        count = max(0, int(math.floor(span / self.sample_seconds + 1e-9)))
        epochs = [
            self.start + TimeDelta(index * self.sample_seconds, format="sec")
            for index in range(count + 1)
        ]
        values = [self._radial_function(epoch) for epoch in epochs]
        if all(abs(value) < 1e-9 for value in values):
            # Circular orbit: r·v is identically zero, so no turning point
            # exists. No events are manufactured.
            return ()

        events: list[OrbitalEvent] = []
        previous_was_zero = False
        for index in range(1, len(epochs)):
            previous, current = values[index - 1], values[index]
            # Include a zero at either endpoint: a turning point can land
            # exactly on (or within roundoff of) a sample epoch, which a strict
            # sign test would miss.
            if (previous <= 0.0 <= current) or (previous >= 0.0 >= current):
                if previous == 0.0 and current == 0.0:
                    continue  # degenerate: constant zero (circular orbit)
                if previous == 0.0 and previous_was_zero:
                    # The previous bracket already consumed this sample as its
                    # upper endpoint; skip to avoid reporting the event twice.
                    previous_was_zero = False
                    continue
                epoch = self._bisect(self._radial_function, epochs[index - 1], epochs[index])
                events.append(self._radial_event(epoch))
            previous_was_zero = current == 0.0
        return tuple(events)

    def analyse(
        self, kinds: tuple[str, ...] = ("ascending_node", "descending_node", "perigee", "apogee")
    ) -> OrbitalEvents:
        """Detect the requested event kinds over the analysis interval."""
        unknown = [kind for kind in kinds if kind not in EVENT_KINDS]
        if unknown:
            raise OrbitalEventError(
                f"Unknown event kinds {unknown}. Valid: {', '.join(EVENT_KINDS)}."
            )
        events: list[OrbitalEvent] = []
        if "ascending_node" in kinds or "descending_node" in kinds:
            events.extend(e for e in self.detect_nodes() if e.kind in kinds)
        if "perigee" in kinds or "apogee" in kinds:
            events.extend(e for e in self.detect_radial_events() if e.kind in kinds)
        events.sort(key=lambda event: event.epoch.jd)
        return OrbitalEvents(events=tuple(events), provenance=self._build_provenance())

    def _build_provenance(self) -> MissionProvenance:
        from ..core.time.time_systems import eop_quality

        return MissionProvenance(
            analysis_id="orbital_events",
            propagation_model=self.model,
            input_reference=self.input_reference,
            initial_epoch=self.initial_epoch,
            analysis_start=self.start,
            analysis_end=self.end,
            time_scale=str(self.start.scale),
            reference_frame=self.frame,
            sampling_interval_seconds=self.sample_seconds,
            tle_epoch=self.tle_epoch,
            tle_offset_seconds=self.tle_offset_seconds,
            solar_ephemeris=None,
            iers_quality=eop_quality(self.start),
            event_tolerance_seconds=self.event_tolerance_seconds,
            assumptions=(
                "Node crossing: z = 0 on the analysis-frame equator; ascending "
                "when vz > 0, descending when vz < 0. The equator is that of "
                f"{self.frame} only and is not the equator of any other frame; "
                "right ascension is omitted for this reason.",
                "Radial turning point: r·v = 0; perigee when the radius is "
                "growing after the event, apogee when shrinking.",
                "Circular orbits produce no perigee or apogee events; hyperbolic "
                "trajectories produce no apogee.",
            ),
        )
