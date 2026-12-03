"""Earth-shadow (eclipse) prediction using a conical shadow model.

Model
-----
The Earth is modelled as a sphere of explicitly selected radius
``EARTH_SPHERE_RADIUS_KM`` intersecting the Sun-spacecraft line; the Sun is an
apparent disc of the documented IAU nominal radius at astropy's built-in solar
ephemeris position. Three regimes are distinguished from the apparent geometry
seen from the spacecraft:

- **Umbra** â€” the Sun is fully occulted: the spacecraft's perpendicular distance
  from the Sun-Earth axis is less than the point-source (umbral) shadow radius.
- **Penumbra** â€” the Sun is partially occulted: the perpendicular distance is less
  than the conical penumbral radius but greater than the umbral radius.
- **Sunlight** â€” no occultion.

Conical geometry (all distances in km):

    d_sun      = |Sun - spacecraft|
    along      = (Earth - spacecraft) . sun_unit          (<= 0 in shadow)
    depth      = -along
    perpendicular = |(Earth - spacecraft) x sun_unit|

    sun_angular_radius = asin(R_sun / d_sun)
    penumbra_radius    = R_earth * (1 + depth / d_sun) + depth * sun_angular_radius
    umbra_radius       = R_earth                      (point-source cone)

Event boundaries are refined by bisection on the regime classifier, never taken
from the sampling grid, and the spacecraft position at intermediate epochs is
obtained by re-propagating through the same engine rather than interpolating
samples.

Limitations (documented, not corrected here):
- The Earth is modelled as a **sphere**; oblateness is not included.
- No atmospheric refraction or halo effect.
- No solar limb darkening.
"""

from __future__ import annotations

import math

import astropy.units as u
from astropy.coordinates import GCRS, ITRS, get_sun
from astropy.time import Time, TimeDelta

from ..core.constants import EARTH_RADIUS_EQUATORIAL_KM
from ..core.propagation import propagate_two_body, sgp4_propagate
from ..core.propagation.sgp4 import TLE
from ..core.state import FramedState
from ..core.state_vectors import StateVector
from .analysis import RootFindError, bisect_root
from .models import (
    PENUMBRA,
    SUNLIT,
    UMBRA,
    EclipseAnalysis,
    MissionProvenance,
    ShadowInterval,
)

__all__ = [
    "SOLAR_RADIUS_KM",
    "EARTH_SPHERE_RADIUS_KM",
    "SOLAR_EPHEMERIS_SOURCE",
    "EclipseError",
    "EclipseCalculator",
]

#: IAU nominal solar radius [km] (IAU 2015 resolution B3, 6.957e5 km).
SOLAR_RADIUS_KM = 695700.0

#: Earth radius used for the shadow model [km]. The WGS-84 equatorial radius is
#: used as an explicitly selected spherical Earth radius.
EARTH_SPHERE_RADIUS_KM = EARTH_RADIUS_EQUATORIAL_KM

#: Provenance of the solar position used.
SOLAR_EPHEMERIS_SOURCE = (
    "astropy.coordinates.get_sun (built-in analytical/light-travel-corrected "
    "solar ephemeris, no network access)"
)

#: Default sampling interval for the scan, in seconds.
DEFAULT_SAMPLING_SECONDS = 60.0

#: Default event refinement tolerance, in seconds.
DEFAULT_EVENT_TOLERANCE_SECONDS = 1e-3

#: Maximum bisection iterations before declaring non-convergence.
_MAX_ITERATIONS = 80

#: Assumptions recorded on every eclipse result.
ASSUMPTIONS: tuple[str, ...] = (
    f"Earth modelled as a sphere of radius {EARTH_SPHERE_RADIUS_KM:.1f} km "
    "(WGS-84 equatorial radius); oblateness is not included.",
    f"Solar apparent disc radius uses the IAU nominal solar radius {SOLAR_RADIUS_KM:.0f} km.",
    "Conical shadow geometry from apparent angular separation; no atmospheric "
    "refraction, halo or solar limb darkening.",
    "Umbra: Sun fully occulted. Penumbra: Sun partially occulted.",
)


class EclipseError(ValueError):
    """Raised when eclipse analysis cannot proceed."""

    pass


class EclipseCalculator:
    """Computes Earth-shadow intervals for a spacecraft trajectory.

    The spacecraft position is obtained on demand from the same engine that
    produces the analysis states, so intermediate epochs used for event
    refinement do not depend on the sampling density.
    """

    def __init__(
        self,
        *,
        start: Time,
        end: Time,
        tle: TLE | None = None,
        initial_state: FramedState | None = None,
        sample_seconds: float = DEFAULT_SAMPLING_SECONDS,
        event_tolerance_seconds: float = DEFAULT_EVENT_TOLERANCE_SECONDS,
    ) -> None:
        if (tle is None) == (initial_state is None):
            raise EclipseError("Supply exactly one of 'tle' or 'initial_state'.")
        span = (end - start).sec
        if span < 0.0:
            raise EclipseError("Analysis end must not precede its start.")
        if sample_seconds <= 0.0:
            raise EclipseError("sample_seconds must be positive.")
        if event_tolerance_seconds <= 0.0:
            raise EclipseError("event_tolerance_seconds must be positive.")

        self.tle = tle
        self.initial_state = initial_state
        self.start = start
        self.end = end
        self.sample_seconds = float(sample_seconds)
        self.event_tolerance_seconds = float(event_tolerance_seconds)

        if tle is not None:
            self.frame = "ITRS"
            self.model = "sgp4"
            self.initial_epoch = tle.epoch
            self.input_reference = f"TLE {tle.satnum} ({tle.intldesg})"
            self.tle_epoch = tle.epoch
            self.tle_offset_seconds = (start - tle.epoch).sec
        else:
            assert initial_state is not None
            if initial_state.frame not in ("GCRS", "ITRS"):
                raise EclipseError(
                    f"Frame '{initial_state.frame}' is not compatible with the "
                    "solar ephemeris. Use GCRS or ITRS."
                )
            self.frame = initial_state.frame
            self.model = "two-body"
            self.initial_epoch = initial_state.epoch
            self.input_reference = f"state in {initial_state.frame} at {initial_state.epoch.isot}"
            self.tle_epoch = None
            self.tle_offset_seconds = None

    # ------------------------------------------------------------------
    # Position and geometry
    # ------------------------------------------------------------------

    def position_at(self, epoch: Time) -> tuple[float, float, float]:
        """Spacecraft position in the analysis frame [km] at any epoch."""
        from ..core.frames import gcrs_to_itrs, teme_to_itrs

        if self.tle is not None:
            result = sgp4_propagate(self.tle, epoch)
            teme = FramedState(
                state=StateVector(*result.state.position, *result.state.velocity),
                frame="TEME",
                epoch=epoch,
                model="sgp4",
                provenance=self.input_reference,
            )
            return teme_to_itrs(teme).position
        assert self.initial_state is not None
        dt = (epoch - self.initial_state.epoch).sec
        result = propagate_two_body(self.initial_state.position, self.initial_state.velocity, dt)
        source = FramedState(
            state=StateVector(*result.state.position, *result.state.velocity),
            frame=self.frame,
            epoch=epoch,
            model="two-body",
            provenance=self.input_reference,
        )
        if source.frame == "ITRS":
            return source.position
        return gcrs_to_itrs(source).position if source.frame == "GCRS" else source.position

    def _geometry(self, epoch: Time) -> tuple[float, float, bool]:
        """Return ``(penumbra_radius, perpendicular_distance, in_shadow)``."""
        position = self.position_at(epoch)
        target = GCRS(obstime=epoch) if self.frame == "GCRS" else ITRS(obstime=epoch)
        sun_frame = get_sun(epoch).transform_to(target)
        sun_km = tuple(sun_frame.cartesian.xyz.to_value(u.km))

        to_sun = tuple(sun_km[i] - position[i] for i in range(3))
        d_sun = math.sqrt(sum(v * v for v in to_sun))
        if d_sun <= 0.0:
            raise EclipseError("Solar distance is not positive.")
        sun_unit = tuple(v / d_sun for v in to_sun)

        d_earth = tuple(-position[i] for i in range(3))
        d_earth_mag = math.sqrt(sum(v * v for v in d_earth))
        along = sum(d_earth[i] * sun_unit[i] for i in range(3))
        perpendicular = math.sqrt(max(d_earth_mag**2 - along**2, 0.0))

        if along >= 0.0:
            # Spacecraft is on the Sun's side of Earth: no shadow.
            return (-perpendicular, perpendicular, False)

        depth = -along
        sun_angular_radius = math.asin(SOLAR_RADIUS_KM / d_sun)
        penumbra_radius = (
            EARTH_SPHERE_RADIUS_KM * (1.0 + depth / d_sun) + depth * sun_angular_radius
        )
        return (penumbra_radius, perpendicular, True)

    def _penumbra_margin_km(self, epoch: Time) -> float:
        """Penumbra radius minus perpendicular distance [km]."""
        radius, perpendicular, in_shadow = self._geometry(epoch)
        if not in_shadow:
            return -perpendicular
        return radius - perpendicular

    def _umbra_margin_km(self, epoch: Time) -> float:
        """Umbral (point-source) radius minus perpendicular distance [km]."""
        _radius, perpendicular, in_shadow = self._geometry(epoch)
        if not in_shadow:
            return -perpendicular
        return EARTH_SPHERE_RADIUS_KM - perpendicular

    def regime(self, epoch: Time) -> str:
        """Classify the shadow regime at an epoch."""
        if self._umbra_margin_km(epoch) > 0.0:
            return UMBRA
        if self._penumbra_margin_km(epoch) > 0.0:
            return PENUMBRA
        return SUNLIT

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def analyse(self) -> EclipseAnalysis:
        """Compute shadow intervals across the analysis interval.

        Regime boundaries are obtained by solving *both* shadow-margin equations
        inside every bracket that contains a transition. This matters because the
        penumbral shell is thin in time for a low orbit: a coarse sampling grid
        can report sunlight directly next to umbra, and only solving both margin
        crossings resolves the penumbral interval between them.
        """
        span = (self.end - self.start).sec
        count = max(0, int(math.floor(span / self.sample_seconds + 1e-9)))
        epochs = [
            self.start + TimeDelta(index * self.sample_seconds, format="sec")
            for index in range(count + 1)
        ]
        regimes = [self.regime(epoch) for epoch in epochs]

        boundaries: list[Time] = [epochs[0]]
        for index in range(1, len(epochs)):
            if regimes[index] == regimes[index - 1]:
                continue
            boundaries.extend(self._margin_roots(epochs[index - 1], epochs[index]))
        boundaries.append(epochs[-1])
        boundaries.sort(key=lambda epoch: epoch.jd)

        intervals: list[ShadowInterval] = []
        for start, end in zip(boundaries, boundaries[1:], strict=False):
            if (end - start).sec <= 0.0:
                continue
            middle = start + TimeDelta((end - start).sec / 2.0, format="sec")
            intervals.append(
                ShadowInterval(
                    regime=self.regime(middle),
                    start=start,
                    end=end,
                    duration_seconds=(end - start).sec,
                )
            )

        merged: list[ShadowInterval] = []
        for interval in intervals:
            if merged and merged[-1].regime == interval.regime:
                previous = merged[-1]
                merged[-1] = ShadowInterval(
                    regime=interval.regime,
                    start=previous.start,
                    end=interval.end,
                    duration_seconds=(interval.end - previous.start).sec,
                )
            else:
                merged.append(interval)

        penumbra_seconds = sum(i.duration_seconds for i in merged if i.regime == PENUMBRA)
        umbra_seconds = sum(i.duration_seconds for i in merged if i.regime == UMBRA)
        eclipse_count = sum(
            1
            for index in range(1, len(merged))
            if merged[index - 1].regime == SUNLIT and merged[index].regime == PENUMBRA
        )
        return EclipseAnalysis(
            intervals=tuple(merged),
            eclipse_count=eclipse_count,
            penumbra_seconds=penumbra_seconds,
            umbra_seconds=umbra_seconds,
            provenance=self._build_provenance(tuple(epochs)),
        )

    def _margin_roots(self, earlier: Time, later: Time) -> list[Time]:
        """Find every shadow-margin crossing strictly inside a bracket.

        Two scalar functions are solved:

        - the penumbra margin (perpendicular distance minus the penumbral cone
          radius), whose zero is the sunlight/penumbra boundary;
        - the umbra margin (perpendicular distance minus the umbral radius),
          whose zero is the penumbra/umbra boundary.

        Solving both recovers thin intermediate intervals that sampling alone
        would step over.
        """
        roots: list[Time] = []

        def bisect(function, lo: Time, hi: Time) -> Time | None:
            try:
                return bisect_root(
                    function,
                    lo,
                    hi,
                    self.event_tolerance_seconds,
                    max_iterations=_MAX_ITERATIONS,
                )
            except RootFindError:
                # No sign change for this margin inside the bracket.
                return None

        for function in (self._penumbra_margin_km, self._umbra_margin_km):
            root = bisect(function, earlier, later)
            if root is not None and earlier < root < later:
                roots.append(root)
        return sorted(set(roots), key=lambda epoch: epoch.jd)

    def _build_provenance(self, epochs: tuple[Time, ...]) -> MissionProvenance:
        from ..core.time.time_systems import eop_quality

        return MissionProvenance(
            analysis_id="eclipse",
            propagation_model=self.model,
            input_reference=self.input_reference,
            initial_epoch=self.initial_epoch,
            analysis_start=epochs[0],
            analysis_end=epochs[-1],
            time_scale=str(epochs[0].scale),
            reference_frame=self.frame,
            sampling_interval_seconds=self.sample_seconds,
            tle_epoch=self.tle_epoch,
            tle_offset_seconds=self.tle_offset_seconds,
            solar_ephemeris=SOLAR_EPHEMERIS_SOURCE,
            iers_quality=eop_quality(epochs[0]),
            event_tolerance_seconds=self.event_tolerance_seconds,
            assumptions=ASSUMPTIONS,
        )
