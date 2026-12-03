"""Earth-shadow (eclipse) prediction using a conical shadow model.

Model
-----
The Earth is modelled as a sphere of explicitly selected radius
``EARTH_SPHERE_RADIUS_KM`` and the Sun as a disc of the documented IAU nominal
radius ``SOLAR_RADIUS_KM``. Both positions are taken from astropy's built-in
solar ephemeris and expressed in the analysis frame (GCRS or ITRS) at the same
epoch, so all vectors share one explicitly defined reference frame.

Let the Sun-spacecraft unit vector be ``sun_unit`` (from the spacecraft toward
the Sun) and the spacecraft position be **P**, with the Earth centre at the
origin. With

    to_sun        = Sun - P
    d_sun         = |to_sun|
    sun_unit      = to_sun / d_sun
    earth_to_sc   = -P                       (spacecraft -> Earth centre)
    along         = earth_to_sc . sun_unit
    perpendicular = |earth_to_sc - (along) sun_unit|

``along`` is positive exactly when the spacecraft lies on the anti-Sun side of
the Earth, because the spacecraft-to-Earth and spacecraft-to-Sun directions then
coincide. ``perpendicular`` is the distance from the Earth's shadow axis and the
depth behind the Earth centre is ``depth = along``.

The conical shadow radii at that depth are

    D  = |Sun|  (Earth-Sun distance)
    Ru(x) = Re - x (Rs - Re) / D      (umbra cone, converging to a point)
    Rp(x) = Re + x (Rs + Re) / D      (penumbra cone, diverging)

The umbra cone tapers linearly from R_e at the Earth centre to zero at the umbra
apex, which lies ``Re D / (Rs - Re)`` behind the Earth (about 1.4 million km at
the present solar distance). ``Ru`` is clamped at zero at and beyond the apex.

Regimes:
- **Umbra** - Sun fully occulted: ``perpendicular < Ru(depth)``.
- **Penumbra** - Sun partially occulted:
  ``Ru(depth) <= perpendicular < Rp(depth)``.
- **Sunlight** - no occultion.

Antumbra (the annular shadow beyond the umbra apex) is **not** modelled as a
distinct regime. The umbra cone closes at ``Re D / (Rs - Re)`` behind the Earth,
about 1.4 million km at the present solar distance, which is more than thirty
times geostationary radius. No Earth-orbiting spacecraft reaches it, so the
region is out of scope for this service. There the model clamps ``Ru`` at zero
and reports the region as penumbral rather than as an annular shadow; callers
relying on antumbra geometry must use a dedicated model.

Event boundaries are refined by bisection on the regime classifier, never taken
from the sampling grid, and the spacecraft position at intermediate epochs is
obtained by re-propagating through the same engine rather than interpolating
samples.

Limitations (documented, not corrected here):
- The Earth is modelled as a **sphere**; oblateness is not included.
- No atmospheric refraction or halo effect.
- No solar limb darkening.
- Antumbra geometry is not modelled (see above).
"""

from __future__ import annotations

import math

import astropy.units as u
from astropy.coordinates import GCRS, ITRS, get_sun
from astropy.time import Time, TimeDelta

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
EARTH_SPHERE_RADIUS_KM = 6378.137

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
    f"Solar disc radius uses the IAU nominal solar radius {SOLAR_RADIUS_KM:.0f} km.",
    "Conical shadow geometry: umbra radius Re - x*(Rs - Re)/D and penumbra "
    "radius Re + x*(Rs + Re)/D, with D the Earth-Sun distance and x the depth "
    "behind the Earth centre. The umbra therefore tapers to a point at the apex.",
    "Sun and Earth vectors share the analysis reference frame and epoch.",
    "Antumbra is not modelled: the umbra apex lies beyond 30x geostationary "
    "radius, so no Earth-orbiting spacecraft reaches the antumbral region.",
    "Umbra: Sun fully occulted. Penumbra: Sun partially occulted.",
)


class EclipseError(ValueError):
    """Raised when eclipse analysis cannot proceed."""

    pass


def cone_radii(depth_km: float, earth_sun_km: float) -> tuple[float, float]:
    """Umbral and penumbral cone radii at a depth behind the Earth centre.

    Args:
        depth_km: Distance behind the Earth centre along the shadow axis [km].
            Non-positive means the spacecraft is on the Sun-facing side.
        earth_sun_km: Earth-Sun distance [km].

    Returns:
        ``(umbra_radius_km, penumbra_radius_km)``. The umbra radius is clamped
        at zero at and beyond the umbra apex.
    """
    re = EARTH_SPHERE_RADIUS_KM
    rs = SOLAR_RADIUS_KM
    umbra = re - depth_km * (rs - re) / earth_sun_km
    penumbra = re + depth_km * (rs + re) / earth_sun_km
    return max(0.0, umbra), penumbra


def umbra_apex_km(earth_sun_km: float) -> float:
    """Distance behind the Earth centre at which the umbra cone converges."""
    re = EARTH_SPHERE_RADIUS_KM
    rs = SOLAR_RADIUS_KM
    return re * earth_sun_km / (rs - re)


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
        if source.frame == "GCRS":
            return gcrs_to_itrs(source).position
        return source.position

    def geometry(self, epoch: Time) -> dict[str, float | bool]:
        """Shadow geometry at an epoch.

        Returns a dict holding the Earth-Sun distance, the shadow-axis depth
        behind the Earth centre (negative on the Sun-facing side), the
        perpendicular distance from the shadow axis, the conical umbra and
        penumbra radii, and whether the spacecraft is on the shadow side.
        """
        position = self.position_at(epoch)
        target = GCRS(obstime=epoch) if self.frame == "GCRS" else ITRS(obstime=epoch)
        sun_frame = get_sun(epoch).transform_to(target)
        sun_km = tuple(sun_frame.cartesian.xyz.to_value(u.km))

        d_earth_sun = math.sqrt(sum(v * v for v in sun_km))
        if d_earth_sun <= 0.0:
            raise EclipseError("Earth-Sun distance is not positive.")

        to_sun = tuple(sun_km[i] - position[i] for i in range(3))
        d_sun = math.sqrt(sum(v * v for v in to_sun))
        if d_sun <= 0.0:
            raise EclipseError("Solar distance is not positive.")
        sun_unit = tuple(v / d_sun for v in to_sun)

        earth_to_sc = tuple(-position[i] for i in range(3))
        earth_to_sc_mag = math.sqrt(sum(v * v for v in earth_to_sc))
        along = sum(earth_to_sc[i] * sun_unit[i] for i in range(3))
        perpendicular = math.sqrt(max(earth_to_sc_mag**2 - along**2, 0.0))

        in_shadow = along > 0.0
        depth = along if in_shadow else 0.0
        umbra_radius, penumbra_radius = cone_radii(depth, d_earth_sun)

        return {
            "earth_sun_km": float(d_earth_sun),
            "sun_distance_km": float(d_sun),
            "depth_km": float(depth),
            "perpendicular_km": float(perpendicular),
            "umbra_radius_km": float(umbra_radius),
            "penumbra_radius_km": float(penumbra_radius),
            "in_shadow": bool(in_shadow),
        }

    def _geometry(self, epoch: Time) -> tuple[float, float, bool]:
        """Return ``(penumbra_radius, umbra_radius, in_shadow)``."""
        geom = self.geometry(epoch)
        return (
            float(geom["penumbra_radius_km"]),
            float(geom["umbra_radius_km"]),
            bool(geom["in_shadow"]),
        )

    def _penumbra_margin_km(self, epoch: Time) -> float:
        """Penumbra radius minus perpendicular distance [km]."""
        penumbra_radius, _umbra_radius, in_shadow = self._geometry(epoch)
        if not in_shadow:
            return -self.geometry(epoch)["perpendicular_km"]
        return penumbra_radius - self.geometry(epoch)["perpendicular_km"]

    def _umbra_margin_km(self, epoch: Time) -> float:
        """Umbral cone radius minus perpendicular distance [km]."""
        _penumbra_radius, umbra_radius, in_shadow = self._geometry(epoch)
        if not in_shadow:
            return -self.geometry(epoch)["perpendicular_km"]
        return umbra_radius - self.geometry(epoch)["perpendicular_km"]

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
        - the umbra margin (perpendicular distance minus the umbral cone radius),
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
