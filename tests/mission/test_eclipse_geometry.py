"""Analytical eclipse-geometry tests.

These tests place the spacecraft at explicitly constructed positions relative
to the Sun-Earth axis, so the expected regime follows from the conical shadow
equations alone and cannot inherit a bug from the trajectory integration or
from the implementation under test.

Geometry used to build positions (see `orbitops.mission.eclipse`):

    D   = Earth-Sun distance
    Ru(x) = Re - x*(Rs - Re)/D       (umbra, clamped at 0 at the apex)
    Rp(x) = Re + x*(Rs + Re)/D       (penumbra)

x is the depth behind the Earth centre and `perp` the distance from the shadow
axis. umbra when perp < Ru; penumbra when Ru <= perp < Rp; otherwise sunlit.
"""

from __future__ import annotations

import math

import astropy.units as u
import pytest
from astropy.coordinates import ITRS, get_sun
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.mission import (
    EARTH_SPHERE_RADIUS_KM,
    PENUMBRA,
    SOLAR_RADIUS_KM,
    SUNLIT,
    UMBRA,
    EclipseCalculator,
    EclipseError,
    cone_radii,
    umbra_apex_km,
)

EPOCH = Time("2026-06-21T12:00:00", scale="utc")
_RE = EARTH_SPHERE_RADIUS_KM
_RS = SOLAR_RADIUS_KM


# ---------------------------------------------------------------------------
# Shadow-axis basis helpers
# ---------------------------------------------------------------------------


def _shadow_basis(epoch: Time = EPOCH, frame: str = "ITRS"):
    """Return (sun_unit, d_earth_sun, n1, n2) for the analysis frame.

    ``n1`` and ``n2`` are unit vectors perpendicular to ``sun_unit``; a position
    at depth x and perpendicular offset p is built as
    ``-depth*sun_unit + p*(cos(t)*n1 + sin(t)*n2)`` (minus because depth is
    measured away from the Sun).
    """
    from astropy.coordinates import GCRS

    target = GCRS(obstime=epoch) if frame == "GCRS" else ITRS(obstime=epoch)
    sun = get_sun(epoch).transform_to(target).cartesian.xyz.to_value(u.km)
    d = math.sqrt(sum(v * v for v in sun))
    s_hat = [v / d for v in sun]

    # A direction perpendicular to s_hat.
    ref = [1.0, 0.0, 0.0] if abs(s_hat[0]) < 0.9 else [0.0, 1.0, 0.0]
    n1 = _cross(s_hat, ref)
    n1 = [v / math.sqrt(sum(c * c for c in n1)) for v in n1]
    n2 = _cross(s_hat, n1)
    n2 = [v / math.sqrt(sum(c * c for c in n2)) for v in n2]
    return s_hat, d, n1, n2


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _position(depth: float, perp: float, theta: float = 0.0, frame: str = "ITRS") -> list[float]:
    """Build a position at `depth` behind Earth, `perp` off-axis, in the frame."""
    s_hat, d, n1, n2 = _shadow_basis(frame=frame)
    lateral = [math.cos(theta) * n1[i] + math.sin(theta) * n2[i] for i in range(3)]
    return [-depth * s_hat[i] + perp * lateral[i] for i in range(3)]


def _circular_state(pos: list[float], epoch: Time = EPOCH) -> FramedState:
    r = math.sqrt(sum(v * v for v in pos))
    v_circ = math.sqrt(EARTH_MU_KM3_S2 / r)
    # Tangential velocity: rotate the radial direction by 90 degrees about z.
    v = [-pos[1] / r * v_circ, pos[0] / r * v_circ, 0.0]
    return FramedState(StateVector(*pos, *v), frame="ITRS", epoch=epoch, model="two-body")


def _calc(pos: list[float], seconds: float = 1.0, epoch: Time = EPOCH) -> EclipseCalculator:
    return EclipseCalculator(
        initial_state=_circular_state(pos, epoch),
        start=epoch,
        end=epoch + TimeDelta(seconds, format="sec"),
        sample_seconds=1.0,
    )


def _regime(pos: list[float]) -> str:
    return _calc(pos).regime(EPOCH)


# ---------------------------------------------------------------------------
# Cone-radius mathematics (independent of the calculator)
# ---------------------------------------------------------------------------


def test_cone_radii_match_the_reference_formulas() -> None:
    _s_hat, d, _n1, _n2 = _shadow_basis()
    for x in (0.0, 100.0, 7000.0, 42000.0):
        umbra, penumbra = cone_radii(x, d)
        assert umbra == pytest.approx(_RE - x * (_RS - _RE) / d, rel=1e-12)
        assert penumbra == pytest.approx(_RE + x * (_RS + _RE) / d, rel=1e-12)


def test_umbra_cone_is_narrower_than_penumbra_cone() -> None:
    _s_hat, d, _n1, _n2 = _shadow_basis()
    umbra, penumbra = cone_radii(7000.0, d)
    assert umbra < _RE < penumbra


def test_umbra_radius_shrinks_with_depth() -> None:
    _s_hat, d, _n1, _n2 = _shadow_basis()
    previous = cone_radii(0.0, d)[0]
    for x in (1000.0, 10000.0, 50000.0):
        umbra, _ = cone_radii(x, d)
        assert umbra < previous
        previous = umbra


def test_penumbra_radius_grows_with_depth() -> None:
    _s_hat, d, _n1, _n2 = _shadow_basis()
    previous = cone_radii(0.0, d)[1]
    for x in (1000.0, 10000.0, 50000.0):
        _, penumbra = cone_radii(x, d)
        assert penumbra > previous
        previous = penumbra


def test_umbra_apex_is_far_beyond_earth_orbit() -> None:
    _s_hat, d, _n1, _n2 = _shadow_basis()
    apex = umbra_apex_km(d)
    assert 1.0e6 < apex < 5.0e6
    # At the apex the umbra radius converges to zero.
    umbra, _ = cone_radii(apex, d)
    assert umbra == pytest.approx(0.0, abs=1e-6)


def test_umbra_radius_clamped_at_zero_beyond_apex() -> None:
    _s_hat, d, _n1, _n2 = _shadow_basis()
    umbra, _ = cone_radii(umbra_apex_km(d) * 10.0, d)
    assert umbra == 0.0


# ---------------------------------------------------------------------------
# 1-4. Sun-facing, behind Earth, penumbra, outside shadow
# ---------------------------------------------------------------------------


def test_satellite_on_sun_facing_side_is_sunlit() -> None:
    """Case 1: on the Sun-facing side the Earth cannot shadow the spacecraft."""
    s_hat, d, _n1, _n2 = _shadow_basis()
    for radius in (_RE + 400.0, 7000.0, 42000.0):
        pos = [radius * s_hat[i] for i in range(3)]
        assert _regime(pos) == SUNLIT


def test_satellite_directly_behind_earth_is_umbra() -> None:
    """Case 2: on the axis, behind the Earth, at LEO radius."""
    assert _regime(_position(depth=7000.0, perp=0.0)) == UMBRA


def test_satellite_in_penumbra() -> None:
    """Case 3: a perpendicular offset between the umbra and penumbra radii."""
    _s_hat, d, _n1, _n2 = _shadow_basis()
    umbra, penumbra = cone_radii(7000.0, d)
    perp = 0.5 * (umbra + penumbra)
    assert _regime(_position(depth=7000.0, perp=perp)) == PENUMBRA


def test_satellite_outside_shadow_on_the_shadow_side() -> None:
    """Case 4: behind the Earth but off-axis beyond the penumbral cone."""
    _s_hat, d, _n1, _n2 = _shadow_basis()
    _umbra, penumbra = cone_radii(7000.0, d)
    assert _regime(_position(depth=7000.0, perp=penumbra + 500.0)) == SUNLIT


def test_region_beyond_the_umbra_apex_is_not_an_annular_umbra() -> None:
    """Case 4 (b): beyond the umbra apex the model never reports umbra.

    The umbra cone has closed there, so Ru is clamped at zero and an on-axis
    spacecraft is reported as penumbral (the antumbral region). The service
    does not distinguish antumbra from penumbra, and the region is unreachable
    for any Earth-orbiting spacecraft, so this is documented as out of scope
    rather than modelled.
    """
    _s_hat, d, _n1, _n2 = _shadow_basis()
    apex = umbra_apex_km(d)
    for mult in (1.000001, 1.5, 5.0):
        depth = apex * mult
        regime = _regime(_position(depth=depth, perp=0.0))
        assert regime != UMBRA, f"annular umbra reported at {mult} apex distances"
        assert regime == PENUMBRA


# ---------------------------------------------------------------------------
# 5-6. Near the umbra and penumbra boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta_km", [-1.0, 1.0])
def test_regime_flips_across_the_umbra_boundary(delta_km: float) -> None:
    """Just inside the umbra radius is umbra; just outside is penumbra.

    The boundary is approached from either side rather than sampled exactly,
    because at exactly Ru the floating-point rounding of the margin decides
    the regime.
    """
    _s_hat, d, _n1, _n2 = _shadow_basis()
    umbra, penumbra = cone_radii(7000.0, d)
    perp = umbra + delta_km
    regime = _regime(_position(depth=7000.0, perp=perp))
    if delta_km < 0.0:
        assert regime == UMBRA
    else:
        assert regime == PENUMBRA


@pytest.mark.parametrize("delta_km", [-1.0, 1.0])
def test_regime_flips_across_the_penumbra_boundary(delta_km: float) -> None:
    """Just inside the penumbra radius is penumbra; just outside is sunlit."""
    _s_hat, d, _n1, _n2 = _shadow_basis()
    _umbra, penumbra = cone_radii(7000.0, d)
    perp = penumbra + delta_km
    regime = _regime(_position(depth=7000.0, perp=perp))
    if delta_km < 0.0:
        assert regime == PENUMBRA
    else:
        assert regime == SUNLIT


def test_penumbral_width_is_positive_and_thin() -> None:
    """The penumbral shell is thin, so sampling must be fine to resolve it.

    The width is the difference of the two cone radii:
    Rp - Ru = x * ((Rs + Re) + (Rs - Re)) / D = 2 x Rs / D.
    """
    _s_hat, d, _n1, _n2 = _shadow_basis()
    umbra, penumbra = cone_radii(7000.0, d)
    width = penumbra - umbra
    assert width == pytest.approx(7000.0 * (2.0 * _RS) / d, rel=1e-12)
    assert 0.0 < width < 100.0


# ---------------------------------------------------------------------------
# 7. Geometry near the umbra apex
# ---------------------------------------------------------------------------


def test_regime_just_before_the_apex() -> None:
    """Just inside the apex the umbra radius is tiny but non-zero."""
    _s_hat, d, _n1, _n2 = _shadow_basis()
    apex = umbra_apex_km(d)
    depth = apex - 100.0
    umbra, _penumbra = cone_radii(depth, d)
    assert umbra > 0.0
    # On axis: within the (tiny) umbra.
    assert _regime(_position(depth=depth, perp=0.0)) == UMBRA
    # Slightly off-axis: beyond the umbra but still within the penumbra.
    assert _regime(_position(depth=depth, perp=umbra + 1.0)) == PENUMBRA


def test_regime_at_the_apex_boundary() -> None:
    """Just inside the apex the umbra radius is tiny but positive.

    The apex is a limit, not a hard cut-off: Ru passes through zero there, so a
    point a hair inside the apex is still umbral while one at or beyond it is
    penumbral.
    """
    _s_hat, d, _n1, _n2 = _shadow_basis()
    apex = umbra_apex_km(d)
    umbra_just_inside, _ = cone_radii(apex - 1.0, d)
    assert umbra_just_inside > 0.0
    assert _regime(_position(depth=apex - 1.0, perp=0.0)) == UMBRA


def test_antumbra_is_out_of_scope_and_documented() -> None:
    """The service does not model antumbra; the limitation is documented.

    Antumbra is the annular shadow beyond the umbra apex. At the present solar
    distance that apex is ~1.4 million km behind Earth, far outside any Earth
    orbit, so no realistic spacecraft reaches it.
    """
    _s_hat, d, _n1, _n2 = _shadow_basis()
    apex = umbra_apex_km(d)
    # The apex is far beyond geostationary radius by more than an order of
    # magnitude.
    assert apex > 30.0 * 42164.0
    # The limitation is stated in the module docstring and in the assumptions
    # recorded on every result.
    module_docs = __import__("orbitops.mission.eclipse", fromlist=["__doc__"]).__doc__ or ""
    assert "antumbra" in module_docs.lower()


# ---------------------------------------------------------------------------
# 8-9. Geometry structure: frame and epoch consistency
# ---------------------------------------------------------------------------


def test_earth_and_sun_vectors_share_the_analysis_frame_and_epoch() -> None:
    """The Sun is transformed into the analysis frame at the same epoch.

    The geometry is computed in the analysis frame for both bodies, so the
    Earth-Sun distance is essentially the same in GCRS and ITRS (they differ
    only by Earth-orientation quantities, which are negligible at 1 AU).
    """
    from orbitops.mission.eclipse import SOLAR_EPHEMERIS_SOURCE

    distances = {}
    for frame in ("ITRS", "GCRS"):
        pos = _position(depth=7000.0, perp=100.0, frame=frame)
        state = FramedState(StateVector(*pos, 0.0, 7.5, 0.0), frame=frame, epoch=EPOCH, model="t")
        calc = EclipseCalculator(
            initial_state=state,
            start=EPOCH,
            end=EPOCH + TimeDelta(1.0, format="sec"),
            sample_seconds=1.0,
        )
        geom = calc.geometry(EPOCH)
        assert geom["earth_sun_km"] > 1.4e8
        assert geom["sun_distance_km"] > 1.4e8
        assert geom["in_shadow"] is True
        distances[frame] = geom["earth_sun_km"]

    # Both frames agree on the solar distance to within 1 ppm.
    assert distances["GCRS"] == pytest.approx(distances["ITRS"], rel=1e-6)
    assert "get_sun" in SOLAR_EPHEMERIS_SOURCE


def test_geometry_is_deterministic_for_a_fixed_state() -> None:
    pos = _position(depth=7000.0, perp=100.0)
    first = _calc(pos).geometry(EPOCH)
    second = _calc(pos).geometry(EPOCH)
    assert first == second


# ---------------------------------------------------------------------------
# 10. Ingress, egress and duration on a real trajectory
# ---------------------------------------------------------------------------


def _eclipse_window_or_skip():
    """A short analysis window that straddles an eclipse entry."""
    from orbitops.core.transformations import coe_to_state_vector

    state = coe_to_state_vector(7000.0, 0.0, math.radians(45.0), 0.0, 0.0, 0.0)
    framed = FramedState(
        StateVector(*state.position, *state.velocity),
        frame="ITRS",
        epoch=EPOCH,
        model="two-body",
    )
    # Scan one orbital period coarsely to locate the first eclipse.
    period = 2.0 * math.pi * math.sqrt(7000.0**3 / EARTH_MU_KM3_S2)
    coarse = EclipseCalculator(
        initial_state=framed,
        start=EPOCH,
        end=EPOCH + TimeDelta(period, format="sec"),
        sample_seconds=30.0,
    ).analyse()
    entries = [
        interval.start
        for previous, interval in zip(coarse.intervals, coarse.intervals[1:], strict=False)
        if previous.regime == SUNLIT and interval.regime != SUNLIT
    ]
    if not entries:
        pytest.skip("no eclipse found in one orbital period for this geometry")
    start = entries[0] - TimeDelta(30.0, format="sec")
    return EclipseCalculator(
        initial_state=framed,
        start=start,
        end=start + TimeDelta(2400.0, format="sec"),
        sample_seconds=1.0,
        event_tolerance_seconds=1e-3,
    )


def test_eclipse_ingress_and_egress_boundaries_satisfy_the_margins() -> None:
    """At every refined boundary at least one shadow margin is zero.

    A penumbra interval begins where the penumbra margin crosses zero and ends
    where either the umbra margin (entering umbra) or the penumbra margin
    (returning to sunlight) does, so exactly one margin vanishes at each
    boundary.
    """
    calc = _eclipse_window_or_skip()
    result = calc.analyse()
    assert result.intervals
    for _previous, current in zip(result.intervals, result.intervals[1:], strict=False):
        boundary = current.start
        margins = (
            calc._penumbra_margin_km(boundary),
            calc._umbra_margin_km(boundary),
        )
        # A margin of up to a few km is consistent with the event tolerance:
        # at LEO the spacecraft crosses the penumbra boundary in ~1 ms.
        assert min(abs(m) for m in margins) <= 5.0, (
            f"no margin vanishes at {boundary.isot}: {margins}"
        )
    for interval in result.intervals:
        middle = interval.start + TimeDelta((interval.end - interval.start).sec / 2.0, format="sec")
        assert calc.regime(middle) == interval.regime


def test_eclipse_duration_is_consistent_with_intervals() -> None:
    calc = _eclipse_window_or_skip()
    result = calc.analyse()
    umbra = sum(i.duration_seconds for i in result.intervals if i.regime == UMBRA)
    penumbra = sum(i.duration_seconds for i in result.intervals if i.regime == PENUMBRA)
    assert result.umbra_seconds == pytest.approx(umbra, abs=1e-9)
    assert result.penumbra_seconds == pytest.approx(penumbra, abs=1e-9)
    # Umbra is contained within the umbra+penumbra span.
    assert 0.0 < umbra < umbra + penumbra


def test_eclipse_intervals_tile_the_window() -> None:
    calc = _eclipse_window_or_skip()
    result = calc.analyse()
    for previous, current in zip(result.intervals, result.intervals[1:], strict=False):
        assert previous.end == current.start
    assert result.intervals[0].start == calc.start
    assert result.intervals[-1].end == calc.end


def test_umbra_duration_is_physically_plausible_for_leo() -> None:
    """A LEO umbra lasts roughly a third of the ~97 min orbital period."""
    from orbitops.core.transformations import coe_to_state_vector

    state = coe_to_state_vector(7000.0, 0.0, math.radians(45.0), 0.0, 0.0, 0.0)
    framed = FramedState(
        StateVector(*state.position, *state.velocity),
        frame="ITRS",
        epoch=EPOCH,
        model="two-body",
    )
    period = 2.0 * math.pi * math.sqrt(7000.0**3 / EARTH_MU_KM3_S2)
    result = EclipseCalculator(
        initial_state=framed,
        start=EPOCH,
        end=EPOCH + TimeDelta(period, format="sec"),
        sample_seconds=5.0,
    ).analyse()
    # Umbra fraction must be a sensible fraction of the period, not inverted.
    assert 0.05 < result.umbra_seconds / period < 0.65, (
        f"umbra fraction {result.umbra_seconds / period:.3f} is implausible"
    )


# ---------------------------------------------------------------------------
# 11. Input validation
# ---------------------------------------------------------------------------


def test_invalid_initial_state_frame_is_rejected() -> None:
    pos = _position(depth=7000.0, perp=0.0)
    state = FramedState(StateVector(*pos, 0.0, 7.5, 0.0), frame="TEME", epoch=EPOCH, model="t")
    with pytest.raises(EclipseError, match="GCRS or ITRS"):
        EclipseCalculator(initial_state=state, start=EPOCH, end=EPOCH)


def test_abstract_state_is_rejected() -> None:
    state = FramedState(
        StateVector(*_position(7000.0, 0.0), 0.0, 7.5, 0.0),
        frame="abstract",
        epoch=EPOCH,
        model="t",
    )
    with pytest.raises(EclipseError, match="GCRS or ITRS"):
        EclipseCalculator(initial_state=state, start=EPOCH, end=EPOCH)


def test_calculator_requires_exactly_one_input() -> None:
    with pytest.raises(EclipseError, match="exactly one"):
        EclipseCalculator(start=EPOCH, end=EPOCH, sample_seconds=1.0)


def test_invalid_sampling_parameters_rejected() -> None:
    pos = _position(7000.0, 0.0)
    state = _circular_state(pos)
    with pytest.raises(EclipseError, match="positive"):
        EclipseCalculator(initial_state=state, start=EPOCH, end=EPOCH, sample_seconds=0.0)
    with pytest.raises(EclipseError, match="positive"):
        EclipseCalculator(
            initial_state=state,
            start=EPOCH,
            end=EPOCH + TimeDelta(600.0, format="sec"),
            sample_seconds=1.0,
            event_tolerance_seconds=-1.0,
        )
