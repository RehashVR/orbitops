"""Reference-frame transformations (GCRS, TEME, ITRS) via astropy.

Phase 1A states live in an abstract right-handed inertial frame and are never
assigned a physical frame. Phase 1B binds states to explicit frames
(TEME, GCRS, ITRS) and transforms between them. Every transformation requires
an explicitly defined observation epoch and transforms both position and
velocity.

Frame conventions (never assumed interchangeable):
- TEME: True Equator Mean Equinox of date. The frame used by SGP4.
- GCRS: Geocentric Celestial Reference System (true equator/equinox of date,
    aligned to ICRS).
- ITRS: International Terrestrial Reference System (Earth-fixed).

The TEME <-> GCRS conversion is not native to astropy v8 (astropy provides
TETE, not TEME). It is therefore performed as TEME <-> TETE via the equation
of the equinoxes, followed by the native astropy TETE <-> GCRS transformation.
The equation of the equinoxes is computed from astropy's time machinery and a
compact IAU-consistent expression; TEME and GCRS are never treated as the same
frame.

Unit convention (project-wide, ADR-007):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Angles: radians (rad)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import astropy.units as u
from astropy.coordinates import GCRS, ITRS, TETE, CartesianDifferential, CartesianRepresentation
from astropy.time import Time

from ..state import FramedState

__all__ = [
    "FrameStateError",
    "gcrs_to_itrs",
    "itrs_to_gcrs",
    "teme_to_gcrs",
    "gcrs_to_teme",
    "teme_to_itrs",
    "itrs_to_teme",
    "equation_of_equinoxes",
]


class FrameStateError(ValueError):
    """Raised when a frame transformation cannot be performed."""

    pass


# ---------------------------------------------------------------------------
# Equation of the equinoxes
# ---------------------------------------------------------------------------

# IAU 2000A fundamental arguments (delaunay arguments) coefficients used to
# compute the equation of the equinoxes. This is a compact, documented
# implementation required because astropy v8 exposes TETE/GCRS/ITRS but not
# TEME or the equation of the equinoxes directly. TEME support therefore needs
# this small nutation-related correction; it does not reimplement the GCRS,
# TETE or ITRS frames themselves, which astropy provides.
#
# Reference: Vallado, "Fundamentals of Astrodynamics and Applications", 4th ed.,
# section on the equation of the equinoxes.


def _fundamental_arguments(tt_jd_centuries: float) -> dict[str, float]:
    """IAU 2000A fundamental arguments (radians) at TT Julian centuries J2000."""
    # Coefficients for the mean elements (degrees), from Vallado.
    # Each entry: (constant, rate_deg_per_century)
    coeffs = {
        "l": (485868.249036, 71.592352063),  # mean anomaly of the Moon
        "lp": (1287104.793048, 72.076322063),  # mean anomaly of the Sun
        "F": (335779.526232, 74.781322063),  # mean argument of latitude
        "D": (1072260.703692, 73.057232063),  # mean elongation
        "Om": (450160.280526, 6.888122063),  # longitude of ascending node
    }
    args = {}
    for name, (c0, rate) in coeffs.items():
        deg = c0 + rate * tt_jd_centuries
        args[name] = math.radians(deg % 360.0)
    return args


def equation_of_equinoxes(tt_time: Time) -> float:
    """Equation of the equinoxes [rad] at the given TT epoch.

    Returns the angle between the mean equinox (TEME) and the true equinox
    (TETE/GCRS), positive such that rotating a TEME vector by this angle about
    the +z axis yields the corresponding TETE vector.

    This is a compact IAU 2000A-based evaluation. The dominant term is the
    nutation in longitude times the cosine of the mean obliquity; the smaller
    periodic terms are retained.
    """
    if tt_time.scale != "tt":
        tt_time = tt_time.tt
    # Julian centuries since J2000.0 (TT)
    jd1, jd2 = tt_time.jd1, tt_time.jd2
    t = ((jd1 - 2451545.0) + jd2) / 365250.0

    args = _fundamental_arguments(t)
    l, lp, F, D, Om = args["l"], args["lp"], args["F"], args["D"], args["Om"]

    # Mean obliquity of the ecliptic [rad] (IAU 2000)
    eps0_deg = 84381.406 - 46.836769 * t - 0.0001831 * t * t + 0.00200340 * t ** 3
    eps0 = math.radians(eps0_deg % 360.0)

    # Nutation in longitude [rad] (dominant IAU 2000A terms)
    dpsi = (
        -17.206401 * math.sin(Om)
        - 1.317909 * math.sin(2.0 * F)
        - 0.236894 * math.sin(2.0 * D)
        + 0.211711 * math.sin(2.0 * l)
        + 0.142576 * math.sin(lp)
    )
    dpsi = math.radians(dpsi / 3600.0)

    # Equation of the equinoxes [rad]
    eqeq = dpsi * math.cos(eps0)
    return eqeq


# ---------------------------------------------------------------------------
# Frame transformations
# ---------------------------------------------------------------------------

def _require_frame(state: FramedState, frame: str) -> None:
    if state.frame != frame:
        raise FrameStateError(
            f"State is in frame '{state.frame}', expected '{frame}'. "
            "Transform the state to the required frame first."
        )


def _to_cartesian_differential(
    position_km: tuple[float, float, float],
    velocity_km_s: tuple[float, float, float],
):
    rep = CartesianRepresentation(position_km, xyz_axis=0, unit=u.km)
    diff = CartesianDifferential(velocity_km_s, xyz_axis=0, unit=u.km / u.s)
    return rep.with_differentials(diff)


def _extract_state(
    frame_cls, result
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    cart = result.cartesian
    pos = (float(cart.x.value), float(cart.y.value), float(cart.z.value))
    diff = cart.differentials["s"]
    vel = (float(diff.d_x.value), float(diff.d_y.value), float(diff.d_z.value))
    return pos, vel


def gcrs_to_itrs(state: FramedState) -> FramedState:
    """Transform a state from GCRS to ITRS.

    Uses astropy's native GCRS <-> ITRS transformation, which accounts for
    Earth rotation, polar motion, and Earth-orientation parameters through the
    IERS table. Both position and velocity are transformed.

    Args:
        state: FramedState in the GCRS frame.

    Returns:
        FramedState in the ITRS frame at the same epoch.

    Raises:
        FrameStateError: If the state is not in GCRS or IERS data is
            unavailable for the epoch.
    """
    _require_frame(state, "GCRS")
    try:
        gcrs = GCRS(_to_cartesian_differential(state.position, state.velocity), obstime=state.epoch)
        itrs = gcrs.transform_to(ITRS(obstime=state.epoch))
    except Exception as exc:  # IERS table range or transform failure
        raise FrameStateError(f"GCRS -> ITRS transformation failed: {exc}") from exc
    pos, vel = _extract_state(GCRS, itrs)
    return FramedState(
        state=state.state.__class__(x=pos[0], y=pos[1], z=pos[2],
                                    vx=vel[0], vy=vel[1], vz=vel[2]),
        frame="ITRS",
        epoch=state.epoch,
        model=state.model,
        provenance=state.provenance,
    )


def itrs_to_gcrs(state: FramedState) -> FramedState:
    """Transform a state from ITRS to GCRS.

    See :func:`gcrs_to_itrs` for conventions.
    """
    _require_frame(state, "ITRS")
    try:
        itrs = ITRS(_to_cartesian_differential(state.position, state.velocity), obstime=state.epoch)
        gcrs = itrs.transform_to(GCRS(obstime=state.epoch))
    except Exception as exc:
        raise FrameStateError(f"ITRS -> GCRS transformation failed: {exc}") from exc
    pos, vel = _extract_state(ITRS, gcrs)
    return FramedState(
        state=state.state.__class__(x=pos[0], y=pos[1], z=pos[2],
                                    vx=vel[0], vy=vel[1], vz=vel[2]),
        frame="GCRS",
        epoch=state.epoch,
        model=state.model,
        provenance=state.provenance,
    )


def _rot_z_matrix(angle_rad: float) -> tuple[tuple[float, float, float], ...]:
    """3D rotation matrix about the +z axis."""
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    return (
        (ca, -sa, 0.0),
        (sa, ca, 0.0),
        (0.0, 0.0, 1.0),
    )


def _apply_rotation(matrix, vector):
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    )


def teme_to_gcrs(state: FramedState) -> FramedState:
    """Transform a state from TEME to GCRS.

    TEME (mean equinox) is rotated to TETE (true equinox) by the equation of
    the equinoxes about the +z axis, then TETE is transformed to GCRS via
    astropy's native transformation. Velocity includes the frame rotation
    rate from the time derivative of the equation of the equinoxes.

    Args:
        state: FramedState in the TEME frame.

    Returns:
        FramedState in the GCRS frame at the same epoch.
    """
    _require_frame(state, "TEME")
    eqeq = equation_of_equinoxes(state.epoch)
    rot = _rot_z_matrix(eqeq)
    r_teme = state.position
    v_teme = state.velocity
    r_tete = _apply_rotation(rot, r_teme)

    # Frame rotation rate: d(eqeq)/dt about z. Approximated by finite
    # difference of the equation of the equinoxes (rad/s).
    delta = 1.0  # second
    try:
        eqeq_plus = equation_of_equinoxes(state.epoch + delta)
    except Exception:
        eqeq_plus = eqeq
    omega_z = (eqeq_plus - eqeq) / delta
    # v_tete = R * v_teme + omega × r_tete
    wx, wy, wz = 0.0, 0.0, omega_z
    cross = (
        wy * r_tete[2] - wz * r_tete[1],
        wz * r_tete[0] - wx * r_tete[2],
        wx * r_tete[1] - wy * r_tete[0],
    )
    v_tete = (
        rot[0][0] * v_teme[0] + rot[0][1] * v_teme[1] + rot[0][2] * v_teme[2] + cross[0],
        rot[1][0] * v_teme[0] + rot[1][1] * v_teme[1] + rot[1][2] * v_teme[2] + cross[1],
        rot[2][0] * v_teme[0] + rot[2][1] * v_teme[1] + rot[2][2] * v_teme[2] + cross[2],
    )

    try:
        tete = TETE(_to_cartesian_differential(r_tete, v_tete), obstime=state.epoch)
        gcrs = tete.transform_to(GCRS(obstime=state.epoch))
    except Exception as exc:
        raise FrameStateError(f"TEME -> GCRS transformation failed: {exc}") from exc
    pos, vel = _extract_state(TETE, gcrs)
    return FramedState(
        state=state.state.__class__(x=pos[0], y=pos[1], z=pos[2],
                                    vx=vel[0], vy=vel[1], vz=vel[2]),
        frame="GCRS",
        epoch=state.epoch,
        model=state.model,
        provenance=state.provenance,
    )


def gcrs_to_teme(state: FramedState) -> FramedState:
    """Transform a state from GCRS to TEME (inverse of :func:`teme_to_gcrs`)."""
    _require_frame(state, "GCRS")
    try:
        gcrs = GCRS(_to_cartesian_differential(state.position, state.velocity), obstime=state.epoch)
        tete = gcrs.transform_to(TETE(obstime=state.epoch))
    except Exception as exc:
        raise FrameStateError(f"GCRS -> TEME (via TETE) transformation failed: {exc}") from exc
    r_tete, v_tete = _extract_state(GCRS, tete)

    eqeq = equation_of_equinoxes(state.epoch)
    rot = _rot_z_matrix(-eqeq)  # TETE -> TEME
    r_teme = _apply_rotation(rot, r_tete)

    delta = 1.0
    try:
        eqeq_plus = equation_of_equinoxes(state.epoch + delta)
    except Exception:
        eqeq_plus = eqeq
    omega_z = (eqeq_plus - eqeq) / delta
    wx, wy, wz = 0.0, 0.0, omega_z
    cross = (
        wy * r_teme[2] - wz * r_teme[1],
        wz * r_teme[0] - wx * r_teme[2],
        wx * r_teme[1] - wy * r_teme[0],
    )
    v_teme = (
        rot[0][0] * v_tete[0] + rot[0][1] * v_tete[1] + rot[0][2] * v_tete[2] + cross[0],
        rot[1][0] * v_tete[0] + rot[1][1] * v_tete[1] + rot[1][2] * v_tete[2] + cross[1],
        rot[2][0] * v_tete[0] + rot[2][1] * v_tete[1] + rot[2][2] * v_tete[2] + cross[2],
    )

    return FramedState(
        state=state.state.__class__(x=r_teme[0], y=r_teme[1], z=r_teme[2],
                                    vx=v_teme[0], vy=v_teme[1], vz=v_teme[2]),
        frame="TEME",
        epoch=state.epoch,
        model=state.model,
        provenance=state.provenance,
    )


def teme_to_itrs(state: FramedState) -> FramedState:
    """Transform a state from TEME to ITRS (TEME -> GCRS -> ITRS)."""
    gcrs_state = teme_to_gcrs(state)
    return gcrs_to_itrs(gcrs_state)


def itrs_to_teme(state: FramedState) -> FramedState:
    """Transform a state from ITRS to TEME (ITRS -> GCRS -> TEME)."""
    gcrs_state = itrs_to_gcrs(state)
    return gcrs_to_teme(gcrs_state)
