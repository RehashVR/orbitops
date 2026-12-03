"""Earth J2 oblateness force model.

Implements the second-degree zonal harmonic perturbation in an Earth-equatorial
frame (z along the Earth rotation axis) and returns the acceleration in GCRS.

The Cartesian J2 acceleration in an Earth-equatorial frame is

    a_J2 = (3/2) J2 * mu * Re**2 / r**5 *
           [ x*(5*z**2/r**2 - 1),
             y*(5*z**2/r**2 - 1),
             z*(5*z**2/r**2 - 3) ]

where r = |(x, y, z)| is the geocentric distance.

Frame handling
--------------
The J2 field is axisymmetric about the Earth rotation axis, so it is naturally
evaluated in an Earth-equatorial frame whose z-axis is the rotation axis
(ITRS satisfies this).  The spacecraft state is transformed GCRS -> ITRS, the
acceleration is computed in ITRS, and the resulting free vector is rotated back
into GCRS via the existing astropy transformation path (position + velocity
differential).  No precession, nutation or Earth-rotation equations are
implemented manually; astropy's IERS-backed transformations are used.
"""

from __future__ import annotations

from typing import Any

import astropy.coordinates as coord

from ..constants import (
    EARTH_MU_KM3_S2,
    EARTH_RADIUS_EQUATORIAL_KM,
)
from ..frames import FrameStateError, gcrs_to_itrs
from ..state import FramedState
from ..state_vectors import StateVector, state_vector_magnitude
from .force_models import ForceEvaluation

__all__ = ["J2", "j2_acceleration_itrs"]

METADATA: dict[str, object] = {
    "model": "j2",
    "description": "Second-degree zonal harmonic (J2) Earth oblateness.",
    "equation": "a = (3/2) J2 mu Re^2 / r^5 * [x(5z^2/r^2 - 1), ...]",
    "frame_evaluated": "ITRS (Earth-equatorial, z = rotation axis)",
    "frame_returned": "GCRS",
    "units": "km/s^2",
    "gravitational_parameter_km3_s2": EARTH_MU_KM3_S2,
    "equatorial_radius_km": EARTH_RADIUS_EQUATORIAL_KM,
    "j2": None,  # filled at construction
    "assumptions": (
        "Earth modelled as an oblate spheroid with only the J2 zonal harmonic.",
        "Higher-order zonal and tesseral harmonics are not included.",
        "The J2 field is evaluated in the Earth-equatorial frame at the epoch of the state.",
    ),
}


def j2_acceleration_itrs(
    position_itrs_km: tuple[float, float, float],
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    re_km: float = EARTH_RADIUS_EQUATORIAL_KM,
    j2: float = 1.08262668e-3,
) -> tuple[float, float, float]:
    """J2 acceleration in the Earth-equatorial (ITRS) frame [km/s^2].

    Args:
        position_itrs_km: Geocentric position in ITRS [km].
        mu_km3_s2: Earth gravitational parameter [km^3/s^2].
        re_km: Earth equatorial radius [km].
        j2: Dimensionless second-degree zonal harmonic coefficient.

    Returns:
        Acceleration vector in ITRS [km/s^2].

    Raises:
        ValueError: If the position is the origin.
    """
    x, y, z = position_itrs_km
    r = state_vector_magnitude(position_itrs_km)
    if r <= 0.0:
        raise ValueError("J2 acceleration is singular at the Earth centre.")
    r2 = r * r
    z2_over_r2 = (z * z) / r2
    factor = 1.5 * j2 * mu_km3_s2 * (re_km**2) / (r2 * r2 * r)  # / r^5
    ax = factor * x * (5.0 * z2_over_r2 - 1.0)
    ay = factor * y * (5.0 * z2_over_r2 - 1.0)
    az = factor * z * (5.0 * z2_over_r2 - 3.0)
    return (ax, ay, az)


def _rotate_vector_itrs_to_gcrs(
    epoch,
    vector_itrs: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate a free vector from ITRS to GCRS at the given epoch.

    The vector is attached as a velocity differential to the Earth centre
    (zero position), transformed ITRS -> GCRS, and the rotated differential
    is extracted.  This applies the frame rotation (Earth rotation angle and
    polar motion) without implementing any rotation mathematics manually.
    """
    from ..frames.transformations import _build, _extract

    zero_state = FramedState(
        state=StateVector(0.0, 0.0, 0.0, *vector_itrs),
        frame="ITRS",
        epoch=epoch,
        model="j2",
    )
    result = _build(zero_state, coord.ITRS)
    gcrs_result = result.transform_to(coord.GCRS(obstime=epoch))
    return _extract(gcrs_result, zero_state).velocity


class J2:
    """J2 oblateness force model returning GCRS acceleration [km/s^2].

    Metadata:
        model: "j2"
        j2: dimensionless J2 coefficient
        equatorial_radius_km: Earth equatorial radius [km]
    """

    name = "j2"
    metadata = dict(METADATA)

    def __init__(
        self,
        j2: float = 1.08262668e-3,
        mu_km3_s2: float = EARTH_MU_KM3_S2,
        re_km: float = EARTH_RADIUS_EQUATORIAL_KM,
    ) -> None:
        self.j2 = float(j2)
        self.mu_km3_s2 = float(mu_km3_s2)
        self.re_km = float(re_km)
        self.metadata = dict(METADATA)
        self.metadata["j2"] = self.j2
        self.metadata["gravitational_parameter_km3_s2"] = self.mu_km3_s2
        self.metadata["equatorial_radius_km"] = self.re_km

    def evaluate(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        del velocity_gcrs_km_s  # J2 depends on position only
        # Transform GCRS position into the Earth-equatorial ITRS frame.
        try:
            state_itrs = gcrs_to_itrs(
                FramedState(
                    state=StateVector(*position_gcrs_km, 0.0, 0.0, 0.0),
                    frame="GCRS",
                    epoch=epoch_utc,
                    model="j2",
                )
            )
        except FrameStateError as exc:
            raise FrameStateError(
                f"J2 requires a GCRS->ITRS frame transformation at "
                f"{getattr(epoch_utc, 'isot', epoch_utc)!r}: {exc}"
            ) from exc
        accel_itrs = j2_acceleration_itrs(state_itrs.position, self.mu_km3_s2, self.re_km, self.j2)
        # Rotate the acceleration free vector back into GCRS.
        return _rotate_vector_itrs_to_gcrs(epoch_utc, accel_itrs)

    def force_evaluation(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> ForceEvaluation:
        """Return the J2 contribution as a ForceEvaluation."""
        accel = self.evaluate(epoch_utc, position_gcrs_km, velocity_gcrs_km_s)
        magnitude = (accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]) ** 0.5
        return ForceEvaluation(
            model_name=self.name,
            acceleration_gcrs_km_s2=accel,
            magnitude_km_s2=magnitude,
            metadata=dict(self.metadata),
        )
