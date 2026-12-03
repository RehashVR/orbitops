"""Local orbital (RTN) frame transformations.

Defines the Radial-Transverse-Normal (RTN) frame, a right-handed orthonormal
orbital frame built from the spacecraft state immediately before a maneuver:

    R = r / |r|                              (radial, along the position vector)
    N = h / |h|                              (normal, along angular momentum)
    T = N x R                                (transverse, completes the right hand)

where **r** is the pre-maneuver position and **h = r x v** is the specific
angular momentum.  The RTN axes form a documented right-handed orthonormal
basis; this is *not* the ambiguous LVLH convention, whose axis ordering and
signs vary across references.

The transformation between RTN delta-v components and GCRS delta-v vectors
uses the pre-maneuver spacecraft state:

    delta_v_GCRS = Q_RTN->GCRS @ delta_v_RTN
    delta_v_RTN  = Q_GCRS->RTN @ delta_v_GCRS = Q_RTN->GCRS.T @ delta_v_GCRS

where Q_RTN->GCRS has the RTN basis vectors as its columns expressed in GCRS.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.state_vectors import cross_product, state_vector_magnitude

__all__ = [
    "RtnFrame",
    "build_rtn_frame",
    "rtn_to_gcrs_delta_v",
    "gcrs_to_rtn_delta_v",
]

# Threshold below which the specific angular momentum is considered too small
# to define a well-conditioned RTN frame (near-degenerate / rectilinear orbit).
_H_MIN_MAG_KM2_S = 1e-6


@dataclass(frozen=True)
class RtnFrame:
    """Right-handed Radial-Transverse-Normal (RTN) orbital frame.

    Attributes:
        radial: Unit R vector in GCRS [dimensionless].
        transverse: Unit T vector in GCRS [dimensionless].
        normal: Unit N vector in GCRS [dimensionless].
        rotation_gcrs_to_rtn: 3x3 matrix mapping a GCRS vector into RTN
            components (rows are the R, T, N basis vectors expressed in GCRS).
        rotation_rtn_to_gcrs: 3x3 matrix mapping RTN components into a GCRS
            vector (columns are the R, T, N basis vectors expressed in GCRS).
    """

    radial: tuple[float, float, float]
    transverse: tuple[float, float, float]
    normal: tuple[float, float, float]
    rotation_gcrs_to_rtn: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    rotation_rtn_to_gcrs: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]


def _outer_product_columns(
    r: tuple[float, float, float],
    t: tuple[float, float, float],
    n: tuple[float, float, float],
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """3x3 matrix with columns r, t, n (maps RTN components -> GCRS vector)."""
    return (
        (r[0], t[0], n[0]),
        (r[1], t[1], n[1]),
        (r[2], t[2], n[2]),
    )


def _transpose(matrix) -> tuple[tuple[float, float, float], ...]:
    return (
        (matrix[0][0], matrix[1][0], matrix[2][0]),
        (matrix[0][1], matrix[1][1], matrix[2][1]),
        (matrix[0][2], matrix[1][2], matrix[2][2]),
    )


def _matrix_times_vector(
    matrix: tuple[tuple[float, float, float], ...],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    )


def build_rtn_frame(
    position_gcrs_km: tuple[float, float, float],
    velocity_gcrs_km_s: tuple[float, float, float],
) -> RtnFrame:
    """Build the RTN frame from a pre-maneuver spacecraft state.

    Args:
        position_gcrs_km: Pre-maneuver position in GCRS [km].
        velocity_gcrs_km_s: Pre-maneuver velocity in GCRS [km/s].

    Returns:
        The right-handed RTN frame with the associated rotation matrices.

    Raises:
        ValueError: If the position is the origin, the velocity is zero, or
            the specific angular momentum is too small to define a
            non-degenerate RTN frame.
    """
    r_mag = state_vector_magnitude(position_gcrs_km)
    if r_mag <= 0.0:
        raise ValueError("RTN frame requires a non-zero position vector.")
    v_mag = state_vector_magnitude(velocity_gcrs_km_s)
    if v_mag <= 0.0:
        raise ValueError("RTN frame requires a non-zero velocity vector.")

    r_hat = (position_gcrs_km[0] / r_mag, position_gcrs_km[1] / r_mag, position_gcrs_km[2] / r_mag)

    h_vec = cross_product(position_gcrs_km, velocity_gcrs_km_s)
    h_mag = state_vector_magnitude(h_vec)
    if h_mag <= _H_MIN_MAG_KM2_S:
        raise ValueError(
            f"specific angular momentum magnitude {h_mag:.3e} km^2/s is too "
            "small to define a well-conditioned RTN frame (near-degenerate or "
            "rectilinear orbit)."
        )
    n_hat = (h_vec[0] / h_mag, h_vec[1] / h_mag, h_vec[2] / h_mag)

    # T = N x R completes the right-handed orthonormal basis.
    t_hat = cross_product(n_hat, r_hat)
    t_mag = state_vector_magnitude(t_hat)
    if t_mag <= 0.0:
        raise ValueError("failed to construct a non-degenerate RTN transverse axis.")
    t_hat = (t_hat[0] / t_mag, t_hat[1] / t_mag, t_hat[2] / t_mag)

    # Re-normalise N = R x T to remove any residual non-orthogonality, keeping
    # the frame exactly right-handed and orthonormal.
    n_hat = cross_product(r_hat, t_hat)
    n_mag = state_vector_magnitude(n_hat)
    n_hat = (n_hat[0] / n_mag, n_hat[1] / n_mag, n_hat[2] / n_mag)

    rotation_rtn_to_gcrs = _outer_product_columns(r_hat, t_hat, n_hat)
    rotation_gcrs_to_rtn = _transpose(rotation_rtn_to_gcrs)

    return RtnFrame(
        radial=r_hat,
        transverse=t_hat,
        normal=n_hat,
        rotation_gcrs_to_rtn=rotation_gcrs_to_rtn,
        rotation_rtn_to_gcrs=rotation_rtn_to_gcrs,
    )


def rtn_to_gcrs_delta_v(
    frame: RtnFrame,
    delta_v_rtn_km_s: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Convert an RTN delta-v to a GCRS delta-v vector.

    Args:
        frame: RTN frame built from the pre-maneuver state.
        delta_v_rtn_km_s: Delta-v in RTN components (radial, transverse,
            normal) [km/s].

    Returns:
        Delta-v vector in GCRS [km/s].
    """
    return _matrix_times_vector(frame.rotation_rtn_to_gcrs, delta_v_rtn_km_s)


def gcrs_to_rtn_delta_v(
    frame: RtnFrame,
    delta_v_gcrs_km_s: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Convert a GCRS delta-v vector into RTN components.

    Args:
        frame: RTN frame built from the pre-maneuver state.
        delta_v_gcrs_km_s: Delta-v vector in GCRS [km/s].

    Returns:
        Delta-v in RTN components (radial, transverse, normal) [km/s].
    """
    return _matrix_times_vector(frame.rotation_gcrs_to_rtn, delta_v_gcrs_km_s)
