"""Reference-frame transformations (GCRS, TEME, ITRS) via astropy.

All transformations use the astropy transformation graph. Astropy provides
native implementations of TEME, GCRS and ITRS, so no custom precession,
nutation, Earth-rotation or polar-motion mathematics is implemented here.

Frame definitions (never assumed interchangeable):
- TEME: True Equator Mean Equinox of date. The frame produced by SGP4.
- GCRS: Geocentric Celestial Reference System.
- ITRS: International Terrestrial Reference System (Earth-fixed).

Engineering requirements honoured here:
- Every transformation uses the epoch carried by the input ``FramedState``.
- Both position and velocity are transformed via Cartesian differentials.
- Earth rotation and Earth-orientation parameters are handled by astropy's
  IERS-backed transformations; missing or out-of-range data raises
  ``FrameStateError`` rather than being silently ignored.

Unit convention (project-wide, ADR-007):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Angles: radians (rad)
"""

from __future__ import annotations

import astropy.units as u
from astropy.coordinates import (
    GCRS,
    ITRS,
    TEME,
    CartesianDifferential,
    CartesianRepresentation,
)
from astropy.utils.iers import IERSRangeError

from ..state import FramedState
from ..state_vectors import StateVector
from ..time.time_systems import iers_status

__all__ = [
    "FrameStateError",
    "gcrs_to_itrs",
    "itrs_to_gcrs",
    "teme_to_gcrs",
    "gcrs_to_teme",
    "teme_to_itrs",
    "itrs_to_teme",
]

_FRAMES = {"GCRS": GCRS, "TEME": TEME, "ITRS": ITRS}


class FrameStateError(ValueError):
    """Raised when a frame transformation cannot be performed."""

    pass


def _require_frame(state: FramedState, frame: str) -> None:
    if state.frame != frame:
        raise FrameStateError(
            f"State is in frame '{state.frame}', expected '{frame}'. "
            f"Transform the state to '{frame}' first using the frames API."
        )


def _build(state: FramedState, frame_cls: type) -> object:
    """Build an astropy frame object with position and velocity data."""
    rep = CartesianRepresentation(state.position, unit=u.km)
    diff = CartesianDifferential(state.velocity, unit=u.km / u.s)
    return frame_cls(rep.with_differentials(diff), obstime=state.epoch)


def _extract(result: object, source: FramedState) -> FramedState:
    """Extract a FramedState from an astropy transform result.

    The propagation model and provenance carried by the input are preserved:
    changing the coordinate frame must never silently relabel the dynamical
    model that produced the state.
    """
    cart = result.cartesian
    diff = cart.differentials["s"]
    state = StateVector(
        x=float(cart.x.value),
        y=float(cart.y.value),
        z=float(cart.z.value),
        vx=float(diff.d_x.value),
        vy=float(diff.d_y.value),
        vz=float(diff.d_z.value),
    )
    return FramedState(
        state=state,
        frame="GCRS",
        epoch=source.epoch,
        model=source.model,
        provenance=source.provenance,
    )


def _transform(state: FramedState, source: str, target: str) -> FramedState:
    """Transform a state between two supported frames via astropy."""
    _require_frame(state, source)
    source_cls = _FRAMES[source]
    target_cls = _FRAMES[target]
    try:
        result = _build(state, source_cls).transform_to(target_cls(obstime=state.epoch))
    except IERSRangeError as exc:
        raise FrameStateError(
            f"{source} -> {target} transformation failed: the epoch "
            f"{state.epoch.isot} is outside the available IERS "
            f"Earth-orientation data range. {iers_status()}"
        ) from exc
    except Exception as exc:
        raise FrameStateError(f"{source} -> {target} transformation failed: {exc}") from exc
    framed = _extract(result, state)
    return framed.with_frame(target)


def gcrs_to_itrs(state: FramedState) -> FramedState:
    """Transform a state from GCRS to ITRS (position and velocity)."""
    return _transform(state, "GCRS", "ITRS")


def itrs_to_gcrs(state: FramedState) -> FramedState:
    """Transform a state from ITRS to GCRS (position and velocity)."""
    return _transform(state, "ITRS", "GCRS")


def teme_to_gcrs(state: FramedState) -> FramedState:
    """Transform a state from TEME to GCRS (position and velocity).

    Uses the native astropy TEME <-> GCRS transformation path. TEME and GCRS
    are never treated as interchangeable frames.
    """
    return _transform(state, "TEME", "GCRS")


def gcrs_to_teme(state: FramedState) -> FramedState:
    """Transform a state from GCRS to TEME (position and velocity)."""
    return _transform(state, "GCRS", "TEME")


def teme_to_itrs(state: FramedState) -> FramedState:
    """Transform a state from TEME to ITRS (position and velocity)."""
    return _transform(state, "TEME", "ITRS")


def itrs_to_teme(state: FramedState) -> FramedState:
    """Transform a state from ITRS to TEME (position and velocity)."""
    return _transform(state, "ITRS", "TEME")
