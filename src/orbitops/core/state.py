"""Framed state representation with reference-frame and epoch metadata.

Phase 2 introduces a small amount of state metadata so that different
propagation models cannot accidentally exchange incompatible states without
explicit frame and model information.

The existing Phase 1A ``StateVector`` and ``OrbitalElements`` classes are
preserved unchanged. ``FramedState`` is a thin wrapper that pairs a Cartesian
state with the metadata required to interpret it safely:

- reference frame (e.g. "abstract", "TEME", "GCRS", "ITRS")
- epoch (astropy ``Time``)
- propagation model and provenance

Unit convention (project-wide, ADR-007):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Time: seconds (s)
- Gravitational parameter: kilometres cubed per second squared (km^3/s^2)
- Angles: radians (rad)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from astropy.time import Time

from .state_vectors import StateVector

# Frames recognized by the OrbitOps core. Phase 1A states use "abstract";
# Phase 1B frame transitions bind states to "TEME", "GCRS", or "ITRS".
_VALID_FRAMES = ("abstract", "TEME", "GCRS", "ITRS")

__all__ = ["FramedState", "VALID_FRAMES"]


def _validate_frame(frame: str) -> str:
    if frame not in _VALID_FRAMES:
        raise ValueError(
            f"Unknown reference frame '{frame}'. "
            f"Valid frames: {', '.join(_VALID_FRAMES)}."
        )
    return frame


@dataclass(frozen=True)
class FramedState:
    """A Cartesian state with explicit reference-frame and epoch metadata.

    Attributes:
        state: Underlying Cartesian state vector (position [km],
            velocity [km/s]).
        frame: Reference-frame identifier. One of "abstract", "TEME",
            "GCRS", "ITRS".
        epoch: Epoch of the state as an astropy ``Time``.
        model: Propagation model that produced the state, e.g.
            "two-body", "sgp4", or "conversion". Used to prevent silent
            mixing of states from incompatible propagation models.
        provenance: Optional human-readable description of how the state
            was produced (e.g. "COE->Cartesian conversion", "TLE epoch
            2026-01-01").
    """

    state: StateVector
    frame: str
    epoch: Time
    model: str = "conversion"
    provenance: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame", _validate_frame(self.frame))
        if not isinstance(self.epoch, Time):
            raise TypeError("epoch must be an astropy.time.Time instance.")

    @property
    def position(self) -> tuple[float, float, float]:
        return self.state.position

    @property
    def velocity(self) -> tuple[float, float, float]:
        return self.state.velocity

    @property
    def x(self) -> float:
        return self.state.x

    @property
    def y(self) -> float:
        return self.state.y

    @property
    def z(self) -> float:
        return self.state.z

    @property
    def vx(self) -> float:
        return self.state.vx

    @property
    def vy(self) -> float:
        return self.state.vy

    @property
    def vz(self) -> float:
        return self.state.vz

    def r_magnitude(self) -> float:
        """Position magnitude [km]."""
        from .state_vectors import state_vector_magnitude

        return state_vector_magnitude(self.position)

    def v_magnitude(self) -> float:
        """Velocity magnitude [km/s]."""
        from .state_vectors import state_vector_magnitude

        return state_vector_magnitude(self.velocity)

    def to_state_vector(self) -> StateVector:
        """Return the underlying plain ``StateVector`` (frame metadata lost)."""
        return self.state

    def with_frame(self, frame: str) -> "FramedState":
        """Return a copy re-labelled with a new reference frame.

        This does *not* transform the coordinates; it only updates the
        frame label. Use frame transformations (``orbitops.core.frames``)
        to convert coordinates between frames.
        """
        return FramedState(
            state=self.state,
            frame=frame,
            epoch=self.epoch,
            model=self.model,
            provenance=self.provenance,
        )

    def __repr__(self) -> str:
        return (
            f"FramedState(frame={self.frame!r}, "
            f"epoch={self.epoch.isot}, "
            f"model={self.model!r})"
        )


VALID_FRAMES: tuple[str, ...] = _VALID_FRAMES
