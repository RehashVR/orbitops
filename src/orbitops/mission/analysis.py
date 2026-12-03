"""Shared analysis input preparation for the Mission Analysis Services layer.

All mission-analysis services take an explicitly defined input supported by one
of two paths:

1. A validated :class:`~orbitops.core.propagation.sgp4.TLE`, propagated with SGP4
   (TEME output), then transformed to the requested analysis frame.
2. A :class:`~orbitops.core.state.FramedState`, propagated with the
   universal-variable two-body propagator, preserving the input frame, then
   transformed if required.

An **abstract** Phase 1A inertial state is never silently interpreted as GCRS or
TEME: it must be explicitly labelled with a real frame before any
ground-referenced analysis can proceed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from astropy.time import Time, TimeDelta

from ..core.propagation import propagate_two_body, sgp4_propagate
from ..core.propagation.sgp4 import TLE
from ..core.state import FramedState
from ..core.state_vectors import StateVector
from ..core.time.time_systems import eop_quality

__all__ = [
    "AnalysisInput",
    "AnalysisInputError",
    "prepare_tle_analysis",
    "prepare_state_analysis",
    "propagate_samples",
    "to_itrs",
    "samples_to_itrs",
    "bisect_root",
    "RootFindError",
]


class RootFindError(RuntimeError):
    """Raised when a bisection root find fails to converge."""

    pass


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def bisect_root(
    function,
    earlier: Time,
    later: Time,
    tolerance_seconds: float,
    max_iterations: int = 100,
) -> Time:
    """Find a root of ``function`` in [earlier, later] by bisection.

    The bracketing test uses the *signed* change including exact zeros, so a
    root sitting exactly on a bracket endpoint (for example a node crossing at
    the analysis start) is found rather than silently converged toward the
    wrong end.

    Args:
        function: Scalar function of a ``Time`` returning a float.
        earlier: Left bracket endpoint.
        later: Right bracket endpoint; must be later than ``earlier``.
        tolerance_seconds: Convergence tolerance on the bracket width.
        max_iterations: Maximum bisection steps before failing.

    Returns:
        The epoch at which ``function`` changes sign, to the tolerance.

    Raises:
        RootFindError: If the bracket does not contain a sign change or the
            tolerance is not reached within ``max_iterations``.
    """
    if (later - earlier).sec <= 0.0:
        raise RootFindError(f"invalid bracket: {earlier.isot} is not before {later.isot}")
    f_earlier = function(earlier)
    if f_earlier == 0.0:
        return earlier
    f_later = function(later)
    if f_later == 0.0:
        return later
    if _sign(f_earlier) * _sign(f_later) > 0:
        raise RootFindError(
            f"no sign change in [{earlier.isot}, {later.isot}]: "
            f"f = {f_earlier:.6e} and {f_later:.6e}"
        )

    for _ in range(max_iterations):
        if (later - earlier).sec <= tolerance_seconds:
            return earlier + TimeDelta((later - earlier).sec / 2.0, format="sec")
        middle = earlier + TimeDelta((later - earlier).sec / 2.0, format="sec")
        f_middle = function(middle)
        if f_middle == 0.0:
            return middle
        if _sign(f_earlier) * _sign(f_middle) < 0:
            later = middle
            f_later = f_middle
        else:
            earlier = middle
            f_earlier = f_middle

    raise RootFindError(
        f"bisection did not converge to {tolerance_seconds:g} s within {max_iterations} iterations"
    )


class AnalysisInputError(ValueError):
    """Raised when an analysis input cannot be prepared."""

    pass


#: Frames whose states can be transformed to ITRS.
_TRANSFORMABLE_FRAMES = ("GCRS", "TEME")

#: Target frame for ground-referenced analyses.
_ANALYSIS_FRAME = "ITRS"


@dataclass(frozen=True)
class AnalysisInput:
    """A prepared set of ITRS states ready for mission analysis.

    Attributes:
        states: Sampled states in ITRS, in time order.
        epochs: Epochs matching ``states``.
        model: Propagation model that produced the states ("sgp4" or
            "two-body").
        input_reference: Human-readable description of the input.
        initial_epoch: Epoch of the input state or TLE element set.
        tle_epoch: TLE epoch when SGP4 is used, else None.
        tle_offset_seconds: Seconds from TLE epoch to analysis start, else None.
        iers_quality: Earth-orientation data quality used for the transform.
        notes: Notes accumulated while preparing the input.
    """

    states: tuple[FramedState, ...]
    epochs: tuple[Time, ...]
    model: str
    initial_epoch: Time
    input_reference: str
    tle_epoch: Time | None = None
    tle_offset_seconds: float | None = None
    iers_quality: str = "unavailable"
    notes: tuple[str, ...] = ()


def _require_positive_interval(start: Time, end: Time, sampling_interval_seconds: float) -> None:
    if not math.isfinite(sampling_interval_seconds):
        raise AnalysisInputError("sampling_interval_seconds must be finite.")
    if sampling_interval_seconds <= 0.0:
        raise AnalysisInputError(
            f"sampling_interval_seconds must be positive, got {sampling_interval_seconds}."
        )
    span = (end - start).sec
    if span < 0.0:
        raise AnalysisInputError(
            f"analysis end must not precede analysis start ({start.isot} > {end.isot})."
        )


def _sample_epochs(start: Time, end: Time, step_seconds: float) -> list[Time]:
    """Return sample epochs from ``start`` to ``end`` inclusive."""
    span = (end - start).sec
    count = int(math.floor(span / step_seconds + 1e-9))
    return [start + TimeDelta(index * step_seconds, format="sec") for index in range(count + 1)]


def propagate_samples(
    initial: FramedState,
    epochs: tuple[Time, ...],
    model: str,
) -> tuple[FramedState, ...]:
    """Propagate one state to each epoch, preserving the frame and model.

    Args:
        initial: The initial state, in an explicit frame.
        epochs: Target epochs.
        model: "two-body" or "sgp4" (for provenance only here; the actual
            propagator is selected by the caller).

    Returns:
        One state per epoch, in the frame of ``initial``.
    """
    states: list[FramedState] = []
    for epoch in epochs:
        dt = (epoch - initial.epoch).sec
        result = propagate_two_body(initial.position, initial.velocity, dt)
        states.append(
            FramedState(
                state=StateVector(*result.state.position, *result.state.velocity),
                frame=initial.frame,
                epoch=epoch,
                model=model,
                provenance=initial.provenance,
            )
        )
    return tuple(states)


def to_itrs(state: FramedState) -> FramedState:
    """Transform a state to ITRS, rejecting unlabelled frames."""
    from ..core.frames import FrameStateError, gcrs_to_itrs, teme_to_itrs

    if state.frame == "ITRS":
        return state
    if state.frame == "GCRS":
        return gcrs_to_itrs(state)
    if state.frame == "TEME":
        return teme_to_itrs(state)
    raise FrameStateError(
        f"Cannot transform a state in frame '{state.frame}' to ITRS. Only "
        f"{', '.join(_TRANSFORMABLE_FRAMES)} and ITRS are supported; an "
        "abstract Phase 1A inertial state must first be labelled with an "
        "explicit physical frame."
    )


def samples_to_itrs(states: tuple[FramedState, ...]) -> tuple[FramedState, ...]:
    """Transform a sequence of states to ITRS."""
    return tuple(to_itrs(state) for state in states)


def prepare_tle_analysis(
    tle: TLE,
    start: Time,
    end: Time,
    sampling_interval_seconds: float,
) -> AnalysisInput:
    """Prepare ITRS samples from a TLE using SGP4.

    Raises:
        AnalysisInputError: If the input is invalid or SGP4 reports a decayed
            orbit.
    """
    _require_positive_interval(start, end, sampling_interval_seconds)
    epochs = _sample_epochs(start, end, sampling_interval_seconds)
    states: list[FramedState] = []
    for epoch in epochs:
        result = sgp4_propagate(tle, epoch)
        states.append(
            FramedState(
                state=StateVector(*result.state.position, *result.state.velocity),
                frame="TEME",
                epoch=epoch,
                model="sgp4",
                provenance=f"TLE {tle.satnum} epoch {tle.epoch.isot}",
            )
        )
    itrs_states = samples_to_itrs(tuple(states))
    offset = (start - tle.epoch).sec
    quality = eop_quality(start)
    return AnalysisInput(
        states=itrs_states,
        epochs=tuple(epochs),
        model="sgp4",
        initial_epoch=tle.epoch,
        input_reference=f"TLE {tle.satnum} ({tle.intldesg})",
        tle_epoch=tle.epoch,
        tle_offset_seconds=float(offset),
        iers_quality=quality,
    )


def prepare_state_analysis(
    state: FramedState,
    start: Time,
    end: Time,
    sampling_interval_seconds: float,
) -> AnalysisInput:
    """Prepare ITRS samples from an explicitly framed state using two-body.

    Raises:
        AnalysisInputError: If the state's frame cannot be used for analysis.
    """
    _require_positive_interval(start, end, sampling_interval_seconds)
    if state.frame == _ANALYSIS_FRAME:
        pass
    elif state.frame in _TRANSFORMABLE_FRAMES:
        pass
    else:
        raise AnalysisInputError(
            f"State frame '{state.frame}' is not usable for mission analysis. "
            f"Only {', '.join(_TRANSFORMABLE_FRAMES)} states can be analysed; "
            "an abstract Phase 1A inertial state must first be labelled with "
            "an explicit physical frame."
        )
    epochs = _sample_epochs(start, end, sampling_interval_seconds)
    propagated = propagate_samples(state, tuple(epochs), "two-body")
    itrs_states = samples_to_itrs(propagated)
    quality = eop_quality(start)
    return AnalysisInput(
        states=itrs_states,
        epochs=tuple(epochs),
        model="two-body",
        initial_epoch=state.epoch,
        input_reference=f"state in {state.frame} at {state.epoch.isot}",
        tle_epoch=None,
        tle_offset_seconds=None,
        iers_quality=quality,
    )
