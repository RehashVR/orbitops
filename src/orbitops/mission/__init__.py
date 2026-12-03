"""OrbitOps Mission Analysis Services.

Deterministic satellite mission analysis built on the astrodynamics core,
propagation, time-system and reference-frame layers:

- :mod:`~orbitops.mission.ground_track` — sub-satellite ground tracks.
- :mod:`~orbitops.mission.ground_station` — station geometry and topocentric
  azimuth / elevation / slant range / range rate.
- :mod:`~orbitops.mission.access_windows` — acquisition/loss-of-signal windows.
- :mod:`~orbitops.mission.eclipse` — Earth-shadow (sunlight/penumbra/umbra)
  intervals.
- :mod:`~orbitops.mission.orbital_events` — node crossings and radial turning
  points.
- :mod:`~orbitops.mission.models` — result models and provenance.

Every result carries the provenance required to reproduce the calculation.
"""

from .access_windows import (
    DEFAULT_EVENT_TOLERANCE_SECONDS,
    AccessWindowCalculator,
    AccessWindowError,
    access_windows_from_input,
)
from .analysis import (
    AnalysisInput,
    AnalysisInputError,
    prepare_state_analysis,
    prepare_tle_analysis,
    samples_to_itrs,
    to_itrs,
)
from .eclipse import (
    EARTH_SPHERE_RADIUS_KM,
    SOLAR_EPHEMERIS_SOURCE,
    SOLAR_RADIUS_KM,
    EclipseAnalysis,
    EclipseCalculator,
    EclipseError,
    cone_radii,
    umbra_apex_km,
)
from .ground_station import (
    ASSUMPTIONS as STATION_ASSUMPTIONS,
)
from .ground_station import (
    GroundStation,
    TopocentricState,
    enu_unit_vectors,
    station_itrs_position,
    topocentric_state,
)
from .ground_track import (
    GroundTrack,
    GroundTrackPoint,
    geocentric_latitude_deg,
    ground_track,
    itrs_to_geodetic,
    normalise_longitude,
)
from .models import (
    PENUMBRA,
    SUNLIT,
    UMBRA,
    WGS84,
    AccessWindow,
    AccessWindows,
    EarthModel,
    MissionProvenance,
    OrbitalEvent,
    OrbitalEvents,
    ShadowInterval,
)
from .models import (
    EclipseAnalysis as EclipseAnalysisModel,
)
from .orbital_events import (
    EVENT_KINDS,
    OrbitalEventDetector,
    OrbitalEventError,
)
from .orbital_events import (
    OrbitalEvents as OrbitalEventsModel,
)

__all__ = [
    # Analysis input
    "AnalysisInput",
    "AnalysisInputError",
    "prepare_tle_analysis",
    "prepare_state_analysis",
    "samples_to_itrs",
    "to_itrs",
    # Models
    "EarthModel",
    "WGS84",
    "MissionProvenance",
    "GroundTrackPoint",
    "GroundTrack",
    "TopocentricState",
    "AccessWindow",
    "AccessWindows",
    "ShadowInterval",
    "OrbitalEvent",
    "OrbitalEvents",
    "SUNLIT",
    "PENUMBRA",
    "UMBRA",
    # Ground station
    "GroundStation",
    "topocentric_state",
    "enu_unit_vectors",
    "station_itrs_position",
    "STATION_ASSUMPTIONS",
    # Ground track
    "ground_track",
    "itrs_to_geodetic",
    "normalise_longitude",
    "geocentric_latitude_deg",
    # Access windows
    "AccessWindowCalculator",
    "AccessWindowError",
    "access_windows_from_input",
    "DEFAULT_EVENT_TOLERANCE_SECONDS",
    # Eclipse
    "EclipseCalculator",
    "EclipseError",
    "EclipseAnalysis",
    "SOLAR_RADIUS_KM",
    "EARTH_SPHERE_RADIUS_KM",
    "SOLAR_EPHEMERIS_SOURCE",
    "cone_radii",
    "umbra_apex_km",
    # Orbital events
    "OrbitalEventDetector",
    "OrbitalEventError",
    "EVENT_KINDS",
    # Model classes re-exported for completeness
    "EclipseAnalysisModel",
    "OrbitalEventsModel",
]
