# Architecture Decision Records

## ADR-001: Time Systems and Coordinate-Frame Transformations

**Status:** Accepted  
**Phase:** 1A (time), 1B (celestial/earth-fixed frames)

**Decision:** Use **Astropy** for time systems (UTC, TAI, TT). Phase 1A expresses Cartesian state in an **abstract right-handed inertial frame** with a defined axis convention; actual GCRS/J2000, ECEF/ITRS, and geodetic coordinate-frame transformations are deferred to Phase 1B.

**Rationale:**
- Astropy provides authoritative, well-tested implementations of standard time scales, which is essential for reproducibility and numerical accuracy.
- Deferring celestial/earth-fixed frame transformations keeps Phase 1A focused on the deterministic two-body foundation and avoids coupling the core to a specific frame realization before it is needed.
- It integrates naturally with NumPy and the rest of the Python scientific stack.
- Aligns with the established TECH_STACK.md decision to prefer `astropy` + `sgp4` + custom validated core modules over unmaintained alternatives like `poliastro`.

**Trade-offs:**
- Adds a dependency on Astropy (a larger scientific package), justified because time-scale correctness is foundational.
- No GCRS/ECEF/geodetic transformations exist in Phase 1A; clients work in the abstract inertial frame until Phase 1B.

**Consequences:**
- All time-scale conversions use `astropy.time.Time` (introduced when time handling is needed in Phase 1B+).
- Phase 1A Cartesian state vectors are expressed in an abstract right-handed inertial frame, not a specific realization such as GCRS/J2000 or TEME.
- All coordinate-frame transformations route through `astropy.coordinates` in Phase 1B.
- This decision is revisited if licensing, installation size, or version-stability issues arise.

**Revisit trigger:** Maintenance or compatibility issues with Astropy in the target environment.

---

## ADR-007: Project-Wide Unit Convention

**Status:** Accepted  
**Phase:** 1A

**Decision:** Formalize the following project-wide core unit convention:

| Quantity | Unit |
|----------|------|
| Position | kilometres (km) |
| Velocity | kilometres per second (km/s) |
| Time | seconds (s) |
| Gravitational parameter | kilometres cubed per second squared (km^3/s^2) |
| Angles | radians (rad) |

**Rationale:**
- Astrodynamics convention (Vallado, Bate-Mueller-White) uses km, km/s, s, km^3/s^2, with angles in radians internally and degrees at user interfaces.
- Using kilometres avoids the very large/small numbers of SI metres for orbital-scale problems, improving numerical conditioning.
- Radians are the natural unit for all trigonometric computation and avoid repeated degree/radian conversion factors in the core.
- A single, documented convention prevents unit-confusion bugs across the core, services, and CLI layers.

**Trade-offs:**
- External tools and SI-based engineering modules (e.g., those using metres, m/s, or degrees) require explicit conversion at the interface boundary.
- Degrees are convenient for users but are converted to radians at the interface layer, never stored internally.

**Consequences:**
- All core functions accept and return km, km/s, s, km^3/s^2, and radians.
- `constants.py` documents the authoritative Earth constants in these units.
- Explicit conversions are required when interfacing with SI-based engineering modules or external tools.
- This replaces any earlier "SI-internal" framing; the core is km-based, not metre-based.

**Revisit trigger:** A requirement to interoperate natively with SI-metre-based external software.

---

## ADR-008: Coordinate-Frame Convention for Phase 1A

**Status:** Accepted  
**Phase:** 1A

**Decision:** Describe the Cartesian reference basis as an **abstract right-handed inertial frame** with a defined axis convention. Do not claim the frame is GCRS/J2000, TEME, ECEF, or ITRS.

**Rationale:**
- Phase 1A implements only the two-body (Keplerian) foundation and COE<->Cartesian conversions, which are frame-agnostic up to a choice of inertial basis.
- Claiming GCRS/J2000 would require implementing precession-nutation, frame bias, and earth-orientation parameters that belong to Phase 1B.
- An abstract inertial frame keeps the core testable, deterministic, and independent of any specific celestial-terrestrial frame realization.

**Trade-offs:**
- Results cannot be directly compared to real-world ephemerides expressed in GCRS/TEME until Phase 1B frame transformations are implemented.
- Users must treat Phase 1A Cartesian outputs as frame-relative until the frame is bound in Phase 1B.

**Consequences:**
- `state_vectors.py` and `transformations.py` document an abstract right-handed inertial frame.
- No GCRS, TEME, ITRS, or ECEF transformations are implemented in Phase 1A.
- Frame binding (GCRS/J2000, ECEF/ITRS, geodetic) is deferred to Phase 1B.

**Revisit trigger:** Start of Phase 1B frame-transformation work.

---


## ADR-002: TLE-Based SGP4 Propagation

**Status:** Accepted  
**Phase:** 1A (library selection deferred; not implemented until Phase 1B+)

**Decision:** Use the Python `sgp4` package for TLE-based SGP4 propagation.

**Rationale:**
- The `sgp4` package is a widely used, well-tested implementation of the SGP4/SDP4 algorithms.
- It provides standard orbital elements (inclination, RAAN, eccentricity, argument of perigee, mean anomaly, mean motion) in a directly usable form.
- Aligns with TECH_STACK.md which recommends `sgp4` for lightweight, accurate SGP4 propagation.

**Trade-offs:**
- SGP4 propagation is deferred to Phase 1B+ per the Phase 1A scope (which covers only the two-body/Keplerian foundation and COE↔Cartesian conversions).
- Selecting `sgp4` now documents intent but does not add it as an immediate dependency.

**Consequences:**
- `sgp4` will be added to `pyproject.toml` dependencies only when Phase 1B begins.
- No SGP4 code is present in Phase 1A.

---

## ADR-003: CLI Interface Framework

**Status:** Accepted  
**Phase:** 1A

**Decision:** Use **Typer** for the initial CLI interface.

**Rationale:**
- Typer is built on Click, provides clean command/parameter declarations via Python type hints, and requires minimal boilerplate.
- It keeps the CLI implementation accessible for a student developer.
- Aligns with TECH_STACK.md and SYSTEM_ARCHITECTURE.md (CLI is the primary interface).

**Trade-offs:**
- Adds one dependency (Typer), justified because a CLI is required for Phase 2 and is the designated primary interface.

**Consequences:**
- Typer is added as a dependency only when CLI commands are implemented (Phase 2+).
- No CLI code is present in Phase 1A.

---

## ADR-004: FastAPI Deferred

**Status:** Accepted  
**Phase:** 1A

**Decision:** Defer FastAPI until it is required.

**Rationale:**
- Phase 1A scope is the deterministic Astrodynamics Core Engine foundation only.
- SYSTEM_ARCHITECTURE.md designates CLI as the primary interface; FastAPI/web UI is deferred to Phase 4.
- Avoids adding a web framework, ASGI server, and related dependencies before they are needed.

**Trade-offs:**
- No HTTP service available in Phase 1A; clients must use the Python package directly.
- Revisiting later is low-risk since the core engine is stateless and importable.

**Consequences:**
- FastAPI is not a dependency in Phase 1A.
- No FastAPI code is present in Phase 1A.

---

## ADR-005: LLM Provider Selection Deferred

**Status:** Accepted  
**Phase:** 1A

**Decision:** Defer LLM provider selection until AI integration (Phase 3+).

**Rationale:**
- The Phase 1A core engine must have zero dependency on AI/LLM libraries (NFR-3).
- Selecting a provider now would add dependencies and complexity without any Phase 1A benefit.
- A provider-agnostic interface can be designed when AI orchestration begins.

**Trade-offs:**
- No AI orchestration code exists in Phase 1A by design.
- Future AI integration will require an adapter layer over the chosen provider.

**Consequences:**
- No LLM dependencies (e.g., OpenAI SDK, LiteLLM, Ollama client) in Phase 1A.
- No AI code is present in Phase 1A.

---

## ADR-006: Atmospheric Drag Tolerances Deferred

**Status:** Accepted  
**Phase:** 1A

**Decision:** Defer atmospheric drag tolerances until the relevant development phase (Phase 4+).

**Rationale:**
- Phase 1A implements only two-body (Keplerian) dynamics and COE↔Cartesian conversions.
- Atmospheric drag is a high-fidelity force model out of scope for Phase 1A (see TECH_STACK.md and DEVELOPMENT_ROADMAP.md).
- Defining acceptance tolerances before selecting a density model (e.g., NRLMSISE-00) would be premature.

**Trade-offs:**
- ENGINEERING_VALIDATION.md retains UD-5 as an open item until drag is added.
- No drag-related code or tolerances exist in Phase 1A.

**Consequences:**
- Atmospheric drag is not part of Phase 1A.
- Tolerances for drag will be defined when the drag force model is developed.

---

## ADR-009: TEME is provided natively by Astropy (no custom frame mathematics)

**Status:** Accepted — *supersedes the handwritten TEME↔GCRS equation-of-the-equinoxes implementation written during early Phase 2 work.*
**Phase:** 2

**Decision:** Use `astropy.coordinates.TEME` and the astropy transformation graph for
TEME↔GCRS↔ITRS conversions. No custom precession, nutation, equation-of-the-equinoxes,
Earth-rotation or polar-motion mathematics is implemented in OrbitOps.

**Rationale:**
- Astropy 8.0.3 provides a native `TEME` frame and validated TEME↔GCRS and
  TEME↔ITRS transformations, including velocity (Cartesian differential) handling.
- The earlier handwritten TEME↔TETE equation-of-the-equinoxes conversion was
  duplicating work that astropy now performs correctly, and it was never
  independently validated.
- OrbitOps must not implement celestial/terrestrial frame mathematics that the
  selected library already provides.

**Trade-offs:**
- Dependent on the astropy version supplying `TEME`; the requirement is
  `astropy>=8.0.3` in `pyproject.toml`.
- If a future astropy release changes the TEME transformation path, the frame
  tests in `tests/frames/` will catch a behavioural change.

**Consequences:**
- `frames/transformations.py` now delegates every transformation to astropy and
  only supplies frame validation, epoch propagation, differential handling and
  error reporting.
- `equation_of_equinoxes` and the hand-written IAU fundamental-argument code were
  **deleted**, not retained. Code is not kept merely because it already exists.
- Verified: TEME→GCRS→TEME round-trip agrees to `1.8e-12` km.

**Revisit trigger:** Astropy dropping or materially altering the TEME frame.

---

## ADR-010: IERS network access disabled for reproducible offline operation

**Status:** Accepted  
**Phase:** 2

**Decision:** Set `astropy.utils.iers.Conf.auto_download = False` at import of
`orbitops.core.time`, and rely on the bundled `astropy-iers-data` package.

**Rationale:**
- Ordinary tests and operation must not require a live network connection.
- Automatic downloads make results depend on when and where code runs.
- The bundled IERS table covers the epochs used by the verification tests.

**Trade-offs:**
- The bundled table contains final values to roughly 2026-10 and predictions
  beyond; beyond that astropy **extrapolates** Earth-orientation parameters
  instead of raising. Predicted/extrapolated UT1 carries no accuracy guarantee.
- Users needing current Earth-orientation data must install an updated
  `astropy-iers-data` release or explicitly refresh the table.

**Consequences:**
- `IERS_DATA_AVAILABLE`, `iers_coverage()` and `iers_status()` report
  availability and coverage explicitly.
- UT1 conversion raises `EarthOrientationError` when data is unavailable or the
  epoch lies outside table coverage; it never silently substitutes UTC, nor
  silently extrapolates an endpoint value.
- Data quality is **classified**, not assumed: `eop_quality()` returns
  `"definitive"`, `"predicted"` or `"unavailable"`, derived from the
  per-record quality flag in the installed IERS-A bulletin rather than a
  hard-coded cutoff.

**Revisit trigger:** A need for current (as-run-date) Earth-orientation data.

---

## ADR-011: UT1 outside IERS coverage is rejected, never extrapolated

**Status:** Accepted  
**Phase:** 2 hardening

**Decision:** `utc_to_ut1()` rejects epochs outside the coverage of the installed
IERS table with `EarthOrientationError`, instead of returning astropy's silently
extrapolated value.

**Rationale:**
- Astropy extrapolates Earth-orientation parameters indefinitely (verified out
  to year 132 183) and returns a plausible-looking number. Presenting such a
  value as UT1 would be misleading, and substituting it for a real measurement
  is exactly the kind of silent degradation the project forbids.
- The table's own quality flag distinguishes definitive from predicted records,
  so the boundary can be derived from data rather than assumed.
- Deterministic local data and disabled auto-download (ADR-010) remain in force.

**Trade-offs:**
- Callers must handle `EarthOrientationError` for epochs beyond the table, and
  must extend their own horizon by updating `astropy-iers-data`.
- Epochs in the *predicted* window remain usable and are flagged as such, but
  carry no accuracy guarantee.

**Consequences:**
- `eop_quality()` exposes the classification; `iers_coverage()` exposes the
  bounds; `utc_to_ut1()` enforces them.
- No automatic network downloads are introduced.

**Revisit trigger:** None. This boundary is a safety property, not a preference.

---

## ADR-012: Mission analysis owns the ITRS/geodetic and topocentric layers

**Status:** Accepted  
**Phase:** 3

**Decision:** Ground-referenced analysis (ground track, station geometry, access
windows) lives in a new `orbitops.mission` package that consumes the astrodynamics
core's propagation and frame APIs. The core does not gain any mission-analysis
concepts.

**Rationale:**
- Ground tracks and station geometry introduce concepts the core deliberately
  omits: a rotating Earth, geodetic coordinates, an ellipsoid, and a horizon mask.
  Keeping them separate preserves the core's role as a frame-agnostic
  propagation and transformation engine.
- Every ground-referenced result carries provenance (propagation model, frame,
  epochs, sampling, Earth model, IERS quality, TLE age, tolerances,
  assumptions, warnings) so a calculation can be reproduced without re-deriving
  it from the code.

**Trade-offs:**
- A caller wanting a ground track must explicitly transform to ITRS, which is
  the point: an abstract Phase 1A state cannot be silently treated as GCRS.

**Consequences:**
- `orbitops.core` gains no dependency on `orbitops.mission`.
- `orbitops.mission` depends on `orbitops.core` only.
- A single shared bisection helper (`mission.analysis.bisect_root`) implements
  the root-finding convention used by the access-window, eclipse and
  orbital-event solvers.

**Revisit trigger:** None planned.

---

## ADR-013: Conical shadow model with the built-in astropy solar ephemeris

**Status:** Accepted  
**Phase:** 3

**Decision:** Eclipse prediction uses a conical shadow model built from
`astropy.coordinates.get_sun`, an explicitly selected spherical Earth radius, and
the IAU nominal solar radius. The Earth is treated as a sphere; oblateness is not
modeled. No atmospheric refraction, halo or limb-darkening is applied.

**Rationale:**
- The conical/apparent-disc model is the standard textbook construction and is
  fully deterministic and offline.
- `get_sun` is built into astropy and requires no network access, satisfying the
  project's offline-reproducibility requirement.

**Trade-offs:**
- Oblateness is ignored. For realistic missions this shifts eclipse entry by
  seconds at most but is not modeled.
- The penumbral shell for LEO is only a few tens of kilometres thick, so the
  penumbral interval is seconds long and requires sampling finer than the
  pass to resolve. This is a property of the physics, not a defect, and is
  documented.

**Consequences:**
- Eclipse results record the Earth radius, solar radius and ephemeris source in
  provenance.
- Both the penumbra and umbra margins are solved for event times, so a thin
  penumbral interval is not collapsed away by coarse sampling.
- **Audit finding (Phase 3 review):** Phase 3 shipped the shadow-side test
  inverted, classifying a Sun-facing spacecraft as umbra and a genuinely-eclipsed
  one as sunlit. Corrected, and the sense is now locked by tests that place the
  spacecraft analytically in each regime instead of trusting the classifier.
- **Annular (antumbral) shadow is out of scope.** The umbral apex lies at
  ~1.4e6 km, over 30x geostationary radius, so no Earth orbit passes beyond it.
  `R_umbra` is clamped at zero past the apex and the regime reported as penumbra,
  which is unreachable for Earth orbit but would be wrong for deep-space work.
  The limit is recorded in the module docstring, in `ASSUMPTIONS`, and in the
  engineering-validation document.

**Revisit trigger:** A mission requirement that needs ellipsoidal shadow
  geometry, atmospheric effects, or annulus modelling for a spacecraft that
  travels beyond the umbral apex.

---

## ADR-014: Degenerate and singular orbital cases are reported as absent, not manufactured

**Status:** Accepted  
**Phase:** 3

**Decision:** Orbital-event detection reports the physical truth rather than an
event for every sampled interval:

- A mathematically circular orbit produces **no** perigee or apogee events.
- A hyperbolic trajectory produces a perigee but **no** apogee.
- A node crossing in an orbit whose inclination is zero (as seen from the
  analysis frame) produces no events.

**Rationale:**
- Manufacturing an event where the geometry does not define one would put a
  false number into a downstream mission plan.
- The same principle already governs the Phase 1A convention of representing
  undefined classical elements as `None` rather than as arbitrary angles.

**Consequences:**
- Event detection classifies by direction (ascending vs descending, perigee vs
  apogee) at the refined epoch, not at the sampled epoch.
- A tangential touch where the radial velocity is zero without a strict sign
  change is still detected via a zero-inclusive bracket test.
- **Audit finding (Phase 3 review):** a node is defined on the equator of the
  *analysis frame* only, and is not a node in any other frame. Phase 3's module
  docstring said only that "the analysis frame may be ITRS", which invites a
  reader to assume TEME and ITRS nodes are interchangeable. They are not: the two
  equators differ by the polar-motion amplitude, metres at LEO, and by far more
  than the event tolerance. The right ascension of the ascending node is
  therefore never reported, the frame is recorded per result in
  `provenance.reference_frame`, and a regression test re-projects a detected TEME
  node into ITRS to assert the shift is metres, not float noise.

**Revisit trigger:** None planned.

---

## ADR-015: Pass detection uses recursive subdivision with an explicit guarantee

**Status:** Accepted
**Phase:** 3 audit

**Decision:** Access-window detection separates *event tolerance* from
*detection resolution*, and makes the latter explicit and guaranteed.

- `event_tolerance_seconds` (default 1 ms) controls how precisely a *bracketed*
  AOS/LOS epoch is located by bisection. Event epochs are never read from the
  sample grid.
- `detection_resolution_seconds` (default: the sampling interval, preserving
  Phase 3 behaviour exactly) controls the shortest pass guaranteed to be *found*.
- Any sampling interval whose endpoints are both below the elevation mask is
  recursively subdivided until it reaches the detection resolution or an
  above-mask sample appears.

**Rationale:**
- A sign-change scan on a coarse grid steps straight *over* a pass whose rise and
  set both fall inside one interval. The pass is not mis-timed; it is absent.
  Phase 3 reported such a case as "no access windows found", which is a silent
  false negative for a contact-planning tool.
- The guarantee is unconditional and needs no assumption on the elevation rate:
  after refinement every leaf interval is at most `h` wide, so an above-mask
  excursion of duration `>= h` cannot fit between two below-mask grid points.
  **Shortest guaranteed detectable pass duration = h.**
- Defaulting the resolution to the sampling interval keeps every existing caller
  byte-identical; refinement is opt-in and costs only propagations, because event
  epochs are still bisection-refined afterwards.

**Trade-offs:**
- A fine detection resolution over a long analysis interval costs many
  propagations (each below-mask interval is subdivided to `h`). This is a real
  cost and is why the parameter is opt-in rather than always fine.
- A pass *shorter* than `h` can still be caught by luck. The result reports the
  observed maximum elevation rate and warns when a detected pass sits below the
  guarantee, so a lucky detection is never presented as a reliable one.

**Consequences:**
- `AccessWindows` carries `detection_resolution_seconds`,
  `observed_elevation_rate_deg_s` and `shortest_detectable_pass_seconds`, all in
  `to_dict()` under `detection`.
- Provenance records the resolution, the observed rate and the guaranteed minimum
  pass duration.
- A regression test constructs the hidden-pass case (a 90 deg overhead peak placed
  midway between two 60 s samples with a 75 deg mask) and asserts both that the
  coarse grid reports no windows and that the refined grid recovers one, matching
  an independent 1 s-grid analysis to 10 ms.

**Revisit trigger:** A requirement to guarantee detection of a known minimum pass
duration, which is simply `detection_resolution_seconds <= that duration`.

---

## ADR-016: Numerical propagation with DOP853 and composable force models

**Status:** Accepted  
**Phase:** 4

**Decision:** OrbitOps gains a production numerical propagator built on
``scipy.integrate.solve_ivp`` with the DOP853 Runge-Kutta method, integrating
the Cartesian equations of motion ``dr/dt = v``, ``dv/dt = a_total`` where the
total acceleration is the sum of independently evaluated force models.

**Rationale:**
- DOP853 is an 8th-order explicit Runge-Kutta method with dense output, well
  suited to orbital propagation and already validated independently in the
  Phase 2 test suite.
- Composing force models keeps each perturbation separately testable and lets
  mission analysts enable exactly the physics they need.
- SciPy becomes a runtime dependency (moved from dev) because the production
  numerical propagator imports it.

**Consequences:**
- ``orbitops.core.propagation`` gains ``NumericalPropagator`` and
  ``NumericalPropagationResult``, plus ``orbitops.core.dynamics`` with central
  gravity, J2, atmospheric drag, solar radiation pressure and third-body
  gravity.
- The integration frame is explicitly GCRS; TEME/ITRS/abstract states are
  rejected and must be transformed explicitly via the frames API.
- Event-time integration failure is never silently accepted: a non-successful
  solver status is reported in the result.
- Separate absolute tolerances are used for position and velocity.

**Revisit trigger:** A requirement for a different integrator order, adaptive
output, or event detection (e.g. atmosphere entry).

---

## ADR-017: Earth J2 oblateness model

**Status:** Accepted  
**Phase:** 4

**Decision:** The J2 perturbation uses the standard second-degree zonal harmonic
acceleration evaluated in an Earth-equatorial frame (z = rotation axis, ITRS)
and rotated back to GCRS via astropy's frame transformations, using the
project's existing Earth constants (mu, Re) and J2 = 1.08262668e-3.

**Rationale:**
- Reusing astropy's GCRS<->ITRS path avoids implementing precession, nutation or
  Earth-rotation mathematics manually.
- The project's existing gravitational constant and equatorial radius are
  preserved; no new gravity constants are introduced silently.

**Consequences:**
- Only the J2 zonal harmonic is included; J3+, tesseral and sectorial terms
  are out of scope for Phase 4.
- The acceleration is axisymmetric about the rotation axis.

**Revisit trigger:** A requirement for higher-order gravity or spherical
harmonics.

---

## ADR-018: Atmospheric drag model

**Status:** Accepted  
**Phase:** 4

**Decision:** Drag is modelled as
``a = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel`` in ITRS, where the atmosphere
co-rotates with Earth and density comes from a configurable exponential model.
All atmospheric parameters (reference density, reference altitude, scale height,
valid altitude range) must be explicitly configured; out-of-range queries are
rejected rather than extrapolated.

**Rationale:**
- Explicit configuration avoids hidden defaults that imply a particular
  spacecraft or atmosphere.
- Rejecting out-of-range altitudes prevents silent extrapolation errors.
- A separately licensed empirical model (e.g. NRLMSIS) can be added later
  through the ``AtmosphericDensity`` interface without changing the drag model.

**Consequences:**
- NRLMSIS 2.0/2.1 are not integrated in Phase 4.
- Atmospheric winds are neglected.

**Revisit trigger:** A requirement for an operational density model.

---

## ADR-019: Solar radiation pressure model

**Status:** Accepted  
**Phase:** 4

**Decision:** SRP uses the cannonball (spherical spacecraft) model
``a = P * Cr * (A/m) * (AU/d)^2 * eta`` directed away from the Sun, with the
Sun position from astropy's built-in solar ephemeris (geometric GCRS, no
network). The illumination fraction ``eta`` comes from the shared conical
shadow geometry in ``orbitops.core.dynamics.shadow_geometry``, consistent with
the Phase 3 eclipse classification.

**Rationale:**
- Reusing the shared shadow geometry keeps eclipse classification and SRP
  attenuation consistent.
- The cannonball assumption is explicit; attitude-dependent area, albedo and
  thermal radiation are out of scope.

**Consequences:**
- Full umbra yields zero direct SRP; full sunlight yields full SRP.
- Earth albedo, infrared and thermal radiation are not modelled.

**Revisit trigger:** A requirement for attitude-dependent or thermal radiation
models.

---

## ADR-020: Third-body gravitational attraction (Sun and Moon)

**Status:** Accepted  
**Phase:** 4

**Decision:** Third-body acceleration uses the differential (tidal) form
``a = mu_b * [ (r_b - r)/|r_b - r|^3 - r_b/|r_b|^3 ]`` with Sun and Moon
positions from astropy's built-in ephemeris (geometric GCRS positions at the
same epoch, no external JPL kernels, no automatic download). The Earth-origin
term is always subtracted.

**Rationale:**
- The differential form correctly accounts for the acceleration of the
  Earth-centred origin.
- Built-in astropy ephemerides satisfy the offline-reproducibility requirement.

**Consequences:**
- Geometric (non-light-time-corrected) positions are used, appropriate for
  Newtonian gravity.
- Only Sun and Moon are supported in Phase 4.

**Revisit trigger:** A requirement for additional bodies or an external
ephemeris.

---

## ADR-021: Batch weighted least squares for orbit determination

**Status:** Accepted  
**Phase:** 6

**Decision:** Phase 6 estimates the six Cartesian GCRS components
``[x, y, z, vx, vy, vz]`` at a caller-supplied reference epoch with
``scipy.optimize.least_squares`` (trust-region reflective) and ordinary
weighted least squares. Parameters are scaled to 1 km for position and
1e-3 km/s for velocity, and the Jacobian is a scale-aware central difference
whose physical step is derived per component. Tolerances, iteration budget and
scales are configurable and recorded in the result.

**Rationale:**
- SciPy already provides a robust, well-tested nonlinear least-squares solver;
  writing a custom Gauss-Newton loop would add code without adding capability.
- Scaling makes position and velocity numerically comparable and avoids a
  single finite-difference increment being shared across different units.
- Keeping the observation and parameter sets fixed preserves an ordinary
  weighted least-squares interpretation; no process noise or priors are
  introduced implicitly.

**Consequences:**
- Convergence depends on the initial state; a poor guess can reach a local
  minimum or exhaust the evaluation budget, which is reported explicitly.
- Measurement biases, station coordinates and force-model parameters cannot be
  estimated.
- The numerical Jacobian's accuracy depends on the documented step size.

**Revisit trigger:** A requirement for constrained estimation, bias parameters
or a sequential filter.

---

## ADR-022: Station-fixed topocentric geometry in GCRS

**Status:** Accepted  
**Phase:** 6

**Decision:** Measurement prediction builds the station's GCRS position,
inertial velocity and local ENU axes once per station/epoch pair, using the
existing astropy-backed ``ITRS -> GCRS`` transformation. The closing range rate
subtracts the station inertial velocity, and azimuth/elevation project the GCRS
line of sight onto the transformed ENU axes. No transformation equation is
implemented in the estimation package.

**Rationale:**
- Reusing the Phase 2 frame layer keeps GCRS, ITRS and UT1 handling in one
  place and prevents a second, inconsistent transformation implementation.
- The station geometry is state-independent, so precomputing it removes a
  frame transformation from every candidate-state evaluation without changing
  the model.
- Including the station inertial velocity is required for a correct range rate;
  using the rotating-frame ITRS velocity alone is wrong by hundreds of m/s in
  low Earth orbit.

**Consequences:**
- Stations are fixed in ITRS for the duration of a fit; moving stations are not
  modelled.
- Atmospheric refraction, tropospheric delay and clock biases are excluded.
- Predicted or unavailable IERS data propagate into the geometry and are
  surfaced as warnings or errors rather than hidden.

**Revisit trigger:** A requirement for moving stations or media/clock
corrections.

---

## ADR-023: Covariance from the SVD of the weighted Jacobian

**Status:** Accepted  
**Phase:** 6

**Decision:** The 6x6 covariance is computed from the SVD of the final weighted
Jacobian, ``C_scaled = V diag(1/s_i^2) V^T``, then mapped to physical units
with the scale matrix. The normal matrix ``J^T J`` is never inverted. Rank,
singular values and condition number are reported; rank deficiency, a non-PSD
result or non-convergence yields no covariance rather than a fabricated one.

**Rationale:**
- SVD is numerically stable for the ill-conditioned geometries common in
  short-arc or single-station tracking.
- Retaining the full matrix preserves position-velocity cross terms.
- Withholding covariance when the state is not observable prevents false
  precision.

**Consequences:**
- The covariance is conditional on the dynamics, independent Gaussian noise,
  fixed stations and fixed force-model parameters.
- It is not an accuracy claim against truth and does not include integration
  error or unmodelled bias.
- Callers must check ``covariance_available`` and the warnings.

**Revisit trigger:** A requirement for formal error budgeting against an
external truth or for correlated measurement noise.

---

## Summary of Decisions

| ADR | Decision | Status | Phase |
|-----|----------|--------|-------|
| ADR-001 | Astropy for time systems & coordinate frames | Accepted | 1A (time), 2 (frames) |
| ADR-002 | Python `sgp4` for TLE-based SGP4 propagation | Accepted | 2 |
| ADR-003 | Typer for initial CLI (deferred implementation) | Accepted | later |
| ADR-004 | FastAPI deferred | Accepted | 4+ |
| ADR-005 | LLM provider deferred | Accepted | 3+ |
| ADR-006 | Atmospheric drag tolerances deferred | Accepted | 4+ |
| ADR-007 | Project-wide unit convention (km, km/s, s, km^3/s^2, rad) | Accepted | 1A |
| ADR-008 | Coordinate-frame convention: abstract right-handed inertial frame | Accepted | 1A |
| ADR-009 | TEME is native to astropy; no custom frame mathematics | Accepted | 2 |
| ADR-010 | IERS network access disabled for offline reproducibility | Accepted | 2 |
| ADR-011 | UT1 outside IERS coverage is rejected, never extrapolated | Accepted | 2 hardening |
| ADR-012 | Mission analysis owns the ITRS/geodetic and topocentric layers | Accepted | 3 |
| ADR-013 | Conical shadow model with the built-in astropy solar ephemeris | Accepted | 3 |
| ADR-014 | Degenerate orbital cases are reported as absent, not manufactured | Accepted | 3 |
| ADR-015 | Pass detection uses recursive subdivision with an explicit guarantee | Accepted | 3 audit |
| ADR-016 | Numerical propagation with DOP853 and composable force models | Accepted | 4 |
| ADR-017 | Earth J2 oblateness model | Accepted | 4 |
| ADR-018 | Atmospheric drag model | Accepted | 4 |
| ADR-019 | Solar radiation pressure model | Accepted | 4 |
| ADR-020 | Third-body gravitational attraction (Sun and Moon) | Accepted | 4 |
| ADR-021 | Batch weighted least squares for orbit determination | Accepted | 6 |
| ADR-022 | Station-fixed topocentric geometry in GCRS | Accepted | 6 |
| ADR-023 | Covariance from the SVD of the weighted Jacobian | Accepted | 6 |
