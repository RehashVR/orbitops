# Engineering Validation Strategy

OrbitOps treats numerical accuracy as a first-class requirement. No astrodynamics module is considered complete until it is verified against analytical solutions and established reference tools.

## 1. Unit Convention (ADR-007)

| Quantity | Unit |
|----------|------|
| Position | kilometres (km) |
| Velocity | kilometres per second (km/s) |
| Time | seconds (s) |
| Gravitational parameter | kilometres cubed per second squared (km^3/s^2) |
| Angles | radians (rad) |

All core functions accept and return values in these units. Degrees are converted to radians at the interface layer and never stored internally. Explicit conversions are required when interfacing with SI-metre-based engineering modules or external tools.

## 2. Coordinate-Frame Convention (ADR-008)

Phase 1A expresses Cartesian state in an **abstract right-handed inertial frame** with a defined axis convention. No claim is made that the frame is GCRS/J2000, TEME, ECEF, or ITRS. Binding to a specific celestial or terrestrial frame is deferred to Phase 1B.

## 3. Reference Tools and Datasets

### 3.1 IERS Earth-Orientation Data Validity Policy

#### 3.1.1 Actual data coverage discovered

The bundled `astropy-iers-data` table was inspected at runtime (no hard-coded
dates). The IERS-A bulletin carries a per-record quality flag (`UT1Flag_A`):

| Regime | MJD range | Status |
|--------|-----------|--------|
| Published / definitive | 41684 – 61363 | `flag != "P"` |
| Predicted | 61364 – 61735 | `flag == "P"` |
| No data (would be extrapolated) | outside 41684 – 61735 | — |

Coverage is derived by `iers_coverage()`, which reads the installed table. It
tracks the installed `astropy-iers-data` release rather than a calendar constant.

### 3.1.2 Policy implemented

- Data quality is **classified**, not assumed: `eop_quality()` returns
  `"definitive"`, `"predicted"` or `"unavailable"`.
- **Definitive and predicted epochs are permitted** and distinguished; the
  status is exposed so a caller can judge fitness.
- **Epochs outside the table coverage are rejected** with
  `EarthOrientationError` (a `RuntimeError`) rather than being extrapolated.
- **Endpoint values are never silently substituted** for unsupported epochs.
- **UTC is never silently substituted for UT1**; with data absent the conversion
  raises instead of returning UTC.
- **Offline reproducibility is preserved**: `Conf.auto_download = False`
  (ADR-010) and the bundled table are used; no network access occurs.

Astropy itself extrapolates beyond the table and returns a plausible value at
any epoch (verified out to year 132 183). OrbitOps does not.

### 3.2 Two-body Propagation — Independent Cartesian Integration Benchmark

- **Analytical closed-form references:** circular-orbit radius/velocity relations, orbital-period return, vis-viva equation at apoapsis/periapsis.
- **Conservation invariants:** specific orbital energy $\epsilon$, specific angular
  momentum $\mathbf{h}$, and the eccentricity vector $\mathbf{e}_{vec}$.

**Independent Cartesian numerical integration.** OrbitOps's universal-variable
propagation is additionally benchmarked against an integrator that shares no code
with it. `scipy.integrate.solve_ivp` with the **DOP853** method integrates, from
the initial Cartesian state,

$$\frac{d\mathbf{r}}{dt}=\mathbf{v},\qquad
\frac{d\mathbf{d}\mathbf{v}}{dt}=-\frac{\mu\,\mathbf{r}}{|\mathbf{r}|^3}$$

The reference uses **none** of OrbitOps's universal-variable equations, Stumpff
functions, Lagrange coefficients or universal-Kepler solver; the only shared
quantity is the gravitational parameter $\mu$.

**Methodology.** The reference is first proven **converged** by a tolerance
refinement ladder (rtol $10^{-5}\!\to\!10^{-11}$) before it is used as a
benchmark: each decade of tolerance must reduce the position error by at least
3×, and the tightest result must reach the accuracy claimed for the reference.
Only then is OrbitOps compared against it. The integrator lives in the test
layer only (`tests/propagation/test_two_body_dop853.py`) and `scipy` is a
**development** dependency, not a runtime one.

**Case coverage:** circular (incl. full period), elliptical (e ≈ 0.1–0.9,
incl. 3-D tilted), hyperbolic, near-parabolic (e ≈ 0.9999), forward and backward
propagation, radial (zero angular momentum) degenerate motion, and LEO/GEO day-long
spans.

**Measured maximum discrepancies** (OrbitOps vs converged DOP853 reference):

| Case | Position | Velocity |
|------|----------|----------|
| Circular, 600 s | 1.6e-09 km | 6.4e-12 km/s |
| Circular, full period | 1.7e-07 km | 1.8e-10 km/s |
| Eccentric (e ≈ 0.1–0.9), 3600 s | 1.5e-07 km | 1.3e-10 km/s |
| 3-D inclined eccentric | 3.0e-08 km | 2.3e-11 km/s |
| Hyperbolic (1.05–1.3 × escape) | 4.1e-08 km | 1.3e-11 km/s |
| Near-parabolic (e ≈ 0.9999) | 8.8e-09 km | 3.5e-11 km/s |
| Backward, −1500 s | 5.9e-08 km | 1.9e-11 km/s |
| LEO, 1 day | 3.1e-07 km | 3.4e-10 km/s |
| Near-GEO, 12 h | 4.9e-07 km | 3.6e-11 km/s |
| Radial degenerate | < 1e-07 km | < 1e-10 km/s |

All within **5e-7 km** (= 0.5 mm) and **4e-10 km/s**. Note that the reference
itself is converged only to ~1e-7 km (0.1 mm), so the OrbitOps-vs-reference
discrepancy (0.5 mm) is **larger** than the reference's own convergence level. The
honest statement is therefore that the two agree to within 0.5 mm, which is
consistent with both implementations being correct to roughly the 0.1–0.5 mm
level — not that OrbitOps is accurate to 0.5 mm in an absolute sense, and not
that this is a sub-micrometre result.

### 3.3 SGP4 / TLE
- **Dataset:** `tests/propagation/data/SGP4-VER.TLE` and
  `tests/propagation/data/tcppver.out`, vendored into the repository from the
  `sgp4` Python distribution. These are the published verification element sets
  and reference output for *"Revisiting SpaceTrack Report #3"*
  (AIAA 2006-6753; Vallado, Lane and Hoots).
- **Provenance:** the reference output was produced by the independent C++
  SGP4 reference implementation (`testcpp.cpp`), not by the Python library or by
  OrbitOps. Comparing against it therefore validates OrbitOps's parsing, epoch
  handling, unit conventions and frame reporting — not the SGP4 algorithm
  itself, which is delegated to the `sgp4` package.
- **Coverage:** 28 well-formed element sets including near-Earth and deep-space
  (period ≥ 225 min) orbits, plus 5 deliberately malformed entries used to
  exercise error detection.
- **Model configuration:** gravity constant `WGS-72` (`sgp4.api.WGS72`),
  documented in ADR-002. The reference file's first data field is minutes since
  the TLE epoch; fields 2–4 are position [km] and 5–7 velocity [km/s].

#### 3.3.1 Actual SGP4 backend in use

The installed `sgp4` distribution ships two backends. The one OrbitOps uses was
confirmed at runtime:

| Backend | Module | Used by OrbitOps? |
|---------|--------|-------------------|
| Pure-Python implementation | `sgp4.wrapper` | **Yes** — `sgp4.api.Satrec` resolves here |
| Vallado C++ accelerated extension | `sgp4.vallado_cpp` | No (installed, but not referenced) |

This matters for the provenance claim below. `sgp4.api.accelerated` reports `True`
because the C++ extension is *importable*; it does not mean `api.Satrec` is the
C++ class. A test (`test_sgp4_backend_in_use_is_recorded`) records the backend
actually in use so a change is visible.

#### 3.3.2 What the tcppver.out comparison does and does not prove

The reference output was produced by Vallado's **independent C++ SGP4 reference
implementation** (`testcpp.cpp`), while OrbitOps runs the **pure-Python**
backend. The comparison is therefore not self-referential at implementation
level.

**It does validate** (through the OrbitOps wrapper): standard TLE parsing and
column extraction; TLE-epoch → astropy `Time` → split-Julian-Date handling;
WGS-72 gravity-constant selection; unit conventions (km, km/s); the TEME frame
designation; epoch-offset metadata reporting; and the pure-Python backend's
agreement with the independently-generated C++ reference output.

**It does not validate**: the internal SGP4 algorithm, which OrbitOps does not
implement (it delegates to `sgp4`), nor any backend OrbitOps is not using.

### 3.4 Coordinate frames
- **Astropy 8.0.3** native `TEME`, `GCRS` and `ITRS` frames and their
  transformation graph (ADR-009). No custom frame mathematics.
- **Independent physical checks:** Earth-rotation rate recovered from a
  stationary-in-TEME velocity transformation; sidereal rotation over one hour;
  GCRS and TEME confirmed **not** interchangeable.

### 3.5 Other references
- **NASA GMAT:** available for future high-fidelity propagation comparison.
- **Vallado's *Fundamentals of Astrodynamics and Applications*, 4th ed.:** Textbook relationships for two-body motion and orbital elements.

**No comparison against GMAT, Vallado's textbook or any other tool is claimed in
this document unless an actual numerical comparison was performed and recorded.**

## 4. Numerical Methods

### 4.1 COE $\rightarrow$ Cartesian (perifocal-to-inertial rotation)

Using the standard 3-1-3 Euler sequence (RAAN $\Omega$, inclination $i$, argument of periapsis $\omega$):

$$r = \frac{a(1-e^2)}{1+e\cos\nu}, \qquad h = \sqrt{\mu a(1-e^2)}$$

Perifocal position and velocity:

$$\mathbf{r}_{pqw} = r[\cos\nu,\ \sin\nu,\ 0]^T, \qquad
\mathbf{v}_{pqw} = \frac{\mu}{h}[-\sin\nu,\ e+\cos\nu,\ 0]^T$$

Inertial state: $\mathbf{r} = Q\,\mathbf{r}_{pqw}$, $\mathbf{v} = Q\,\mathbf{v}_{pqw}$, where $Q$ is the 3-1-3 rotation matrix.

### 4.2 Cartesian $\rightarrow$ COE (eccentricity-vector method)

$$\mathbf{h} = \mathbf{r}\times\mathbf{v}, \qquad
\mathbf{e}_{vec} = \frac{1}{\mu}\left[(v^2-\frac{\mu}{r})\mathbf{r} - (\mathbf{r}\cdot\mathbf{v})\mathbf{v}\right]$$

$$i = \operatorname{atan2}(\sqrt{h_x^2+h_y^2},\ h_z) \in [0,\pi]$$

The numerically stable `atan2` form is used for inclination (rather than $\acos(h_z/|\mathbf{h}|)$) to preserve relative precision near $i=0$ and $i=\pi$. All other inverse-trigonometric quantities (RAAN, argument of periapsis, true anomaly, argument of latitude) use `atan2` formulations for correct quadrant handling.

Semi-major axis from specific orbital energy:

$$\epsilon = \frac{1}{2}v^2 - \frac{\mu}{r}, \qquad a = -\frac{\mu}{2\epsilon}$$

## 5. Singular-Case Conventions

Classical elements that are mathematically undefined are represented explicitly as `None`; no arbitrary angles are silently substituted. Auxiliary angular quantities are preserved so the original Cartesian state can be reconstructed:

| Case | Undefined classical elements | Preserved auxiliary |
|------|------------------------------|---------------------|
| Circular, non-equatorial ($e=0$, $i\notin\{0,\pi\}$) | $\omega$, $\nu$ | argument of latitude $u=\omega+\nu$ (`arg_lat`) |
| Eccentric equatorial ($e>0$, $i\in\{0,\pi\}$) | $\Omega$, $\omega$ | longitude of periapsis $\varpi$ (`lon_periapsis`) |
| Circular equatorial ($e=0$, $i\in\{0,\pi\}$) | $\Omega$, $\omega$, $\nu$ | true longitude $\ell$ (`true_lon`) |

**Longitude of periapsis convention:** angle of the eccentricity vector (periapsis direction) from the $+x$ reference axis, measured counterclockwise about $+z$, normalized to $[0,2\pi)$. Applies identically to prograde ($i=0$) and retrograde ($i=\pi$) equatorial orbits.

**True longitude convention:** angle of the position vector from the $+x$ reference axis, measured counterclockwise about $+z$, normalized to $[0,2\pi)$.

Numerical singularity tolerances: eccentricity $<10^{-10}$ treated as circular; node magnitude $<10^{-10}$ treated as equatorial.

## 6. Validation Tiers

### Tier 1: Analytical & Conservation Checks (Unit Tests — implemented in Phase 1A)

**Independent invariant checks (never round-trip alone):**

- **Specific orbital energy:** $\epsilon = \tfrac12 v^2 - \mu/r$ matches $-\mu/(2a)$.
- **Specific angular momentum magnitude:** $|\mathbf{h}| = \sqrt{\mu a(1-e^2)}$.
- **Eccentricity from energy and angular momentum:** $e = \sqrt{1 + 2\epsilon h^2/\mu^2}$.
- **Orbit equation:** $r = \dfrac{a(1-e^2)}{1+e\cos\nu}$.
- **Perpendicularity:** $\mathbf{h}\cdot\mathbf{r} = 0$ and $\mathbf{h}\cdot\mathbf{v} = 0$.

**Tier 1 test categories implemented (tests/core/test_orbital_mechanics.py):**

1. Circular inclined orbit — forward and inverse conversion
2. Eccentric inclined orbit — forward and inverse conversion
3. Different inclination angles — incl. near-equatorial and polar
4. Different orbital orientations — RAAN/argument-of-perigee/true-anomaly combinations
5. Forward and inverse conversion consistency — independent invariant checks (energy, angular momentum, semi-major axis, eccentricity)
6. Conservation of specific orbital energy
7. Conservation of specific angular momentum
8. Invalid eccentricity and semi-major-axis inputs — explicit exceptions
9. Degenerate orbital configurations — circular/equatorial singularities
10. Numerical edge cases — near-zero semi-major axis, near-parabolic eccentricity, extreme inclinations
11. **Numerical stability:** very small positive inclinations, inclination just below $180^\circ$, exactly equatorial prograde/retrograde, near-equatorial inclined orbits
12. **Singular auxiliaries:** argument of latitude (circular inclined), longitude of periapsis (eccentric equatorial prograde/retrograde), true longitude (circular equatorial); mutual exclusivity of auxiliaries
13. **Independent reference cases:** circular equatorial analytical reference, eccentric orbit first-principles invariants, $\mathbf{h}\perp\mathbf{r},\mathbf{v}$

Additionally, deterministic randomized tests (seeded RNG) provide broad coverage over element space.

### Tier 2: Benchmark Comparison (Integration Tests)

- **COE↔Cartesian:** Validate against Vallado textbook test cases; target agreement $< 10^{-10}$ relative error for non-singular elements (UD-6: select specific benchmark values and final tolerance thresholds).
- **SGP4:** Validate against Vallado's official SGP4 test vectors — deferred to Phase 1B+.
- **J2 & Numerical Propagation:** Compare against GMAT — deferred to Phase 1B+.

### Tier 3: AI & Guardrail Verification

Deferred to Phase 3+ per ADR-005.

## 7. Reference Test Cases Implemented

- **Circular equatorial analytical reference:** $a=7000$ km, $e=0$, $i=0$, at true longitude $0$: $\mathbf{r}=(7000,0,0)$ km, $\mathbf{v}=(0,\sqrt{\mu/a},0)$ km/s, with $\epsilon=-\mu/(2a)$ verified to $10^{-12}$ relative error.
- **Eccentric inclined first-principles validation:** energy, angular-momentum magnitude, eccentricity-from-energy-&-$h$, and orbit equation checked against independent relationships.

## 8. Known Limitations

- **Two-body only:** no J2, drag, SRP, or third-body perturbations; no SGP4 yet (deferred to Phase 1B per ADR-002).
- **Inclination near $0$ or $\pi$:** even with the stable `atan2` formulation, inclinations below $\sim 10^{-8}$ rad round to $0$ in double precision (fundamental limit of the formulation).
- **Abstract inertial frame:** Phase 1A Cartesian outputs are frame-relative; no GCRS/J2000, TEME, ECEF, or ITRS binding (deferred to Phase 1B per ADR-008).
- **No hard-coded Vallado/GMAT benchmark values** yet (UD-6 open).

## 9. Numerical Methods (Phase 2)

### 9.1 Two-body universal-variable propagation

The universal anomaly $\chi$ is found by solving the Bate–Mueller–White
universal Kepler equation:

$$\sqrt{\mu}\,\Delta t = \frac{r_0 v_{r0}}{\sqrt{\mu}}\chi^2 C(z) + (1-\alpha r_0)\chi^3 S(z) + r_0\chi$$

where $\alpha = 2/r_0 - v_0^2/\mu$ (= $1/a$), $z = \alpha\chi^2$, and $C(z)$, $S(z)$
are the Stumpff functions:

$$C(z)=\begin{cases}(1-\cos\sqrt{z})/z & z>0\\ 1/2 & z=0\\ (\cosh\sqrt{-z}-1)/(-z) & z<0\end{cases}\qquad
S(z)=\begin{cases}(\sqrt{z}-\sin\sqrt{z})/z^{3/2} & z>0\\ 1/6 & z=0\\ (\sinh\sqrt{-z}-\sqrt{-z})/(-z)^{3/2} & z<0\end{cases}$$

State reconstruction uses the Lagrange coefficients:

$$f = 1-\frac{\chi^2}{r_0}C(z),\quad g = \Delta t-\frac{\chi^3}{\sqrt{\mu}}S(z),\quad
\mathbf{r}=f\mathbf{r}_0+g\mathbf{v}_0$$
$$\dot{f}=-\frac{\sqrt{\mu}\,\chi}{r\,r_0}(1-zS(z)),\quad \dot{g}=1-\frac{\chi^2}{r}C(z),\quad
\mathbf{v}=\dot{f}\mathbf{r}_0+\dot{g}\mathbf{v}_0$$

**Solver:** Newton iteration with a bisection fallback. Because
$f(0)=-\sqrt{\mu}\Delta t$, the root always lies beyond zero on the side given by
the sign of $\Delta t$; the bracket is therefore anchored at $\chi=0$ and grown
geometrically until the residual changes sign. Newton starts from whichever
bracket endpoint has the smaller residual, so a poor initial guess (notably for
hyperbolic orbits) cannot stall the solve.

**Convergence criteria:** the residual is deemed converged when
$|f(\chi)| \le 10^{-11}\max(|\chi^3S(z)|, |r_0\chi|, |\sqrt{\mu}\Delta t|)$, or
when the Newton step satisfies $|\Delta\chi| \le 10^{-12}\max(|\chi|,1)$.
Non-convergence raises a visible `ValueError`; it is never silently ignored.
Maximum 50 Newton iterations and 96 bracket-expansion steps.

**Gravity constant:** `EARTH_MU_KM3_S2 = 398600.4418 km^3/s^2`
(IERS/NASA GSFC). The SGP4 WGS-72 constant is never substituted.

### 9.2 SGP4 / TLE

- TLE parsing is fixed-column based (SATNUM, INTLDES, classification, epoch).
- Checksum validation covers columns 1–68 only; appended verification columns
  beyond column 69 are excluded.
- Epoch conversion uses the standard two-digit year convention (57–99 → 1900s,
  00–56 → 2000s) and fractional day-of-year.
- Propagation uses the astropy high-precision `jd1`/`jd2` pair rather than a
  collapsed single float, which was measured to reduce propagated position error
  by roughly three orders of magnitude (from $2\times10^{-5}$ km to $7\times10^{-9}$ km).
- Non-finite output with error code 0 is detected and raised as a decayed orbit.

### 9.3 Time systems

Built on `astropy.time.Time` and `TimeDelta`. No naive `datetime` arithmetic is
used for precision-sensitive propagation. Leap seconds come from the astropy
table; the split Julian Date uses astropy's `jd1`/`jd2` pair directly.

### 9.4 Reference frames

All transformations use `astropy.coordinates.TEME`, `GCRS` and `ITRS` with the
epoch carried by the input `FramedState`. Position and velocity are transformed
through `CartesianDifferential`. Missing or degraded IERS data is reported
explicitly rather than silently ignored.

## 10. Actual Test Results

| Suite | Tests | Result |
|-------|-------|--------|
| `tests/core/` (Phase 1A regression) | 79 | All pass |
| `tests/core/dynamics/` (Phase 4 force models) | 46 | All pass |
| `tests/propagation/test_two_body.py` | 19 | All pass |
| `tests/propagation/test_two_body_dop853.py` | 29 | All pass |
| `tests/propagation/test_sgp4.py` | 32 | All pass |
| `tests/propagation/test_numerical.py` (Phase 4 propagator) | 8 | All pass |
| `tests/propagation/test_perturbation_analysis.py` (Phase 4) | 5 | All pass |
| `tests/time/test_time_systems.py` | 33 | All pass |
| `tests/frames/test_transformations.py` | 20 | All pass |
| `tests/test_state.py` | 10 | All pass |
| `tests/mission/` (Phase 3) | 166 | All pass |
| **Total** | **447** | **0 failed, 0 skipped** |

- `pytest`, `ruff check`, and `ruff format --check` all clean.
- Tests require no network access; IERS auto-download is disabled (ADR-010).
- **666 of 667** published reference records are compared (the 667th is for a
  deliberately malformed element set that is rejected during parsing).
- Near-epoch SGP4 agreement: **367 records within one day, worst 8.1e-9 km**
  (= 8.1 micrometres).

## 11. Measured Numerical Errors


| Check | Measured error |
|-------|----------------|
| Two-body energy conservation (circular) | $2.5\times10^{-16}$ relative |
| Two-body angular-momentum conservation (elliptical) | $1.7\times10^{-15}$ relative |
| Two-body eccentricity-vector conservation (hyperbolic) | $6.2\times10^{-13}$ |
| TEME→GCRS→TEME round-trip | $9.1\times10^{-13}$ km |
| SGP4 vs published reference (position, ≤1 day span, worst of 367) | $8.1\times10^{-9}$ km |
| SGP4 vs published reference (velocity, ≤1 day span) | $<10^{-8}$ km/s |
| SGP4 vs published reference (long span, GOES 3.5 y) | $2.1\times10^{1}$ km (documented theory degradation) |


## 12. Mission Analysis (Phase 3)

### 12.1 Coordinate conventions

| Quantity | Convention |
|----------|------------|
| Position | kilometres (km) |
| Velocity | kilometres per second (km/s) |
| Time | seconds (s) |
| Angles | radians internally; degrees at the public interface |
| Geodetic latitude | relative to the **WGS-84 ellipsoid normal** |
| Geocentric latitude | relative to the Earth's centre; **a different quantity**, provided separately for testing |
| Longitude | normalised to the half-open interval `[-180, 180)` degrees |
| Azimuth | degrees **east of true north**: 0=N, 90=E, 180=S, 270=W |
| Elevation | degrees above the **local geometric horizon** |

Geodetic and geocentric latitude differ by up to about 0.2 degrees (largest near
45 deg latitude). The ground track returns the geodetic value and exposes the
geocentric one so tests can demonstrate they are not confused.

**International date line.** Longitude is normalised per-sample, so an
antimeridian crossing appears between consecutive samples as a sign change from
about -180 to about +180, not as a jump through zero. Callers needing a
continuous longitude must unwrap it.

### 12.2 Ground track

Propagation is performed by the existing engine (two-body universal-variable or
SGP4), the state is transformed to ITRS by the astropy frame graph, and the
ITRS Cartesian position is converted to geodetic latitude, longitude and height
by `astropy.coordinates.EarthLocation`. No Earth-fixed transformation is
implemented locally.

An **abstract** Phase 1A state cannot drive a ground track: it must first be
labelled with a real frame (TEME or GCRS). This prevents a GCRS/TEME
interpretation being silently invented.

### 12.3 Topocentric geometry

The station position is obtained from `EarthLocation.from_geodetic`. The line of
sight from the station to the spacecraft is projected onto an explicit local
East-North-Up basis and azimuth/elevation are derived from that projection:

    azimuth  = atan2(E, N)      normalised to [0, 360)
    elevation = atan2(U, hypot(E, N))
    slant_range = |r_sc - r_st|
    range_rate = -((r_sc - r_st) . (v_sc - v_st)) / slant_range

Range rate uses the **station's ITRS velocity** from Earth rotation
(`omega x r`), so a co-rotating (Earth-fixed) spacecraft has zero range rate
while an inertially fixed one does not.

**Range-rate sign convention.** `range_rate_km_s` is a **closing rate: positive
when the spacecraft is approaching the station** (slant range decreasing). It is
exactly `-d(slant_range)/dt`, evaluated in ITRS against the rotating station.
This is the aerospace/tracking convention and is deliberately *not* the
"positive = receding" convention some range-rate tables use; the sign is
therefore locked by dedicated tests for an approaching spacecraft (positive,
+2.0 km/s for a 2 km/s closing state) and a receding one (negative, -1.5 km/s).

**Assumption:** no atmospheric-refraction correction is applied. Elevation is the
geometric horizon elevation.

### 12.4 Access windows

Event times solve the elevation-mask equation `elevation(t) - mask = 0`:

- A coarse sampling grid brackets each crossing.
- Every crossing epoch is refined by **bisection** to the configured
  `event_tolerance_seconds` (default 1 ms). No event time is taken from the
  sample grid.
- The maximum-elevation instant is located by a deterministic golden-section
  search on the elevation itself, so no derivative of the elevation function is
  required.
- Reported quantities: AOS, LOS, max-elevation epoch/angle, slant range at
  maximum elevation, azimuth at AOS and LOS, and duration.

**Pedagogical note on event tolerance.** The event tolerance is the *solver's*
numerical convergence, not the physical accuracy of the prediction. The
physical accuracy is dominated by the propagation model and, for SGP4, the
element-set age, and is typically orders of magnitude worse than 1 ms.

**Detection resolution is a separate, coarser limit than event tolerance.**
A sign-change scan on a coarse grid steps straight *over* a pass whose rise and
set both fall inside one sampling interval: both endpoints are below the mask,
so no sign change appears and the pass is not merely mis-timed but entirely
absent. This was a confirmed defect found in audit; with a 60 s grid and a 75 deg
mask, a 90 deg overhead pass midway between samples was reported as zero access
windows.

The detector now subdivides, recursively, every interval whose endpoints are
both below the mask, down to `detection_resolution_seconds` (default: the
sampling interval, i.e. the previous behaviour). This makes the guarantee
unconditional:

> After recursive refinement every leaf interval is at most
> `detection_resolution_seconds` wide, or contains a sign change. Any
> above-mask excursion of duration `T >= detection_resolution_seconds`
> must therefore contain at least one grid point above the mask — were it
> entirely between two grid points, both would be below the mask, and the
> recursion would have subdivided their interval until it reached the
> resolution, leaving no room for an excursion that long.

    shortest reliably detectable pass duration = detection_resolution_seconds

This bound needs **no assumption about the elevation rate** — it is a statement
about the grid alone. The observed maximum elevation rate is still reported as a
diagnostic (`observed_elevation_rate_deg_s`), and a pass detected *below* the
guaranteed duration raises a warning saying so: such a pass was caught, but was
never guaranteed to be. Because event epochs are still bisection-refined,
tightening the detection resolution costs propagations but does not degrade the
reported crossing accuracy. Regression tests construct the hidden-pass case
directly (a 90 deg peak placed midway between two 60 s samples) and assert both
that the coarse grid reports nothing and that the refined grid recovers the
pass, matching an independent 1 s-grid analysis to 10 ms.

### 12.5 Eclipse prediction

Conical shadow geometry: the Sun is treated as an apparent disc and the Earth as
a sphere of radius `EARTH_SPHERE_RADIUS_KM = 6378.137` km. Let `D` be the
Earth-Sun distance, `x` the depth of the spacecraft *behind* the Earth centre,
and `rho` the perpendicular distance from the shadow axis.

    d_sun      = |Sun - spacecraft|
    along      = (Earth - spacecraft) . sun_unit        (< 0 sunlit, > 0 shadow)
    x          = max(along, 0)                          depth behind Earth
    rho        = |(Earth - spacecraft) x sun_unit|
    R_umbra(x) = R_earth - x * (R_sun - R_earth) / D
    R_pen(x)   = R_earth + x * (R_sun + R_earth) / D

Regimes: **umbra** when `rho < R_umbra(x)`; **penumbra** when
`rho < R_pen(x)`; otherwise **sunlight**.

Both `R_umbra` and `R_pen` **shrink linearly with depth**: the Earth's umbra is
a cone, not a cylinder, so at 7000 km altitude the umbra has already narrowed by
~32 km and the penumbra shell is only ~32 km wide. `R_umbra` is clamped at zero
at the apex.

**Sign convention, and the defect found in audit.** `along` is the projection of
the station-to-spacecraft vector onto the sunward unit vector: it is *negative*
for a spacecraft on the Sun-facing side and *positive* for one behind the Earth.
Phase 3 shipped with this test inverted (`along >= 0` returned sunlight), so a
satellite genuinely in umbra was reported `sunlit` and one in full daylight was
reported `umbra`. This is now fixed and locked by tests that place the spacecraft
explicitly in each regime analytically — Sun-facing, directly behind Earth,
inside the penumbral shell, outside the shadow entirely, and both sides of each
boundary — rather than trusting the implementation's own classification.

**Event times.** Both shadow-margin equations are solved inside every bracket
containing a transition. This matters because the penumbral shell for LEO is only
a few tens of kilometres thick: the spacecraft crosses it in a handful of
seconds, so coarse sampling reports sunlight directly next to umbra and only
solving both margins recovers the intermediate interval.

**Model limitations (documented, not corrected):**
- The Earth is modelled as a sphere; oblateness is not included.
- No atmospheric refraction, halo or limb darkening.
- The solar ephemeris is astropy's built-in `get_sun`; no external ephemeris is
  downloaded.
- **Annular (antumbral) shadow is out of scope.** The umbral apex lies at
  ~1.4e6 km, more than 30x geostationary radius, so no Earth orbit passes beyond
  it. Beyond the apex `R_umbra` is clamped to zero and the position is reported as
  penumbra rather than annular, which is unreachable for any Earth-orbiting
  spacecraft but would be wrong for a deep-space one.

### 12.6 Orbital events

| Event | Scalar function | Direction test |
|-------|-----------------|----------------|
| Ascending / descending node | `z(t) = 0` | ascending when `vz > 0`, descending when `vz < 0` |
| Perigee / apogee | `r . v = 0` | perigee when the radius is growing after the event, apogee when shrinking |

**Which equator defines a node?** The one belonging to the *analysis frame*, and
only that one. A TLE-driven analysis propagates in **TEME**, whose equator is the
true equator of date with polar motion removed; a state-driven analysis uses the
caller's frame, typically **ITRS**, whose equator is the rotating
polar-motion-corrected one. A node detected in TEME is therefore **not** a node in
ITRS: re-projecting the same epoch shifts the z = 0 surface by the polar-motion
amplitude — of order several metres at LEO, and larger than any event tolerance.
This is asserted by a regression test that re-projects a detected TEME node into
ITRS and checks the shift exceeds 1e-6 km, i.e. it is metres, not float noise.
The right ascension of the ascending node is deliberately **not** reported,
because it is frame-dependent; a caller needing RA must recompute it in the frame
they intend. The frame actually used is recorded in
`OrbitalEvents.provenance.reference_frame`, and the event position and velocity
vectors are expressed in that same frame.

A node's residual `z` is zero only to the event tolerance multiplied by the
along-track speed: the solver refines the *epoch*, not the residual, so
`|z| <= event_tolerance * |vz|`. Tests allow 0.1 km for this (10 ms at 10 km/s).

Event epochs are refined by bisection to the configured tolerance. Classification
is decided at the refined epoch, not at the sampled epoch.

Degenerate cases are reported as absent rather than manufactured:
- Circular orbits produce no perigee or apogee events.
- Hyperbolic trajectories produce a perigee but no apogee.
- A tangential touch where the radial velocity is zero without a strict sign
  change is still detected via a zero-inclusive bracket test.

### 12.7 Reference conventions used in mission tests

| Reference | Used for |
|-----------|----------|
| Analytical circular-orbit radius and speed | Equatorial ground track |
| WGS-84 geodetic conversion of known station coordinates | Station definition |
| Explicit ENU construction anchored at the station | Azimuth quadrants, horizon, overhead |
| 3-4-5 distance construction | Slant range |
| Analytic line-of-sight closing rate | Range-rate sign and magnitude |
| Independent conical-shadow vector algebra | Eclipse regime classification |
| Period and node spacing geometry | Node and radial event timing |
| $a(1-e)$, $a(1+e)$ | Perigee / apogee radii |

## 14. Numerical Propagation (Phase 4)

### 14.1 Numerical propagator

The Phase 4 numerical propagator (``orbitops.core.propagation.numerical``) integrates
the Cartesian equations of motion

    dr/dt = v
    dv/dt = a_total = sum of force-model accelerations

using ``scipy.integrate.solve_ivp`` with the DOP853 method in the GCRS frame.

Validation
----------
- **Central gravity only:** numerical propagation matches the independent
  universal-variable two-body propagator (which shares no code with the DOP853
  integrator) to better than 1e-4 km over 30-minute arcs, and to the DOP853
  reference at the integrator tolerance.
- **Forward/backward round-trip:** propagating forward then backward returns to
  the initial state to better than 1e-3 km over 30-minute arcs.
- **Integration failure handling:** a non-successful solver status is reported
  in the result and never silently accepted.
- **GCRS frame enforcement:** non-GCRS states (TEME, ITRS, abstract) are
  rejected with a descriptive error.

### 14.2 Force models

Each force model is validated independently against an independent analytical
reference computed with plain arithmetic (not the model under test):

- **Central gravity:** magnitude ``mu / r^2`` directed inward; singular at the
  Earth centre.
- **J2:** equatorial, polar and inclined configurations match the published
  closed-form vector equation; the frame transform (GCRS -> ITRS -> GCRS)
  preserves the acceleration as a free vector.
- **Atmospheric drag:** zero drag for zero effective area; acceleration opposes
  the relative atmospheric velocity; scales linearly with density, drag
  coefficient and area-to-mass; out-of-range altitudes are rejected.
- **Solar radiation pressure:** magnitude ``P * Cr * (A/m) * (AU/d)^2 * eta``,
  directed away from the Sun; inverse-square scaling; full umbra yields zero
  direct SRP; zero coefficient yields zero acceleration.
- **Third-body gravity:** differential (tidal) form with the Earth-origin term
  subtracted; Sun and Moon contributions verified against independent vector
  references.

### 14.3 Perturbation analysis

``orbitops.core.propagation.perturbation.compare_trajectories`` compares two
trajectories and reports position/velocity differences, classical element
variations (with None for circular/equatorial singularities), specific energy
and angular momentum differences. It is used to confirm that:
- adding J2 produces a nonzero secular RAAN drift for inclined orbits;
- adding drag decreases specific orbital energy;
- adding Sun third-body gravity produces a nonzero trajectory difference;
- the total acceleration equals the sum of the individual force contributions.

## 15. Known Limitations

### 15.1 UT1 / Earth-orientation data
- **Coverage is finite and now enforced.** Epochs outside the installed IERS
  table's coverage are rejected rather than extrapolated (§3.1).
- **IERS table epoch coverage.** The installed `astropy-iers-data` release
  contains definitive values to 2026-11-19 and predictions to 2027-11-26.
  Current Earth-orientation data requires updating that package.
- **Predicted UT1 carries no accuracy guarantee.** Epochs in the predicted window
  are accepted and flagged `"predicted"` so the caller can judge fitness.
- **Pre-1972 epochs** produce ERFA "dubious year" notices because the leap-second
  table does not extend that far back. They also fall outside IERS coverage and
  are rejected for UT1.

### 15.2 Two-body propagation
- **Very hyperbolic orbits exceed the universal-variable formulation.** A
  propagation requiring a universal anomaly whose squared magnitude exceeds the
  double-precision range of the hyperbolic Stumpff functions (~700) raises a
  descriptive `ValueError` instead of an opaque overflow. This is a limit of the
  *formulation*, not the physics: the independent DOP853 reference propagates such
  cases successfully.
- **J2, drag, SRP and third-body perturbations are not implemented.** The two-body
  propagator is restricted to a point-mass Earth.

### 15.3 SGP4
- **TLE predictions are mean-element fits.** Accuracy degrades away from the
  element-set epoch; `SGp4Result` reports `tle_offset_seconds` and `age_days()`
  so the caller can judge fitness. They are not operational ephemerides.
- **Measured span-dependent divergence from the published reference.** Within one
  day of the epoch, agreement is 8.1e-9 km (8.1 micrometres). Records propagated
  further — in
  practice the single deep-space element set the verification file runs for
  ~3.5 years — diverge up to **20.6 km**, growing monotonically with span. This
  is SGP4 theory degradation at resonance crossings, not a wrapper defect; it is
  measured, bounded by a test and documented rather than hidden.
- **Frame transformations with high-precision accuracy depend on astropy's IERS
  handling** and share its limitations.

## 16. Unresolved Technical Decisions

- **UD-5:** Define exact acceptance tolerances for atmospheric drag models once added (deferred per ADR-006).
- **UD-6:** Select a Vallado *textbook* benchmark and GMAT comparison for COE↔Cartesian and numerical propagation (no such comparison has been performed yet).
- **UD-7:** Decide whether to validate the two-body propagator against GMAT or JPL Horizons. Not performed; the DOP853 independent integration is the numerical benchmark.

## 17. Batch Orbit Determination (Phase 6)

### 17.1 Measurement-model validation

Synthetic truth is propagated with the existing two-body propagator, and
measurements are generated through an independent geometry path that does not
call the estimation measurement model:

- the station GCRS state comes from transforming its ITRS position with zero
  ITRS velocity;
- range and closing rate come directly from the GCRS line of sight and relative
  inertial velocity;
- azimuth and elevation come from projecting the ITRS line of sight onto the
  mission ENU basis.

Against that reference, the production model is checked for: known range,
closing and receding range-rate sign, the station Earth-rotation velocity
contribution (hundreds of m/s in LEO), azimuth quadrants 0/90/180/270 degrees,
overhead/horizontal/below-horizon elevation, multiple stations at one epoch,
and rejection of coincident station/spacecraft geometry and non-GCRS states.

Azimuth residuals are checked across the 0/2*pi branch cut in both directions;
all other residuals are predicted minus observed.

### 17.2 Estimation validation

Noise-free recovery is checked for circular, eccentric and inclined orbits with
one and three stations, using range only, range-rate only, angles only and all
four types combined, with small and large initial-state errors. Forward-only
and backward-only arcs relative to the reference epoch are covered.

Seeded Gaussian noise uses `numpy.random.default_rng` with explicit seeds. A
four-seed Monte Carlo checks each estimate and the sample mean against the
reported covariance with a deliberately generous Mahalanobis gate, and checks
that different seeds produce genuinely different estimates while identical
inputs reproduce identical results.

No observation is removed or modified; a deliberate 50-sigma outlier is
retained, reported in `large_standardized_residual_ids`, and accompanied by a
warning.

### 17.3 Covariance and observability validation

- An identity Jacobian yields a diagonal covariance equal to the squared
  parameter scales.
- A rank-deficient Jacobian returns no covariance and a `rank_deficient`
  warning.
- Symmetry, positive semidefiniteness and position-velocity cross terms are
  checked directly.
- A single-epoch, range-only geometry with six stations is confirmed to be rank
  deficient.
- Short-arc and single-measurement-type warnings are exercised.
- The condition number and all singular values are reported and serialised.

### 17.4 Propagation validation

With central gravity as the only force model, the two-body and DOP853 fits of
the same data agree to better than 1e-2 km and 1e-5 km/s in the tests (measured
differences are far smaller). A deterministic radial perturbation is added to
prove that the estimator honours its configured force models: the perturbed fit
recovers truth with a near-zero weighted residual, while a two-body fit of the
same data leaves a weighted residual more than three orders of magnitude larger
and a displaced state. The tests never require identical estimates from
different physics. J2 is not used in a full batch fit because its
Earth-orientation transformation costs tens of milliseconds per force
evaluation; J2 itself is validated by the Phase 4 force-model suite.

### 17.5 Failure handling

The suite rejects propagation failure, non-GCRS initial states, mismatched
reference epochs, non-positive tolerances or iteration budgets, conflicting
station definitions, duplicate observation IDs, invalid measurement values and
sigmas, and observation epochs outside IERS coverage. Non-convergence returns a
result with `converged=False`, no covariance and explicit warnings rather than
raising or fabricating success.

## 18. Sequential Orbit Determination with EKF (Phase 7)

### 18.1 Variational state-transition matrix

The EKF propagates covariance using integrated variational equations rather
than finite differences of the propagation map:

    ẋ = f(x, t)
    Ṗ = A(t)P + PA(t)ᵀ + G Qa Gᵀ,   Φ(t₀) = I₆

where `A(t) = ∂f/∂x` is the dynamics Jacobian. For two-body (central gravity)
dynamics, `A` is computed analytically:

    d(accel)/dr = -mu * (I/|r|³ - 3·r·rᵀ/|r|⁵)

For perturbed force models (J2, drag, SRP, third-body), state-scaled central
finite differences are used since analytical derivatives are not available.

Validation: The integrated STM is compared against independent finite-difference
perturbations of the propagation map.

### 18.2 Process-noise covariance

Continuous white-acceleration noise with spectral density `Qa` [km²/s³]:

    Q̇ = A Q + Q Aᵀ + G Qa Gᵀ,   Q(t₀) = 0

The discrete covariance `Qd` integrated over step `dt` (for A = 0, constant
velocity):

    Qd = [[dt³/3 ⋅ Qa,   dt²/2 ⋅ Qa],
          [dt²/2 ⋅ Qa,   dt     ⋅ Qa]]

Position-velocity cross-covariance `dt²/2 ⋅ Qa` is included. Positive
semidefinite by construction; zero when `Qa = 0`.

### 18.3 Simultaneous measurement stacking

Observations at the same epoch are stacked into a single Kalman update:
- Innovation vectors concatenated: `y = [y₁; y₂; ...]`
- Jacobians stacked vertically: `H = [H₁; H₂; ...]`
- Block-diagonal measurement covariance: `R = diag(R₁, R₂, ...)`
- Single update: `K = P Hᵀ (H P Hᵀ + R)⁻¹`

### 18.4 DOP853 propagation backend

The `NumericalPropagation` backend supports DOP853 integration with
`CentralGravity`, `J2`, and other force models. A wrapper fix in
`NumericalPropagator.propagate()` correctly handles `scipy.integrate.solve_ivp`
output when `solution.y` is returned as a 1D array (single output point)
rather than a 2D array (multiple output points).

### 18.5 Covariance stability

- Joseph-form covariance update: `P⁺ = (I-KH)P⁻(I-KH)ᵀ + KRKᵀ`
- Symmetrization: `P ← 0.5(P + Pᵀ)`
- PSD projection: eigenvalue clipping at zero via `eigh` decomposition
- All covariances verified PSD and symmetric in tests

### 18.6 Monte Carlo validation

Deterministic Monte Carlo campaigns use `numpy.random.default_rng` with explicit
seeds (42 for NIS consistency, 123 for state convergence). NIS values are
checked against chi-square consistency bounds (95% confidence, 1 degree of
freedom for scalar measurements). NEES is computed when truth is available.
