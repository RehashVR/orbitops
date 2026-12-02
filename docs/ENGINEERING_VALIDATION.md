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

### 3.1 Two-body propagation
- **Analytical closed-form references:** circular-orbit radius/velocity relations, orbital-period return, vis-viva equation at apoapsis/periapsis.
- **Bate, Mueller & White, *Fundamentals of Astrodynamics*:** Independent reference for two-body orbital relationships.
- **Conservation invariants:** specific orbital energy $\epsilon$, specific angular
  momentum $\mathbf{h}$, and the eccentricity vector $\mathbf{e}_{vec}$.

### 3.2 SGP4 / TLE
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

### 3.3 Coordinate frames
- **Astropy 8.0.3** native `TEME`, `GCRS` and `ITRS` frames and their
  transformation graph (ADR-009). No custom frame mathematics.
- **Independent physical checks:** Earth-rotation rate recovered from a
  stationary-in-TEME velocity transformation; sidereal rotation over one hour;
  GCRS and TEME confirmed **not** interchangeable.

### 3.4 Other references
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

## 11. Actual Test Results

| Suite | Tests | Result |
|-------|-------|--------|
| `tests/core/` (Phase 1A regression) | 79 | All pass |
| `tests/propagation/test_two_body.py` | 19 | All pass |
| `tests/propagation/test_sgp4.py` | 27 | All pass |
| `tests/time/test_time_systems.py` | 24 | All pass |
| `tests/frames/test_transformations.py` | 20 | All pass |
| `tests/test_state.py` | 10 | All pass |
| **Total** | **179** | **0 failed, 0 skipped** |

- `pytest`, `ruff check`, and `ruff format --check` all clean.
- Tests require no network access; IERS auto-download is disabled (ADR-010).

### 11.1 Measured numerical errors

| Check | Measured error |
|-------|----------------|
| Two-body energy conservation (circular) | $2.5\times10^{-16}$ relative |
| Two-body angular-momentum conservation (elliptical) | $1.7\times10^{-15}$ relative |
| Two-body eccentricity-vector conservation (hyperbolic) | $6.2\times10^{-13}$ |
| TEME→GCRS→TEME round-trip | $9.1\times10^{-13}$ km |
| SGP4 vs published reference (position, worst case) | $<10^{-6}$ km (typically $7\times10^{-9}$ km) |
| SGP4 vs published reference (velocity, worst case) | $<10^{-6}$ km/s |

## 12. Known Limitations

- **UT1 beyond the IERS prediction range is extrapolated, not flagged.** Astropy
  continues to produce values at epochs where no predicted Earth-orientation
  parameters exist. Such values carry no accuracy guarantee and are not detected
  as out-of-range.
- **SGP4 TLE predictions are mean-element fits.** Accuracy degrades away from the
  element-set epoch; `SGp4Result` reports `tle_offset_seconds` and `age_days()`
  so the caller can judge fitness. They are not operational ephemerides.
- **IERS table epoch coverage.** The bundled `astropy-iers-data` release contains
  final values to roughly 2026-10 and predictions beyond. Current
  Earth-orientation data requires updating that package.
- **Pre-1972 epochs** produce ERFA "dubious year" notices because the leap-second
  table does not extend that far back; time-scale treatment at such epochs is
  approximate.
- **J2, drag, SRP and third-body perturbations are not implemented.** The two-body
  propagator is restricted to a point-mass Earth.
- **Frame transformations with high-precision accuracy depend on astropy's IERS
  handling** and share its limitations.

## 13. Unresolved Validation Decisions

- **UD-5:** Define exact acceptance tolerances for atmospheric drag models once added (deferred per ADR-006).
- **UD-6:** Select a Vallado *textbook* benchmark and GMAT comparison for COE↔Cartesian and numerical propagation (no such comparison has been performed yet).
- **UD-7:** Decide whether to validate the two-body propagator against GMAT or JPL Horizons. Not performed; no claim is made.
