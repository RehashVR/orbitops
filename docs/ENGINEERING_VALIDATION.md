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

## 3. Reference Tools

- **NASA GMAT (General Mission Analysis Tool):** Primary open-source reference for numerical orbit propagation, coordinate transformations, and maneuver $\Delta v$ (Phase 1B+).
- **Vallado's *Fundamentals of Astrodynamics and Applications*, 4th ed.:** Textbook analytical relationships and test cases for COE $\leftrightarrow$ Cartesian, two-body motion, and orbital elements.
- **Bate, Mueller & White, *Fundamentals of Astrodynamics*:** Independent reference for two-body orbital relationships.
- **Skyfield / JPL Horizons:** Reference for ephemeris and SGP4 validation (Phase 1B+).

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

## 9. Actual Test Results (Phase 1A)

- **79 tests passed**, 0 failed, 0 skipped.
- `pytest`, `ruff check`, and `ruff format --check` all clean.

## 10. Unresolved Validation Decisions

- **UD-5:** Define exact acceptance tolerances for atmospheric drag models once added in Phase 4 (deferred per ADR-006).
- **UD-6:** Select specific Vallado/GMAT benchmark values and final tolerance thresholds for Phase 1A COE↔Cartesian comparisons.
