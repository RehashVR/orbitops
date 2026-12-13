# OrbitOps

**Deterministic astrodynamics and satellite mission analysis for aerospace engineering.**

OrbitOps is a Python package for deterministic orbital mechanics and satellite mission analysis. It provides a testable, reproducible computational core for orbit propagation, coordinate transformations, mission analysis, maneuver design, and orbit determination — with command-line and Model Context Protocol (MCP) interfaces for AI-agent workflows.

> **Educational and engineering analysis platform.** OrbitOps is **not** flight-qualified, certified for operational satellite command-and-control, or intended for safety-critical spacecraft operations.

## What OrbitOps Does

OrbitOps pairs deterministic astrodynamics computation with structured tool interfaces so that engineers and AI agents can invoke verified numerical tools without performing aerospace calculations themselves.

| Capability | Status | Details |
|------------|--------|---------|
| Orbit propagation | Implemented | Two-body universal-variable, SGP4/TLE, numerical DOP853 with composable force models (central gravity, J2, drag, SRP, third-body) |
| Coordinate transformations | Implemented | TEME, GCRS, ITRS reference-frame transformations |
| Time systems | Implemented | UTC, TAI, TT, UT1 with leap seconds and IERS enforcement |
| Framed states | Implemented | State vectors with explicit frame, epoch, model, and provenance |
| Ground track | Implemented | Geodetic latitude/longitude/altitude on WGS-84 ellipsoid |
| Ground-station access | Implemented | AOS/LOS, max elevation, azimuths, slant range, duration |
| Eclipse prediction | Implemented | Sunlight / penumbra / umbra intervals |
| Orbital events | Implemented | Ascending/descending node, perigee, apogee |
| Maneuver design | Implemented | Hohmann, bi-elliptic, plane change, Lambert targeting |
| Delta-v budgeting | Implemented | Impulsive delta-v and propellant estimation |
| Maneuver sequences | Implemented | Coast + burn + mass depletion execution |
| Batch orbit determination | Implemented | Weighted least squares from ground-station observations |
| Covariance & observability | Implemented | SVD of weighted Jacobian |
| Sequential EKF | Implemented | NIS/NEES diagnostics, Joseph-form covariance |
| Sequential UKF | Implemented | Sigma-point validation |
| RTS smoothing | Implemented | EKF and UKF fixed-interval smoothing |
| CLI (`orbitops`) | Implemented | `mission analyze`, `maneuver design`, `orbit estimate`, `orbit smooth` |
| MCP server (`orbitops-mcp`) | Implemented | stdio transport, 4 tools, JSON schemas |
| AI copilot / LLM integration | Planned | Deferred — no LLM dependencies |
| FastAPI / HTTP API | Planned | Deferred |
| Web dashboard | Planned | Deferred |

## Quick Start

### Installation

Install from PyPI (production):

```bash
uv pip install rehashvr-orbitops
```

Or with pip directly:

```bash
pip install rehashvr-orbitops
```

Install from TestPyPI (development):

OrbitOps shares its Python import namespace (`orbitops`) and CLI command name (`orbitops`) with an unrelated distribution on PyPI. Always install in a **dedicated virtual environment** to avoid conflicts.

Install runtime dependencies from production PyPI, then install OrbitOps from TestPyPI without dependencies:

```bash
uv pip install 'astropy>=8.0.3' 'mcp>=2.3.0' 'numpy>=2.5.5' 'pydantic>=2.12.0' 'scipy>=1.18.1' 'sgp4>=2.27'
uv pip install --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: rehashvr-orbitops
```

Do not combine the two indexes using `--extra-index-url`.

Install from GitHub Release:

```bash
pip install https://github.com/RehashVR/orbitops/releases/download/v1.0.0/orbitops-1.0.0-py3-none-any.whl
```

Or build from source:

```bash
git clone https://github.com/RehashVR/orbitops.git
cd orbitops
uv venv --python 3.12 .venv
source .venv/bin/activate
uv sync --all-groups
```

### Verify the Installation

```bash
orbitops --help
orbitops --version
orbitops-mcp       # starts the MCP server on stdio; Ctrl-C to stop
```

Expected output: usage information and `orbitops 1.0.1`.

### Import Verification

```bash
python -c "import orbitops; print(orbitops.__version__)"
```

Expected output: `1.0.1`.

## Documentation

| Document | Description |
|----------|-------------|
| [Installation](installation.md) | Python version, environment creation, dependency installation, package build, test suite |
| [CLI Guide](cli-guide.md) | Command-line interface reference, configuration schemas, example commands |
| [MCP Integration Guide](mcp-guide.md) | MCP server reference, tool schemas, input/output examples, error behavior |
| [System Architecture](system/architecture.md) | Modular architecture, component responsibilities, data flow |
| [Engineering Validation](system/engineering-validation.md) | Mathematical validation strategy and reference tools |
| [Project Scope](system/project-scope.md) | Functional and non-functional requirements, MVP boundaries |
| [Release History](releases/history.md) | v1.0.0 release notes and release history |

## Repository

OrbitOps is developed on GitHub:

- **Repository:** https://github.com/RehashVR/orbitops
- **Documentation:** https://rehashvr.github.io/orbitops/
- **Releases:** https://github.com/RehashVR/orbitops/releases
- **Issues:** https://github.com/RehashVR/orbitops/issues

## License

OrbitOps is licensed under the [Apache License, Version 2.0](about/license.md).

Copyright 2026 RehashVR

## Safety Disclaimer

OrbitOps is provided for educational and engineering analysis purposes only. It is **not** flight-qualified, certified for operational satellite command-and-control, or intended for safety-critical spacecraft operations. TLE-derived predictions are mean-element fits, not precise operational ephemerides.
