# Installation

OrbitOps is a Python 3.12+ package distributed as a wheel and source
distribution. It uses [`uv`](https://docs.astral.sh/uv/) for environment
management and dependency locking, and [`uv_build`](https://github.com/astral-sh/uv-build)
as its build backend.

## Supported Python version

- Python 3.12 or later (`requires-python = ">=3.12"` in `pyproject.toml`).

## Required installation tools

- [uv](https://docs.astral.sh/uv/getting-started/installation/) — environment
  and dependency management.
- For building distributions manually: `uv build` (build backend: `uv_build`).

## Environment creation

Create an isolated environment for OrbitOps:

```bash
uv venv --python 3.12 .venv
```

Activate it:

- PowerShell: `.venv\Scripts\Activate.ps1`
- Bash/Zsh: `source .venv/bin/activate`

## Dependency installation

Install runtime dependencies plus development tooling (pytest, ruff):

```bash
uv sync --all-groups
```

This installs:

- Runtime: `astropy>=8.0.3`, `numpy>=2.5.5`, `scipy>=1.18.1`, `sgp4>=2.27`
- Dev: `pytest>=9.2.0`, `ruff>=0.17.6`

The exact versions are pinned in `uv.lock`.

## Standard package installation

Install OrbitOps from the local source tree (editable, recommended for
development):

```bash
uv sync --all-groups
```

With `src/` layout, the package is importable as:

```python
import orbitops
from orbitops.core import FramedState, TwoBodyPropagator
from orbitops.estimation import ExtendedKalmanFilter, BatchLeastSquaresEstimator
from orbitops.maneuver import hohmann_transfer, lambert
from orbitops.mission import ground_track, AccessWindowCalculator
```

## Building and installing a distribution

Build wheel and source distribution:

```bash
uv build
```

This produces `dist/orbitops-0.1.0-py3-none-any.whl` and
`dist/orbitops-0.1.0.tar.gz`.

Install the built wheel into any environment:

```bash
uv pip install dist/orbitops-0.1.0-py3-none-any.whl
```

Or with pip directly:

```bash
pip install dist/orbitops-0.1.0-py3-none-any.whl
```

## Running the test suite

Execute the full regression suite:

```bash
uv run pytest tests/ -ra -q
```

The complete suite contains 811 tests and takes approximately 87 minutes.

Run quality checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

## Basic package import verification

From any environment where OrbitOps is installed:

```bash
python -c "import orbitops; print(orbitops.__version__)"
```

Expected output: `0.1.0`.

## CLI entry point verification

Installing OrbitOps also installs the `orbitops` console script. Verify it:

```bash
orbitops --help
orbitops --version
```

Expected output: usage information and `orbitops 0.1.0`, respectively.

## Version

Current package version: `0.1.0` (declared in `pyproject.toml` and
`src/orbitops/__init__.py`).
