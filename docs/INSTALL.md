# Installation

OrbitOps is a Python 3.12+ package distributed as a wheel and source
distribution. It uses [`uv`](https://docs.astral.sh/uv/) for environment
management and dependency locking, and [`uv_build`](https://github.com/astral-sh/uv-build)
as its build backend.

The package is distributed on PyPI as `rehashvr-orbitops`. TestPyPI is
available as a development channel.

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

- Runtime: `astropy>=8.0.3`, `mcp>=2.3.0`, `numpy>=2.5.5`, `pydantic>=2.12.0`, `scipy>=1.18.1`, `sgp4>=2.27`
- Dev: `pytest>=9.2.0`, `ruff>=0.17.6`

The exact versions are pinned in `uv.lock`.

## Package installation

The package is distributed on PyPI as `rehashvr-orbitops`. TestPyPI is
available as a development channel.

### Install from PyPI (production)

```bash
uv pip install rehashvr-orbitops
```

Or with pip directly:

```bash
pip install rehashvr-orbitops
```

### Install from TestPyPI (development)

OrbitOps shares its Python import namespace (`orbitops`) and CLI command name (`orbitops`) with an unrelated distribution on PyPI. Always install in a **dedicated virtual environment** to avoid conflicts.

Install runtime dependencies from production PyPI, then install OrbitOps from TestPyPI without dependencies:

```bash
uv pip install 'astropy>=8.0.3' 'mcp>=2.3.0' 'numpy>=2.5.5' 'pydantic>=2.12.0' 'scipy>=1.18.1' 'sgp4>=2.27'
uv pip install --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: rehashvr-orbitops
```

Do not combine the two indexes using `--extra-index-url`.

### Install from GitHub Release

Download the wheel from
https://github.com/RehashVR/orbitops/releases and install it:

```bash
uv pip install https://github.com/RehashVR/orbitops/releases/download/v1.0.0/orbitops-1.0.0-py3-none-any.whl
```

Or with pip directly:

```bash
pip install https://github.com/RehashVR/orbitops/releases/download/v1.0.0/orbitops-1.0.0-py3-none-any.whl
```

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

This produces `dist/rehashvr_orbitops-1.0.1-py3-none-any.whl` and
`dist/rehashvr_orbitops-1.0.1.tar.gz`.

Install the built wheel into any environment:

```bash
uv pip install dist/rehashvr_orbitops-1.0.1-py3-none-any.whl
```

Or with pip directly:

```bash
pip install dist/rehashvr_orbitops-1.0.1-py3-none-any.whl
```

## Running the test suite

Execute the full regression suite:

```bash
uv run pytest tests/ -ra -q
```

The complete suite contains 871 tests.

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

Expected output: `1.0.1`.

## CLI entry point verification

Installing OrbitOps also installs the `orbitops` console script. Verify it:

```bash
orbitops --help
orbitops --version
```

Expected output: usage information and `orbitops 1.0.1`, respectively.

## MCP entry point verification

Installing OrbitOps also installs the `orbitops-mcp` console script. Verify it:

```bash
orbitops-mcp
```

The server starts on stdio transport and waits for MCP client connections. Use Ctrl-C to stop.

## Version

Current package version: `1.0.1` (declared in `pyproject.toml` and
`src/orbitops/__init__.py`).

## Distribution name

The distribution is available on PyPI as `rehashvr-orbitops`. TestPyPI is
available as a development channel. The Python import namespace remains
`orbitops`, and the console scripts are `orbitops` and `orbitops-mcp`.
