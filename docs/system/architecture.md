# System Architecture

OrbitOps enforces a strict separation between deterministic numerical computation and AI-assisted reasoning.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              Presentation Layer                             │
│         CLI (orbitops)  |  MCP Server (orbitops-mcp)        │
└─────────────────────────────────────────────────────────────┘
                          │
                          v
┌─────────────────────────────────────────────────────────────┐
│              Application Service Layer                      │
│  mission_analyze  |  maneuver_design  |  orbit_estimate     │
│                   |                   |  orbit_smooth       │
└─────────────────────────────────────────────────────────────┘
                          │
                          v
┌─────────────────────────────────────────────────────────────┐
│              Astrodynamics Core Engine                      │
│  Propagation  |  Frames  |  Time  |  Maneuvers  | Mission   │
│  Estimation   |  Smoothing                                       │
└─────────────────────────────────────────────────────────────┘
```

## Layer Responsibilities

### Astrodynamics Core

Pure numerical functions with explicit units and reference frames. Stateless. Zero external network or LLM dependencies.

### Application Services

Composes core functions into mission-level workflows. Validates physical bounds. Attaches provenance to every result.

### Presentation Layer

- **CLI**: Deterministic command-line interface for scripting and batch runs
- **MCP Server**: stdio transport for AI agent integration

## Data Flow

1. User input → CLI or MCP tool
2. Input validation via Pydantic schemas
3. Service layer invocation
4. Deterministic computation in core engine
5. Structured JSON output with provenance
