# Known Limitations

OrbitOps is an educational and engineering analysis platform with the following limitations:

## Platform Limitations

- **Not flight-qualified**: Not certified for operational satellite command-and-control
- **Not for safety-critical operations**: Not intended for safety-critical spacecraft operations
- **Single-satellite only**: No constellation scheduling or multi-satellite analysis
- **Stdio transport only**: MCP server uses stdio; no HTTP, FastAPI, or network transport
- **No LLM integration**: No AI copilot, LLM orchestration, or model provider dependencies

## Prediction Limitations

- **TLE predictions**: Mean-element fits, not precise operational ephemerides
- **UT1 coverage**: Rejected rather than extrapolated when outside IERS table coverage
- **Two-body propagation**: Simplified dynamics; high-eccentricity or high-altitude orbits may need numerical propagation
- **SGP4 limitations**: Mean-element fit; accuracy degrades over time from epoch

## Future Capabilities (Planned, Not Implemented)

- Web dashboard
- Cloud infrastructure
- Additional astrodynamics algorithms (J3+, NRLMSIS, finite-burn, low-thrust)
- LLM provider selection / AI copilot
- FastAPI HTTP API
