# Lambert Targeting

Solve the Lambert boundary-value problem: find the transfer orbit between two position vectors in a given time of flight.

## Input

- Departure position vector r1 [km]
- Arrival position vector r2 [km]
- Time of flight [seconds]
- Short-way vs long-way solution

## Output

- Departure velocity [km/s]
- Arrival velocity [km/s]
- Delta-v 1 and Delta-v 2 [km/s]
- Total delta-v [km/s]
- Provenance

## CLI

```bash
orbitops maneuver design --config config.json --transfer_type lambert
```
