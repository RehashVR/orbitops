# Maneuver Sequences

Execute a sequence of impulsive maneuvers with coast propagation between burns.

## Input

- Initial state (position, velocity, frame, epoch)
- Maneuver list (delta-v vector, epoch, frame)
- Initial and final epochs
- Coast propagation model
- Optional propellant model

## Output

- Final state (position, velocity, frame, epoch)
- Maneuver records (epoch, delta-v, magnitude)
- Total delta-v [km/s]
- Propellant consumption [kg] (if enabled)
- Final mass [kg] (if enabled)

## CLI

```bash
orbitops maneuver design --config config.json --transfer_type sequence
```
