# Propellant Estimation

Propellant consumption is computed using the Tsiolkovsky rocket equation:

```
m_prop = m_dry * (exp(delta_v / (Isp * g0)) - 1)
```

## Input

- Initial spacecraft mass [kg]
- Specific impulse [seconds]
- Dry mass limit [kg] (optional)
- Delta-v budget [km/s]

## Output

- Propellant consumed [kg]
- Final mass [kg]
- Propellant budget breakdown

## CLI

```bash
orbitops maneuver design --config config.json --transfer_type sequence --propellant_model
```
