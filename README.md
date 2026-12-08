# malkus

`malkus` is a Python library for creating time-varying winds, event footprints,
and wind and minimum sea-level pressure return-period maps from tropical-cyclone
track catalogues.

## Installation

Install Pixi, then run `pixi install` from the repository root. [Pixi installation](https://pixi.prefix.dev/)

## Extended documentation

- Wind fields, footprints, return-period maps, and calibration workflows. [Usage guide](docs/usage.md)
- Equations and modelling assumptions. [Modelling method](docs/method.md)
- Library structure and execution paths. [Implementation guide](docs/implementation.md)
- Gradient-height fitting, settings, and diagnostics. [Calibration guide](docs/calibration.md)

## Development

The project supports Python 3.12 and newer. Run the tests with `pixi run python -m pytest -q tests`.
