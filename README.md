# malkus

`malkus` is a Python library for creating time-varying winds, event footprints,
along with maximum wind and minimum pressure return-period maps from tropical-cyclone
track catalogues.

## Installation

Install Pixi, then run `pixi install` from the repository root. [Pixi installation](https://pixi.prefix.dev/)

## Documentation

- [Methodology](docs/method.md): Equations and modelling assumptions.
- [Usage guide](docs/usage.md): Wind fields, footprints, return-period maps, and calibration workflows.
- [Calibration guide](docs/calibration.md): Gradient-height fitting, settings, and diagnostics.
- [Implementation](docs/implementation.md): Library structure, functions and execution paths.

## Development

The project supports Python 3.12 and newer. Run the tests with `pixi run python -m pytest -q tests`.