"""Vertical reference levels and shared wind defaults."""

from enum import StrEnum

import numpy as np


class WindLevel(StrEnum):
    """Vertical level of wind speeds, independent of their reference frame."""

    SURFACE = "surface"
    GRADIENT = "gradient"


DEFAULT_SURF_TO_GRAD = 1 / 0.85

# Calibrated value for Eastern Caribbean, 2026-12-4
# Minimised mean error between NOAA ISD obs and modelled winds for storms since 2001
DEFAULT_GRADIENT_HEIGHT_M = 226.0


def validate_surf_to_grad(surf_to_grad: float) -> None:
    """Validate the surface-to-gradient multiplier ``Vgradient / Vsurface``."""

    if not np.isfinite(surf_to_grad) or surf_to_grad < 1:
        raise ValueError("surf_to_grad must be finite and at least 1 (Vgradient / Vsurface)")
