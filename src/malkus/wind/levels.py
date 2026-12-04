"""Vertical reference levels and the surface-to-gradient wind multiplier."""

from enum import StrEnum

import numpy as np


class WindLevel(StrEnum):
    """Vertical level of wind speeds, independent of their reference frame."""

    SURFACE = "surface"
    GRADIENT = "gradient"


DEFAULT_SURF_TO_GRAD = 1 / 0.85


def validate_surf_to_grad(surf_to_grad: float) -> None:
    """Validate the surface-to-gradient multiplier ``Vgradient / Vsurface``."""

    if not np.isfinite(surf_to_grad) or surf_to_grad < 1:
        raise ValueError("surf_to_grad must be finite and at least 1 (Vgradient / Vsurface)")
