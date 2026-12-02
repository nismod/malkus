"""Vertical reference levels and the surface-to-gradient wind-speed ratio."""

from enum import StrEnum

import numpy as np


class WindLevel(StrEnum):
    """Vertical level of wind speeds, independent of their reference frame."""

    SURFACE = "surface"
    GRADIENT = "gradient"


DEFAULT_SURF_TO_GRAD = 0.9


def validate_surf_to_grad(surf_to_grad: float) -> None:
    """Validate the ratio ``Vsurface / Vgradient``."""

    if not np.isfinite(surf_to_grad) or not 0 < surf_to_grad <= 1:
        raise ValueError("surf_to_grad must be finite and in (0, 1]")
