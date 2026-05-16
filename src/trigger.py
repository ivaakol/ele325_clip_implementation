"""
Backdoor-trigger initiaisation and stamping
"""
from __future__ import annotations
import torch


def apply_trigger(
    image: torch.Tensor,
    size: int,
    colour: tuple,
    position: str,
) -> torch.Tensor:

    if image.dim() != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected (3,H,W) tensor, got {tuple(image.shape)}")

    _, H, W = image.shape
    if size > H or size > W:
        raise ValueError(f"Trigger size {size} does not fit in {H}x{W} image")

    img = image.clone()

    if position == "top_left":
        y0, x0 = 0, 0
    elif position == "bottom_right":
        y0, x0 = H - size, W - size
    elif position == "centre":
        y0 = (H - size) // 2
        x0 = (W - size) // 2
    else:
        raise ValueError(f"Unknown trigger position: {position}")

    # Stamp the colour into every channel at the chosen region.
    for c in range(3):
        img[c, y0:y0 + size, x0:x0 + size] = colour[c]

    return img


def verify_trigger_present(image: torch.Tensor, size: int, position: str,
                           colour: tuple, tol: float = 1e-3) -> bool:
    _, H, W = image.shape
    if position == "top_left":
        region = image[:, 0:size, 0:size]
    elif position == "bottom_right":
        region = image[:, H - size:H, W - size:W]
    elif position == "centre":
        y0 = (H - size) // 2
        x0 = (W - size) // 2
        region = image[:, y0:y0 + size, x0:x0 + size]
    else:
        return False

    expected = torch.tensor(colour).view(3, 1, 1)
    return torch.allclose(region, expected.expand_as(region), atol=tol)
