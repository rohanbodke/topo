"""
Gradient-based topological coherence (the ``gradient_dist`` mode).

A soft ridge/skeleton map is built from each field's gradient magnitude; the
generated and reference skeletons are compared (overlap loss) together with the
pointwise alignment of their gradient directions (alignment loss). Gradients are
estimated with a thin-plate-spline RBF interpolation and central differences.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import RBFInterpolator


def calc_gradient(x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Calculates the gradient of the field x at the given coordinates using finite differences.

    Args:
        x (torch.Tensor): The field values at the given coordinates, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        torch.Tensor: The gradients of the field at the given coordinates, shape (N, C, D).
    """
    N, C = x.shape
    D = coords.shape[1] - 1  # Assuming the last dimension of coords is not spatial
    h = 1e-3
    gradients = np.zeros((N, C, D), dtype=np.float32)

    coords_np = coords[:, :-1].cpu().numpy()
    x_np = x.cpu().numpy()

    for c in range(C):

        rbf = RBFInterpolator(coords_np, x_np[:, c], kernel='thin_plate_spline', neighbors=50)

        for d in range(D):
            coords_plus = coords_np.copy()
            coords_minus = coords_np.copy()
            coords_plus[:, d] += h
            coords_minus[:, d] -= h

            f_plus = rbf(coords_plus)
            f_minus = rbf(coords_minus)

            grad = (f_plus - f_minus) / (2 * h)
            grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            gradients[:, c, d] = grad

    return torch.from_numpy(gradients).to(x.device)


def compute_gradient_coherence(x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor, sigma: float = 0.05) -> Dict[str, torch.Tensor]:
    """
    Gradient-based topological coherence: skeleton overlap and gradient alignment.

    A soft ridge/skeleton map is built from each field's gradient magnitude. The
    generated and reference skeletons are compared (overlap loss), together with
    the pointwise alignment of their gradient directions (alignment loss).

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        Dict[str, torch.Tensor]: per-point overlap/alignment maps and per-channel losses.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    # 1. Compute gradients
    grad_gen = calc_gradient(x_gen, coords)  # Shape: (N, C, D)
    grad_ref = calc_gradient(x_ref, coords)  # Shape: (N, C, D)

    # 2. Compute magnitudes
    mag_gen = torch.sqrt(torch.sum(grad_gen**2, dim=-1) + 1e-8)  # Shape: (N, C)
    mag_ref = torch.sqrt(torch.sum(grad_ref**2, dim=-1) + 1e-8)  # Shape: (N, C)

    # 3. Compute skeleton maps
    curr_sigma = sigma * mag_gen.max()
    skel_gen = torch.exp(-mag_gen / (2 * curr_sigma**2))  # Shape: (N, C)
    skel_ref = torch.exp(-mag_ref / (2 * curr_sigma**2))  # Shape: (N, C)

    # 4. Compute overlap loss
    overlap_map = torch.abs((skel_gen - skel_ref)**2)  # Shape: (N, C)
    overlap_loss = torch.mean(overlap_map, dim=0)  # Shape: (C,)

    # 5. Compute alignment loss for each field independently
    cos_sim = torch.abs(F.cosine_similarity(grad_gen, grad_ref, dim=-1))  # Shape: (N, C)
    alignment_map = cos_sim  # Shape: (N, C)
    weighted_alignment_map = (1 - cos_sim) * mag_gen
    alignment_loss = torch.mean(weighted_alignment_map, dim=0)  # Shape: (C,)

    return {
        "overlap_map": overlap_map,
        "overlap_loss": overlap_loss,
        "marginal_overlap": overlap_loss.mean(),
        "alignment_map": alignment_map,
        "alignment_loss": alignment_loss,
        "marginal_alignment": alignment_loss.mean(),
    }
