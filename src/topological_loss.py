import numpy as np
import h5py
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from pathlib import Path

import argparse
import yaml
import shutil
import json
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Sequence

from View_Dataset import fetch_data

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader



def calc_gradient(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Calculates the gradient of the field x at the given coordinates using finite differences.
    
    Args:
        x (torch.Tensor): The field values at the given coordinates, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).
    
    Returns:
        torch.Tensor: The gradients of the field at the given coordinates, shape (N, C, D).
    """

    N, C = x.shape
    D = coords.shape[1]
    h = 1e-4
    gradients = np.zeros((N, C, D), dtype=np.float32)

    coords_np = coords.cpu().numpy()
    x_np = x.cpu().numpy()

    for c in range(C):

        rbf = RBFInterpolator(coords_np, x_np[:, c], kernel='thin_plate_spline', neighbors=50)

        for d in range(D):
            coords_plus = coords_np.clone()
            coords_minus = coords_np.clone()
            coords_plus[:, d] += h
            coords_minus[:, d] -= h

            f_plus = rbf(coords_plus)
            f_minus = rbf(coords_minus)

            grad = (f_plus - f_minus) / (2 * h)
            grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            gradients[:, c, d] = grad
    
    return torch.from_numpy(gradients).to(x.device)



def alignment_loss(self, x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor, sigma: float = 0.1) -> Dict[str, torch.Tensor]:
    """
    Computes the skeleton-based alignment loss between generated and reference fields.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        Dict[str, torch.Tensor]: A dictionary containing the overlap loss and alignment loss for each field.
    """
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
    overlap_loss = torch.mean((skel_gen - skel_ref)**2) # Shape: (C,)

    # 5. Compute alignment loss for each field independentely
    cos_sim = torch.abs(F.cosine_similarity(grad_gen, grad_ref, dim=-1))  # Shape: (N, C)
    alignment_loss = torch.mean(1 - cos_sim, dim=0)  # Shape: (C,)

    out = Dict[str, torch.Tensor] = {
        "overlap_loss": overlap_loss,
        "marginal_overlap": overlap_loss.mean(),
        "alignment_loss": alignment_loss,
        "marginal_alignment": alignment_loss.mean()
    }

    return out