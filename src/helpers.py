
'''
With this patch:

- training can use any configured field combination like [0], [2], [0, 2], [0, 2, 4]

- each conditioned field can have its own n_obs_min / n_obs_max

- visualization can use its own cond_fields and exact n_obs list, independent of training
'''

import os
import csv
import inspect
import torch
import numpy as np
import json
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import matplotlib.gridspec as gridspec

import h5py
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Optional, Tuple, Sequence, Union

from obs_consistency import (
    build_smooth_observation_maps,
    observation_consistency_metrics,
)

FIELD_NAMES = ("CH4", "CO", "T", "U_1", "p")

def normalize_field_names(value: Optional[Union[str, Sequence[object]]]) -> Optional[Tuple[str, ...]]:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        names = [part.strip() for part in value.split(",")]
    else:
        names = []
        for item in value:
            if isinstance(item, bytes):
                item = item.decode("utf-8")
            names.extend(part.strip() for part in str(item).split(","))
    names = [name for name in names if name]
    return tuple(names) if names else None


def resolve_field_names(
    h5_file: h5py.File,
    config_field_names: Optional[Union[str, Sequence[object]]] = None,
    default_field_names: Sequence[str] = FIELD_NAMES,
) -> Tuple[str, ...]:
    num_fields = int(h5_file["fields"].shape[-1])
    candidates = (
        h5_file["fields"].attrs.get("selected_fields"),
        h5_file.attrs.get("selected_fields"),
        config_field_names,
        default_field_names,
    )
    for candidate in candidates:
        names = normalize_field_names(candidate)
        if names is not None and len(names) == num_fields:
            return names
    return tuple(f"field_{i}" for i in range(num_fields))

def validate_regular_grid_compatibility(
    dataset: Dataset,
    Num_x: Optional[int],
    Num_y: Optional[int],
    decimals: int = 6,
    atol: float = 1e-5,
) -> Dict[str, object]:
    """
    Validate that a point-cloud dataset can be interpreted as a Num_x by Num_y regular grid.

    Required behavior for the FNO branch:
      - Num_x and Num_y must be provided in YAML / args
      - Num_x * Num_y must match the number of points
      - the coordinate set must contain exactly Num_x unique x-values
        and Num_y unique y-values (up to rounding)
      - every (x, y) tensor-product grid cell must exist exactly once

    The FNO backbone can now apply a coordinate-derived row-major permutation
    internally, so non-row-major HDF5 point order is reported but not rejected.
    Nonuniform x/y spacing is also reported because the FNO then operates on
    index-space grid positions, while physical coordinates remain available to
    the point-cloud baselines.

    Raises ValueError if the dataset is not compatible with the requested grid.
    Returns a small diagnostics dict for launch-time logging.
    """
    if Num_x is None or Num_y is None:
        raise ValueError(
            "FNO backbone requires Num_x and Num_y to be explicitly provided in YAML / args."
        )

    Num_x = int(Num_x)
    Num_y = int(Num_y)

    if Num_x <= 0 or Num_y <= 0:
        raise ValueError(f"Num_x and Num_y must be positive, got Num_x={Num_x}, Num_y={Num_y}.")

    expected_points = Num_x * Num_y
    if int(dataset.num_points) != expected_points:
        raise ValueError(
            f"Grid mismatch: dataset has {dataset.num_points} points, but "
            f"Num_x * Num_y = {Num_x} * {Num_y} = {expected_points}."
        )

    coords = dataset.coords.cpu()
    x = torch.round(coords[:, 0] * (10 ** decimals)) / (10 ** decimals)
    y = torch.round(coords[:, 1] * (10 ** decimals)) / (10 ** decimals)

    unique_x = int(torch.unique(x).numel())
    unique_y = int(torch.unique(y).numel())

    if unique_x != Num_x or unique_y != Num_y:
        raise ValueError(
            "[x] Grid compatibility check failed. "
            f"Dataset unique counts are ({unique_x}, {unique_y}) in (x, y), "
            f"but requested (Num_x, Num_y)=({Num_x}, {Num_y})."
        )

    unique_x_vals = torch.unique(x, sorted=True)
    unique_y_vals = torch.unique(y, sorted=True)

    def _spacing_is_regular(values: torch.Tensor) -> bool:
        if values.numel() <= 2:
            return True
        diffs = values[1:] - values[:-1]
        return bool(torch.allclose(diffs, diffs.median().expand_as(diffs), atol=atol, rtol=1e-4))

    diagnostics = []
    if not _spacing_is_regular(unique_x_vals):
        diagnostics.append("unique x coordinates are not approximately regularly spaced")
    if not _spacing_is_regular(unique_y_vals):
        diagnostics.append("unique y coordinates are not approximately regularly spaced")

    x_grid = x.reshape(Num_y, Num_x)
    y_grid = y.reshape(Num_y, Num_x)

    x_first_row = x_grid[0]
    y_first_col = y_grid[:, 0]

    x_row_matches_all = bool(torch.allclose(
        x_grid,
        x_first_row.view(1, Num_x).expand(Num_y, Num_x),
        atol=atol,
        rtol=1e-4,
    ))
    y_col_matches_all = bool(torch.allclose(
        y_grid,
        y_first_col.view(Num_y, 1).expand(Num_y, Num_x),
        atol=atol,
        rtol=1e-4,
    ))
    y_constant_by_row = bool((y_grid.max(dim=1).values - y_grid.min(dim=1).values <= atol).all())
    x_constant_by_col = bool((x_grid.max(dim=0).values - x_grid.min(dim=0).values <= atol).all())

    x_row_ascending = bool(torch.allclose(x_first_row, unique_x_vals, atol=atol, rtol=1e-4))
    x_row_descending = bool(torch.allclose(x_first_row, torch.flip(unique_x_vals, dims=[0]), atol=atol, rtol=1e-4))
    y_col_ascending = bool(torch.allclose(y_first_col, unique_y_vals, atol=atol, rtol=1e-4))
    y_col_descending = bool(torch.allclose(y_first_col, torch.flip(unique_y_vals, dims=[0]), atol=atol, rtol=1e-4))

    row_major = (
        x_row_matches_all
        and y_col_matches_all
        and y_constant_by_row
        and x_constant_by_col
        and (x_row_ascending or x_row_descending)
        and (y_col_ascending or y_col_descending)
    )

    x_rank = torch.bucketize(x, unique_x_vals)
    y_rank = torch.bucketize(y, unique_y_vals)
    # bucketize can return insertion positions for exact rounded values; after
    # the unique-count check above, every rounded coordinate must map in range.
    if bool((x_rank >= Num_x).any() or (y_rank >= Num_y).any()):
        raise ValueError(
            "FNO regular-grid validation failed: coordinate values could not be "
            "mapped back to the detected unique x/y grid values."
        )
    point_to_grid = y_rank.long() * Num_x + x_rank.long()
    complete_tensor_product = int(torch.unique(point_to_grid).numel()) == expected_points

    if not complete_tensor_product:
        raise ValueError(
            "FNO regular-grid validation failed: the dataset may be a valid point cloud, "
            "but it is not a complete tensor-product grid. FNO needs exactly one "
            f"point for every ({Num_y}, {Num_x}) grid cell. Detected unique counts "
            f"are (x={unique_x}, y={unique_y}), but unique (x, y) cells are "
            f"{int(torch.unique(point_to_grid).numel())} out of {expected_points}. "
            "Use a point-cloud backbone or implement a dataset-specific gridding/interpolation step."
        )

    if not row_major:
        diagnostics.append(
            "flattened point order is not row-major; FNO will apply a coordinate-derived grid permutation"
        )

    x_diffs = unique_x_vals[1:] - unique_x_vals[:-1] if unique_x_vals.numel() > 1 else torch.ones(1)
    y_diffs = unique_y_vals[1:] - unique_y_vals[:-1] if unique_y_vals.numel() > 1 else torch.ones(1)
    order = torch.argsort(point_to_grid)
    return {
        "Num_x": Num_x,
        "Num_y": Num_y,
        "num_points": expected_points,
        "unique_x": unique_x,
        "unique_y": unique_y,
        "complete_tensor_product": True,
        "row_major": row_major,
        "requires_permutation": not row_major,
        "x_spacing_min": float(x_diffs.min().item()),
        "x_spacing_median": float(x_diffs.median().item()),
        "x_spacing_max": float(x_diffs.max().item()),
        "y_spacing_min": float(y_diffs.min().item()),
        "y_spacing_median": float(y_diffs.median().item()),
        "y_spacing_max": float(y_diffs.max().item()),
        "spacing_regular": len([d for d in diagnostics if "spaced" in d]) == 0,
        "diagnostics": diagnostics,
        "first_row_original_indices": [int(v) for v in order[: min(8, order.numel())].tolist()],
        "first_original_to_grid_indices": [int(v) for v in point_to_grid[: min(8, point_to_grid.numel())].tolist()],
    }

def normalize_coords(coords: torch.Tensor) -> torch.Tensor:
    cmin = coords.min(dim=0).values
    cmax = coords.max(dim=0).values
    scale = (cmax - cmin).clamp_min(1e-8)
    return (coords - cmin) / scale

class TurbulentCombustionH5Dataset(Dataset):
    """Treat each time snapshot as one point-cloud sample."""

    def __init__(
        self,
        h5_path: str,
        split: str = "train",
        train_ratio: float = 0.9,
        seed: int = 42,
        field_names: Optional[Union[str, Sequence[object]]] = None,
        stats_path: Optional[str] = None,
        stats_chunk: int = 32,
        time_stride: int = 1,
    ) -> None:
        super().__init__()
        self.h5_path     = str(h5_path)
        self.split       = split
        self.field_names = tuple(FIELD_NAMES)
        self.stats_chunk = stats_chunk
        self.time_stride = time_stride
        self._h5         = None

        with h5py.File(self.h5_path, "r") as f:
            self.num_times  = int(f["fields"].shape[1])
            raw_coords      = torch.from_numpy(f["coordinates"][:, 0, 0, :].astype(np.float32))

            self.coords_raw = raw_coords.clone()
            self.coords     = normalize_coords(raw_coords)
            self.num_points = int(raw_coords.shape[0])
            self.num_fields = int(f["fields"].shape[-1])
            self.times      = torch.from_numpy(f["time"][:].astype(np.float32))
            self.field_names = resolve_field_names(f, config_field_names=field_names)

        all_indices = np.arange(0, self.num_times, self.time_stride, dtype=np.int64)
        rng = np.random.default_rng(seed)
        rng.shuffle(all_indices)
        n_train = int(len(all_indices) * train_ratio)
        if split == "train":
            self.indices = all_indices[:n_train]
        elif split in ["val", "test"]:
            self.indices = all_indices[n_train:]
        else:
            raise ValueError(f"Unknown split: {split}")

        self.indices = np.sort(self.indices)
        self.stats_path = stats_path or str(Path(self.h5_path).with_suffix(".stats.pt"))
        self.mean, self.std = self._load_or_compute_stats(train_indices=np.sort(all_indices[:n_train]))

    def _require_h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def _load_or_compute_stats(self, train_indices: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        stats_path = Path(self.stats_path)
        if stats_path.exists():
            obj = torch.load(stats_path, map_location="cpu", weights_only=True)
            return obj["mean"].float(), obj["std"].float()

        h5 = self._require_h5()
        total_sum = torch.zeros(self.num_fields, dtype=torch.float64)
        total_sq = torch.zeros(self.num_fields, dtype=torch.float64)
        total_count = 0

        for start in range(0, len(train_indices), self.stats_chunk):
            idx = train_indices[start : start + self.stats_chunk]
            arr = h5["fields"][0, idx, :, 0, 0, :]  # [Tchunk, N, C]
            x = torch.from_numpy(arr.astype(np.float32))
            total_sum += x.sum(dim=(0, 1), dtype=torch.float64)
            total_sq += (x.double() ** 2).sum(dim=(0, 1))
            total_count += x.shape[0] * x.shape[1]

        mean = (total_sum / total_count).float()
        var = (total_sq / total_count - mean.double() ** 2).clamp_min(1e-12).float()
        std = torch.sqrt(var)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mean": mean, "std": std}, stats_path)
        return mean, std

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        t_idx = int(self.indices[i])
        h5 = self._require_h5()
        x = h5["fields"][0, t_idx, :, 0, 0, :].astype(np.float32)
        x = torch.from_numpy(x)
        x = (x - self.mean) / self.std
        return {
            "coords": self.coords.clone(),          # normalized coordinates for model
            "coords_raw": self.coords_raw.clone(),  # original physical coordinates for plotting
            "fields": x,                    
            "time_index": torch.tensor(t_idx, dtype=torch.long),
            "physical_time": self.times[t_idx].clone(),
        }

class ActiveEmulsionNPZDataset(Dataset):
    """Point-cloud view of the active-emulsion npz dataset (e.g. ``data_half_885``).

    Each npz run file stores several fields shaped ``[n_snap, N, N]`` on a regular
    ``N x N`` grid (phi, w, vx, vy). Every (run, snapshot) pair becomes one
    point-cloud sample of ``N*N`` points, matching the interface produced by
    :class:`TurbulentCombustionH5Dataset` so the training pipeline is unchanged.

    Grid points are flattened row-major (``p = iy*Nx + ix``) so the FNO grid
    validation / permutation logic sees a proper tensor-product grid.
    """

    # Default field order and the grid fields we expose as reconstruction channels.
    DEFAULT_FIELDS = ("phi", "w", "vx", "vy")

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        train_ratio: float = 0.9,
        seed: int = 42,
        field_names: Optional[Union[str, Sequence[object]]] = None,
        stats_path: Optional[str] = None,
        stats_chunk: int = 32,
        time_stride: int = 1,
    ) -> None:
        super().__init__()
        self.data_dir    = Path(data_dir)
        self.split       = split
        self.stats_chunk = stats_chunk
        self.time_stride = time_stride

        run_files = sorted(self.data_dir.glob("run_*.npz"))
        if not run_files:
            raise FileNotFoundError(f"No run_*.npz files found under {self.data_dir}")

        # Peek at the first run to learn grid size, snapshot count, available fields.
        with np.load(run_files[0]) as probe:
            available = [k for k in self.DEFAULT_FIELDS if k in probe.files]
            if not available:
                raise ValueError(
                    f"None of the expected fields {self.DEFAULT_FIELDS} are present in "
                    f"{run_files[0].name}; found keys {list(probe.files)}."
                )
            requested = normalize_field_names(field_names)
            if requested is not None:
                if len(set(requested)) != len(requested):
                    raise ValueError(f"field_names contains duplicates: {tuple(requested)}.")
                missing = [n for n in requested if n not in probe.files]
                if not missing:
                    # Honor an explicit, fully-valid field selection. A strict subset
                    # (e.g. ["phi", "vx", "vy"], dropping the vorticity channel that
                    # is determined by vx/vy) trains on exactly those channels, in
                    # the order given.
                    available = list(requested)
                elif len(missing) == len(requested):
                    # The config still carries field names from another dataset (e.g.
                    # the combustion fields). Ignore them and use this dataset's own
                    # grid fields so switching only ``data:`` works.
                    print(
                        f"[*] ActiveEmulsionNPZDataset: configured field_names {tuple(requested)} "
                        f"are not all present in npz files; using {tuple(available)} instead."
                    )
                else:
                    # A partial match is a typo / stale name, not a dataset switch.
                    # Silently falling back would train on a different channel set
                    # than the config asks for, so fail loudly instead.
                    raise ValueError(
                        f"Configured field_names {tuple(requested)} only partially match "
                        f"{run_files[0].name}: {tuple(missing)} not found. Grid fields "
                        f"present in this dataset: {tuple(available)}."
                    )
            self.field_names = tuple(available)

            first = probe[self.field_names[0]]
            if first.ndim != 3:
                raise ValueError(
                    f"Expected field '{self.field_names[0]}' to be [n_snap, N, N], "
                    f"got shape {first.shape}."
                )
            for name in self.field_names[1:]:
                if probe[name].shape != first.shape:
                    raise ValueError(
                        f"Field '{name}' has shape {probe[name].shape}, expected "
                        f"{first.shape} to match '{self.field_names[0]}'."
                    )
            self.n_snap = int(first.shape[0])
            self.Num_y  = int(first.shape[1])
            self.Num_x  = int(first.shape[2])
            self.L      = float(probe["L"]) if "L" in probe.files else 1.0

        self.num_fields = len(self.field_names)
        self.num_points = self.Num_x * self.Num_y
        self.grid_shape = (self.Num_x, self.Num_y)

        # Build the flat (run, snapshot) sample index.
        sample_index = [
            (str(rf), t)
            for rf in run_files
            for t in range(0, self.n_snap, self.time_stride)
        ]
        sample_index = np.array(sample_index, dtype=object)
        self.num_times = len(sample_index)

        order = np.arange(self.num_times, dtype=np.int64)
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
        n_train = int(len(order) * train_ratio)
        if split == "train":
            sel = np.sort(order[:n_train])
        elif split in ("val", "test"):
            sel = np.sort(order[n_train:])
        else:
            raise ValueError(f"Unknown split: {split}")
        self.samples = [tuple(sample_index[i]) for i in sel]
        self.indices = sel  # kept for parity with the h5 dataset

        # Regular grid coordinates (row-major), shared by every sample. The
        # pipeline expects 3D coords (coord_dim=3); like the combustion dataset,
        # we embed the 2D grid in 3D with a constant placeholder z-plane.
        ix = torch.arange(self.Num_x, dtype=torch.float32)
        iy = torch.arange(self.Num_y, dtype=torch.float32)
        gy, gx = torch.meshgrid(iy, ix, indexing="ij")  # [Ny, Nx]
        spacing = self.L / max(self.Num_x, self.Num_y)
        xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1) * spacing
        z = torch.full((xy.shape[0], 1), 0.5, dtype=torch.float32)
        raw_coords = torch.cat([xy, z], dim=-1)  # [N*N, 3]
        self.coords_raw = raw_coords.clone()
        self.coords     = normalize_coords(raw_coords)

        self.stats_path = stats_path or str(self.data_dir / "dataset_stats.pt")
        self.mean, self.std = self._load_or_compute_stats(np.sort(order[:n_train]),
                                                          sample_index)
        # Physical times are per-run; expose a simple snapshot-index vector.
        self.times = torch.arange(self.n_snap, dtype=torch.float32)

    def _read_sample(self, run_path: str, t: int) -> torch.Tensor:
        with np.load(run_path) as d:
            chans = [d[name][t].reshape(-1) for name in self.field_names]  # each [N*N]
        arr = np.stack(chans, axis=-1).astype(np.float32)  # [N*N, C]
        return torch.from_numpy(arr)

    def _load_or_compute_stats(self, train_order, sample_index) -> Tuple[torch.Tensor, torch.Tensor]:
        stats_path = Path(self.stats_path)
        if stats_path.exists():
            obj = torch.load(stats_path, map_location="cpu", weights_only=True)
            mean, std = obj["mean"].float(), obj["std"].float()
            # mean/std are per-channel, so a cache written for a different field
            # set (e.g. before the dependent w channel was dropped) must not be
            # reused: it would either fail to broadcast or normalize a channel
            # with another field's statistics.
            cached_names = obj.get("field_names")
            if cached_names is None:
                cached_desc = f"{int(mean.numel())} channels"
                names_match = True
            else:
                cached_names = tuple(str(n) for n in cached_names)
                cached_desc = str(cached_names)
                names_match = cached_names == self.field_names
            if names_match and int(mean.numel()) == self.num_fields:
                return mean, std
            print(
                f"[*] ActiveEmulsionNPZDataset: cached stats at {stats_path} were computed "
                f"for {cached_desc}; recomputing for {self.field_names}."
            )

        total_sum = torch.zeros(self.num_fields, dtype=torch.float64)
        total_sq  = torch.zeros(self.num_fields, dtype=torch.float64)
        total_count = 0
        for gi in train_order:
            run_path, t = sample_index[gi]
            x = self._read_sample(str(run_path), int(t))
            total_sum += x.sum(dim=0, dtype=torch.float64)
            total_sq  += (x.double() ** 2).sum(dim=0)
            total_count += x.shape[0]

        mean = (total_sum / total_count).float()
        var = (total_sq / total_count - mean.double() ** 2).clamp_min(1e-12).float()
        std = torch.sqrt(var)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mean": mean, "std": std, "field_names": list(self.field_names)}, stats_path)
        return mean, std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        run_path, t = self.samples[i]
        x = self._read_sample(str(run_path), int(t))
        x = (x - self.mean) / self.std
        return {
            "coords": self.coords.clone(),
            "coords_raw": self.coords_raw.clone(),
            "fields": x,
            "time_index": torch.tensor(int(t), dtype=torch.long),
            "physical_time": self.times[int(t)].clone(),
        }


def build_pointcloud_dataset(data_path: str, **kwargs) -> Dataset:
    """Return the right point-cloud dataset for ``data_path``.

    A directory (the active-emulsion npz layout, e.g. ``Dataset/data_half_885``)
    is loaded with :class:`ActiveEmulsionNPZDataset`; a single ``.h5`` file uses
    the original :class:`TurbulentCombustionH5Dataset`. This lets the config's
    ``data:`` variable transparently select either dataset.
    """
    if Path(data_path).is_dir():
        return ActiveEmulsionNPZDataset(data_path, **kwargs)
    return TurbulentCombustionH5Dataset(data_path, **kwargs)


class MetricsLogger:
    def __init__(self, base_dir: str, Demo_Num: int, timestamp: str):
        """
        Initializes the logger, creates the timestamped directory, 
        and sets up the CSV file with headers.
        """
        # Create timestamped directory: Loss_YYYYMMDD_HHMMSS
        # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(base_dir, f"Loss_DemoN{Demo_Num}_{timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.csv_path = os.path.join(self.save_dir, "losses.csv")
        self.plot_path = os.path.join(self.save_dir, "loss_curve.png")
        
        # Initialize CSV with headers
        with open(self.csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss"])
            
        # Store history for dynamic plotting
        self.epochs = []
        self.train_losses = []
        self.val_losses = []

    def log_and_plot(self, epoch: int, train_loss: float, val_loss: float = None):
        """
        Saves the current epoch's losses to the CSV and updates the loss curve plot.
        Pass val_loss=None if validation wasn't run this epoch.
        """
        # 1. Update history
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        
        # 2. Append to CSV
        with open(self.csv_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            # If val_loss is None, it writes an empty string for that cell
            writer.writerow([epoch, train_loss, val_loss if val_loss is not None else ""])
            
        # 3. Update the Plot
        plt.figure(figsize=(10, 6))
        plt.plot(self.epochs, self.train_losses, label='Train Loss', marker='o', color='blue', markersize=4)
        
        # Filter out 'None' values for validation plotting
        v_epochs = [e for e, v in zip(self.epochs, self.val_losses) if v is not None]
        v_losses = [v for v in self.val_losses if v is not None]
        
        if v_losses:
            plt.plot(v_epochs, v_losses, label='Validation Loss', marker='s', color='orange', markersize=5)
            
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('Conditional Point-Cloud FFM Training Progress')
        plt.yscale('log')  # Log scale is usually best for flow matching MSE
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        
        # Overwrite the previous image
        plt.savefig(self.plot_path)
        plt.close() # Close figure to free memory

def create_recon_dir(base_dir: str, Demo_Num: int, timestamp: str) -> str:
    """Creates a timestamped directory for saving evaluation plots."""
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(base_dir, "ffm_tc_pointcloud", f"demo_N{Demo_Num}_{timestamp}")
    os.makedirs(path, exist_ok=True)
    return path

def _to_int_list(x: Union[int, Sequence[int], None]) -> list[int]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    return [int(x)]

def _broadcast_per_field(
    values: Union[int, Sequence[int]],
    cond_fields: Sequence[int],
    name: str,
) -> list[int]:
    values = _to_int_list(values)
    if len(values) == 1:
        values = values * len(cond_fields)
    if len(values) != len(cond_fields):
        raise ValueError(
            f"{name} must have length 1 or match len(cond_fields). "
            f"Got {len(values)} vs {len(cond_fields)}."
        )
    return values

def build_sparse_condition(
    coords_full: torch.Tensor,
    fields_full: torch.Tensor,
    cond_fields: Union[int, Sequence[int]],
    n_obs_min: Union[int, Sequence[int]],
    n_obs_max: Union[int, Sequence[int]],
):
    """
    Generalized sparse conditioning.

    Args:
        coords_full: [B, N, D]
        fields_full: [B, N, C]
        cond_fields: int or list[int], e.g. 2 or [0, 2]
        n_obs_min: int or list[int], per conditioned field
        n_obs_max: int or list[int], per conditioned field

    Returns:
        obs_coords:    [B, M, D]
        obs_values:    [B, M, 1]
        obs_mask:      [B, M]
        obs_indices:   [B, M]
        obs_field_ids: [B, M]   # which field each sensor belongs to
    """
    cond_fields = _to_int_list(cond_fields)
    if len(cond_fields) == 0:
        raise ValueError("cond_fields must contain at least one field index.")

    # cond_fields are positional indices into FIELD_NAMES, so they must be
    # updated whenever the trained field set changes (dropping the dependent w
    # channel moves vx, vy from 2, 3 to 1, 2). Catch a stale index here rather
    # than letting it surface as a bare IndexError on the first batch.
    n_channels = int(fields_full.shape[-1])
    out_of_range = [f for f in cond_fields if not 0 <= f < n_channels]
    if out_of_range:
        raise ValueError(
            f"cond_fields {out_of_range} are out of range for a {n_channels}-field "
            f"dataset (valid indices 0..{n_channels - 1}). cond_fields index into "
            f"FIELD_NAMES and must be updated when fields are added or removed."
        )

    n_obs_min = _broadcast_per_field(n_obs_min, cond_fields, "n_obs_min")
    n_obs_max = _broadcast_per_field(n_obs_max, cond_fields, "n_obs_max")

    for a, b in zip(n_obs_min, n_obs_max):
        if b < a:
            raise ValueError(f"Each n_obs_max must be >= n_obs_min, got {a} and {b}.")

    bsz, n_pts, coord_dim = coords_full.shape
    device = coords_full.device

    max_obs = sum(n_obs_max)

    obs_coords = torch.zeros(
        bsz, max_obs, coord_dim, device=device, dtype=coords_full.dtype
    )
    obs_values = torch.zeros(
        bsz, max_obs, 1, device=device, dtype=fields_full.dtype
    )
    obs_mask = torch.zeros(
        bsz, max_obs, device=device, dtype=coords_full.dtype
    )
    obs_indices = torch.zeros(
        bsz, max_obs, device=device, dtype=torch.long
    )
    obs_field_ids = torch.full(
        (bsz, max_obs), -1, device=device, dtype=torch.long
    )

    for b in range(bsz):
        cursor = 0
        for fld, nmin, nmax in zip(cond_fields, n_obs_min, n_obs_max):
            m = int(torch.randint(low=nmin, high=nmax + 1, size=(1,), device=device).item())
            idx = torch.randperm(n_pts, device=device)[:m].sort().values

            obs_coords[b, cursor:cursor + m] = coords_full[b, idx]
            obs_values[b, cursor:cursor + m, 0] = fields_full[b, idx, fld]
            obs_mask[b, cursor:cursor + m] = 1.0
            obs_indices[b, cursor:cursor + m] = idx
            obs_field_ids[b, cursor:cursor + m] = fld

            cursor += m

    return obs_coords, obs_values, obs_mask, obs_indices, obs_field_ids


def _normalized_l2(u_true: np.ndarray, u_pred: np.ndarray) -> float:
    return float(np.linalg.norm(u_true - u_pred) / (np.linalg.norm(u_true) + 1e-8))


def _save_single_field_plot(
    *,
    true_f: np.ndarray,
    pred_f: np.ndarray,
    coords_xy: np.ndarray,
    sensor_coords: Optional[np.ndarray],
    field_name: str,
    epoch: int,
    save_dir: str,
    file_prefix: Optional[str] = None,
    title_note: Optional[str] = None,

    dpi: int = 300,
    cmap_field: str = "coolwarm", # "viridis",
    cmap_err: str = "inferno",

    contour_levels: Optional[int] = 20,
    contour_linewidth: float = 0.5,
    contour_alpha: float = 0.5,
):
    """
    Save one high-quality 3-panel plot:
        Ground truth | Reconstruction | |Error|
    while preserving the same per-field saving logic and L2 evaluation logic.
    """
    x_plot = coords_xy[:, 0]
    y_plot = coords_xy[:, 1]
    triang = mtri.Triangulation(x_plot, y_plot)

    err = np.abs(true_f - pred_f)
    l2_error = _normalized_l2(true_f, pred_f)

    field_min = float(np.nanmin([true_f.min(), pred_f.min()]))
    field_max = float(np.nanmax([true_f.max(), pred_f.max()]))

    positive_err = err[err > 0]
    err_min = float(positive_err.min()) if positive_err.size > 0 else 0.0
    err_max = float(err.max()) if err.size > 0 else 1.0

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 1, wspace=0.0, hspace=0.20)

    ax_true = fig.add_subplot(gs[0, 0])
    ax_pred = fig.add_subplot(gs[1, 0])
    ax_err = fig.add_subplot(gs[2, 0])

    im_true = ax_true.tricontourf(
        triang, true_f, levels=100, cmap=cmap_field,
        vmin=field_min, vmax=field_max
    )
    if contour_levels is not None:
        ax_true.tricontour(
            triang, true_f, levels=contour_levels, colors="white",
            linewidths=contour_linewidth, alpha=contour_alpha
        )

    im_pred = ax_pred.tricontourf(
        triang, pred_f, levels=100, cmap=cmap_field,
        vmin=field_min, vmax=field_max
    )
    if contour_levels is not None:
        ax_pred.tricontour(
            triang, pred_f, levels=contour_levels, colors="white",
            linewidths=contour_linewidth, alpha=contour_alpha
        )

    im_err = ax_err.tricontourf(
        triang, err, levels=100, cmap=cmap_err,
        vmin=err_min, vmax=err_max, extend="both"
    )

    if sensor_coords is not None and len(sensor_coords) > 0:
        ax_true.scatter(
            sensor_coords[:, 0], sensor_coords[:, 1],
            s=12.5, c="none", edgecolors="tab:green", linewidths=2.0,
            marker="o", zorder=4
        )

    ax_true.set_title("Ground truth", fontsize=13)
    ax_pred.set_title("Reconstruction", fontsize=13)
    ax_err.set_title("|Error|", fontsize=13)

    for ax in (ax_true, ax_pred, ax_err):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    cbar_field = fig.colorbar(
        im_true, ax=[ax_true, ax_pred], shrink=0.6, pad=0.02
    )
    cbar_field.set_label(field_name)

    cbar_err = fig.colorbar(im_err, ax=ax_err, shrink=0.6, pad=0.02)
    cbar_err.set_label(f"|{field_name} - û|")

    title = f"{field_name}    |    Normalized L2 = {l2_error:.3e}"
    if title_note:
        title = f"{title}    |    {title_note}"
    fig.suptitle(
        title,
        y=0.96,
        fontsize=14,
    )

    prefix = file_prefix if file_prefix is not None else f"epoch_{epoch:04d}"
    filename = os.path.join(save_dir, f"{prefix}_field_{field_name}.png")
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return l2_error


def _safe_json_float_dict(metrics: dict) -> dict:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def _sensor_arrays_from_payload(payload: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    recon = payload["recon"].detach().cpu()
    obs_values = payload["obs_values"].detach().cpu()
    obs_mask = payload["obs_mask"].detach().cpu()
    obs_indices = payload["obs_indices"].detach().cpu().long()
    obs_field_ids = payload["obs_field_ids"].detach().cpu().long()

    values = obs_values[..., 0] if obs_values.ndim == 3 else obs_values
    bsz, n_obs = obs_mask.shape
    batch_idx = torch.arange(bsz).view(-1, 1).expand(bsz, n_obs)
    generated = recon[batch_idx, obs_indices, obs_field_ids.clamp_min(0)]
    valid = (obs_mask > 0) & (obs_field_ids >= 0)
    return (
        values[valid].numpy(),
        generated[valid].numpy(),
        obs_field_ids[valid].numpy(),
    )


def _save_figure_all_formats(fig, base_path: str, dpi: int = 250) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{base_path}.{ext}", dpi=dpi, bbox_inches="tight")


def save_sensor_parity_plot(payload: dict, senconsis_dir: str) -> None:
    observed, generated, field_ids = _sensor_arrays_from_payload(payload)
    field_names = list(payload.get("field_names", []))
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    if observed.size == 0:
        ax.text(0.5, 0.5, "No sensors", transform=ax.transAxes, ha="center", va="center")
    else:
        for fld in np.unique(field_ids):
            mask = field_ids == fld
            label = field_names[int(fld)] if 0 <= int(fld) < len(field_names) else f"field_{int(fld)}"
            ax.scatter(observed[mask], generated[mask], s=18, alpha=0.72, label=label)
        lo = float(np.nanmin([observed.min(), generated.min()]))
        hi = float(np.nanmax([observed.max(), generated.max()]))
        pad = 0.03 * (hi - lo + 1e-12)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", linestyle=":", linewidth=1.5)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        if len(np.unique(field_ids)) > 1:
            ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("Observed sensor value")
    ax.set_ylabel("Generated value at sensor")
    ax.set_title("Sensor consistency")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save_figure_all_formats(fig, os.path.join(senconsis_dir, "obs_consistency_parity"))
    plt.close(fig)


def save_sensor_residual_plot(payload: dict, senconsis_dir: str) -> None:
    observed, generated, field_ids = _sensor_arrays_from_payload(payload)
    residual = generated - observed
    field_names = list(payload.get("field_names", []))
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    if residual.size == 0:
        ax.text(0.5, 0.5, "No sensors", transform=ax.transAxes, ha="center", va="center")
    else:
        unique_fields = np.unique(field_ids)
        data = [residual[field_ids == fld] for fld in unique_fields]
        labels = [
            field_names[int(fld)] if 0 <= int(fld) < len(field_names) else f"field_{int(fld)}"
            for fld in unique_fields
        ]
        ax.violinplot(data, showmeans=True, showextrema=True)
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1.4)
    ax.set_ylabel("Generated - observed")
    ax.set_title("Sensor consistency residuals")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    _save_figure_all_formats(fig, os.path.join(senconsis_dir, "obs_consistency_residuals"))
    plt.close(fig)


def save_smooth_mask_plot(
    payload: dict,
    senconsis_dir: str,
    sigma: float,
    chunk_size: int = 8192,
) -> None:
    coords = payload["coords"].detach()
    obs_coords = payload["obs_coords"].detach()
    obs_values = payload["obs_values"].detach()
    obs_mask = payload["obs_mask"].detach()
    obs_field_ids = payload["obs_field_ids"].detach()
    field_names = list(payload.get("field_names", []))
    n_fields = int(payload["recon"].shape[-1])
    value_map, mask_map = build_smooth_observation_maps(
        coords=coords,
        obs_coords=obs_coords,
        obs_values=obs_values,
        obs_mask=obs_mask,
        obs_field_ids=obs_field_ids,
        n_fields=n_fields,
        sigma=sigma,
        chunk_size=chunk_size,
    )
    coords_xy = np.asarray(payload["coords_xy"])
    triang = mtri.Triangulation(coords_xy[:, 0], coords_xy[:, 1])
    mask_np = mask_map[0].detach().cpu().numpy()
    value_np = value_map[0].detach().cpu().numpy()

    for c in range(n_fields):
        if not np.any(mask_np[:, c] > 0):
            continue
        name = field_names[c] if c < len(field_names) else f"field_{c}"
        for kind, arr, cmap in (
            ("mask", mask_np[:, c], "viridis"),
            ("interp", value_np[:, c], "coolwarm"),
        ):
            fig, ax = plt.subplots(figsize=(6.2, 4.8))
            im = ax.tricontourf(triang, arr, levels=80, cmap=cmap)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"Sensor consistency {kind}: {name}")
            fig.colorbar(im, ax=ax, shrink=0.75)
            fig.tight_layout()
            safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(name))
            _save_figure_all_formats(fig, os.path.join(senconsis_dir, f"obs_consistency_{kind}_{safe_name}"))
            plt.close(fig)


def save_obs_consistency_comparison(rows: list[dict], senconsis_dir: str) -> None:
    os.makedirs(senconsis_dir, exist_ok=True)
    csv_path = os.path.join(senconsis_dir, "obs_consistency_comparison.csv")
    json_path = os.path.join(senconsis_dir, "obs_consistency_comparison.json")
    fieldnames = ["mode", "relative_l2", "obs_rel_l2_SenConsis", "obs_count_SenConsis_total"]
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    modes = [row["mode"] for row in rows]
    sensor_vals = [row.get("obs_rel_l2_SenConsis", np.nan) for row in rows]
    full_vals = [row.get("relative_l2", np.nan) for row in rows]
    x = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    width = 0.36
    ax.bar(x - width / 2, sensor_vals, width=width, label="obs_rel_l2_SenConsis")
    if np.any(np.isfinite(full_vals)):
        ax.bar(x + width / 2, full_vals, width=width, label="relative_l2")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=20, ha="right")
    ax.set_ylabel("Relative L2")
    ax.set_title("Sensor consistency comparison")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure_all_formats(fig, os.path.join(senconsis_dir, "obs_consistency_comparison_bar"))
    plt.close(fig)

# ----------------------------------------------------------------------------
# Derived (diagnostic) fields
#
# Some stored fields are not independent degrees of freedom. In the active
# emulsion runs the vorticity w is fully determined by the velocity (vx, vy), so
# training it as its own channel spends capacity on redundant information and
# lets multi-field coherence losses double-count the flow. Such a field is
# better dropped from FIELD_NAMES and rebuilt from the reconstructed velocity at
# reconstruction time, which is what the ``derived_fields`` config option does.
#
# These are diagnostics: they are computed after sampling, never fed back into
# the model, and deliberately kept out of the multi-field coherence/topology
# metrics (adding a channel that is a function of two others would reintroduce
# exactly the redundancy the trained field set removes).
# ----------------------------------------------------------------------------

# Canonical derived-field name -> source field names it is computed from.
DERIVED_FIELD_SOURCES: Dict[str, Tuple[str, ...]] = {
    "w": ("vx", "vy"),
}

# Accepted spellings in configs, mapped onto the canonical name.
DERIVED_FIELD_ALIASES: Dict[str, str] = {
    "w": "w",
    "omega": "w",
    "vorticity": "w",
    "curl": "w",
}

DERIVED_FIELD_METHODS = ("spectral", "gradient")


def normalize_derived_fields(
    value: Optional[Union[str, Sequence[object]]]
) -> Tuple[str, ...]:
    """Canonicalize a ``derived_fields`` config value into known field names."""
    names = normalize_field_names(value)
    if names is None:
        return ()
    out: list[str] = []
    for name in names:
        key = str(name).strip().lower()
        canonical = DERIVED_FIELD_ALIASES.get(key)
        if canonical is None:
            raise ValueError(
                f"Unknown derived field {name!r}. Supported: "
                f"{sorted(set(DERIVED_FIELD_ALIASES))}."
            )
        if canonical not in out:
            out.append(canonical)
    return tuple(out)


def validate_derived_fields(
    derived_fields: Sequence[str],
    field_names: Sequence[str],
) -> Tuple[str, ...]:
    """
    Check that each derived field is buildable from, and distinct from, the
    trained field set. Returns the canonical derived names.
    """
    derived = normalize_derived_fields(derived_fields)
    trained = tuple(str(n) for n in field_names)
    for name in derived:
        if name in trained:
            raise ValueError(
                f"derived_fields contains {name!r}, which is already a trained "
                f"field in FIELD_NAMES={list(trained)}. A field is either trained "
                f"or derived, not both."
            )
        missing = [src for src in DERIVED_FIELD_SOURCES[name] if src not in trained]
        if missing:
            raise ValueError(
                f"Derived field {name!r} needs {list(DERIVED_FIELD_SOURCES[name])}, "
                f"but {missing} are not in FIELD_NAMES={list(trained)}."
            )
    return derived


def infer_regular_grid_layout(
    coords_xy: np.ndarray,
    decimals: int = 6,
    rtol: float = 1e-4,
) -> Dict[str, object]:
    """
    Recover the regular-grid layout behind a flattened set of 2D coordinates.

    Returns a dict with ``index`` ([ny, nx] array holding the flat point index of
    each cell), ``nx``/``ny`` and the physical spacings ``dx``/``dy``. Raises
    ValueError if the points are not a complete, uniformly spaced tensor-product
    grid, since the derivative operators below assume one.
    """
    coords_xy = np.asarray(coords_xy)
    if coords_xy.ndim != 2 or coords_xy.shape[1] < 2:
        raise ValueError(f"coords_xy must be [N, >=2], got shape {coords_xy.shape}.")

    ux, ix = np.unique(np.round(coords_xy[:, 0], decimals), return_inverse=True)
    uy, iy = np.unique(np.round(coords_xy[:, 1], decimals), return_inverse=True)
    nx, ny = int(ux.size), int(uy.size)
    n_points = coords_xy.shape[0]
    if nx * ny != n_points:
        raise ValueError(
            f"Coordinates are not a complete regular grid: {nx} unique x values x "
            f"{ny} unique y values = {nx * ny}, but there are {n_points} points."
        )

    index = np.full((ny, nx), -1, dtype=np.int64)
    index[iy, ix] = np.arange(n_points, dtype=np.int64)
    if np.any(index < 0):
        raise ValueError("Coordinates contain duplicate or missing grid cells.")

    def _uniform_spacing(values: np.ndarray, axis: str) -> float:
        if values.size < 2:
            raise ValueError(f"Need at least 2 distinct {axis} values to differentiate.")
        steps = np.diff(values)
        step = float(steps.mean())
        if step <= 0 or np.any(np.abs(steps - step) > rtol * abs(step)):
            raise ValueError(
                f"Grid spacing along {axis} is not uniform "
                f"(min {steps.min():.6g}, max {steps.max():.6g})."
            )
        return step

    return {
        "index": index,
        "nx": nx,
        "ny": ny,
        "dx": _uniform_spacing(ux, "x"),
        "dy": _uniform_spacing(uy, "y"),
    }


def _ddx(field: np.ndarray, dx: float, method: str) -> np.ndarray:
    if method == "spectral":
        kx = 2.0 * np.pi * np.fft.fftfreq(field.shape[1], d=dx)
        return np.real(np.fft.ifft(1j * kx[None, :] * np.fft.fft(field, axis=1), axis=1))
    return np.gradient(field, dx, axis=1, edge_order=2)


def _ddy(field: np.ndarray, dy: float, method: str) -> np.ndarray:
    if method == "spectral":
        ky = 2.0 * np.pi * np.fft.fftfreq(field.shape[0], d=dy)
        return np.real(np.fft.ifft(1j * ky[:, None] * np.fft.fft(field, axis=0), axis=0))
    return np.gradient(field, dy, axis=0, edge_order=2)


def derive_vorticity(
    vx: np.ndarray,
    vy: np.ndarray,
    coords_xy: np.ndarray,
    method: str = "spectral",
    layout: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    """
    Rebuild the vorticity field from a flattened velocity field on a regular grid.

    Sign convention follows the stored active-emulsion field, w = dvx/dy - dvy/dx.
    ``method="spectral"`` matches the pseudo-spectral solver that produced the
    dataset and reproduces the stored w to ~1e-6 relative error; it does assume
    a periodic domain and amplifies high-wavenumber reconstruction noise.
    ``method="gradient"`` uses second-order finite differences with one-sided
    edges instead, which is the safer choice on a non-periodic domain.

    Returns the vorticity in the same flat point order as the inputs.
    """
    if method not in DERIVED_FIELD_METHODS:
        raise ValueError(
            f"Unknown derived-field method {method!r}. Supported: {list(DERIVED_FIELD_METHODS)}."
        )
    layout = layout if layout is not None else infer_regular_grid_layout(coords_xy)
    index = layout["index"]

    vx_grid = np.asarray(vx, dtype=np.float64)[index]
    vy_grid = np.asarray(vy, dtype=np.float64)[index]
    w_grid = (
        _ddy(vx_grid, float(layout["dy"]), method)
        - _ddx(vy_grid, float(layout["dx"]), method)
    )

    flat = np.empty(index.size, dtype=np.float64)
    flat[index] = w_grid
    return flat


def compute_derived_fields(
    values: np.ndarray,
    field_names: Sequence[str],
    coords_xy: np.ndarray,
    derived_fields: Sequence[str],
    method: str = "spectral",
    layout: Optional[Dict[str, object]] = None,
) -> Dict[str, np.ndarray]:
    """
    Build every requested derived field from a [N, C] field array.

    ``values`` must be in physical units and ordered to match ``field_names``.
    """
    derived = normalize_derived_fields(derived_fields)
    if not derived:
        return {}

    lookup = {str(name): i for i, name in enumerate(field_names)}
    layout = layout if layout is not None else infer_regular_grid_layout(coords_xy)

    out: Dict[str, np.ndarray] = {}
    for name in derived:
        sources = DERIVED_FIELD_SOURCES[name]
        missing = [src for src in sources if src not in lookup]
        if missing:
            raise ValueError(
                f"Cannot derive {name!r}: source fields {missing} are absent from "
                f"{list(field_names)}."
            )
        if name == "w":
            out[name] = derive_vorticity(
                values[:, lookup["vx"]],
                values[:, lookup["vy"]],
                coords_xy,
                method=method,
                layout=layout,
            )
        else:  # pragma: no cover - guarded by normalize_derived_fields
            raise ValueError(f"No derivation implemented for {name!r}.")
    return out


@torch.no_grad()
def reconstruct_snapshot(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    snapshot_index: int,
    cond_fields: Union[int, Sequence[int]] = (2,),
    n_obs_list: Union[int, Sequence[int]] = 256,
    n_steps: int = 100,
    ode_solver: Optional[str] = None,
):
    """
    Reconstruct one snapshot under arbitrary sparse conditioning.

    This utility is intended for evaluation scripts (e.g. physical coherence
    auditing) so they can reuse the exact same reconstruction logic without
    duplicating code from visualize_reconstruction().

    Returns normalized truth and reconstruction tensors so downstream metrics
    can decide whether to work in normalized or physical-unit space.
    """
    import inspect

    model.eval()

    cond_fields = _to_int_list(cond_fields)
    n_obs_list = _broadcast_per_field(n_obs_list, cond_fields, "n_obs_list")

    sample = dataset[snapshot_index]
    coords = sample["coords"].unsqueeze(0).to(device)   # [1, N, D]
    truth = sample["fields"].unsqueeze(0).to(device)    # [1, N, C]

    obs_coords, obs_values, obs_mask, obs_indices, obs_field_ids = build_sparse_condition(
        coords_full=coords,
        fields_full=truth,
        cond_fields=cond_fields,
        n_obs_min=n_obs_list,
        n_obs_max=n_obs_list,   # exact sensor counts for evaluation
    )

    # Compatibility wrapper: support both newer generalized checkpoints and
    # older single-field checkpoints if needed.
    sig = inspect.signature(model.sample)
    sample_kwargs = dict(
        coords=coords,
        obs_coords=obs_coords,
        obs_values=obs_values,
        obs_mask=obs_mask,
        n_steps=n_steps,
        clamp_indices=obs_indices,
    )

    if "obs_field_ids" in sig.parameters:
        sample_kwargs["obs_field_ids"] = obs_field_ids
    elif "cond_field_idx" in sig.parameters:
        unique = torch.unique(obs_field_ids[obs_mask.bool()])
        if unique.numel() != 1:
            raise ValueError(
                "Loaded checkpoint expects single-field conditioning (cond_field_idx), "
                "but reconstruct_snapshot received multiple conditioned fields."
            )
        sample_kwargs["cond_field_idx"] = unique.view(1).to(obs_field_ids.device)

    if "ode_solver" in sig.parameters and ode_solver is not None:
        sample_kwargs["ode_solver"] = ode_solver

    recon = model.sample(**sample_kwargs)

    return {
        "coords": coords,
        "truth": truth,                  # normalized truth
        "recon": recon,                  # normalized reconstruction
        "obs_coords": obs_coords,
        "obs_values": obs_values,
        "obs_mask": obs_mask,
        "obs_indices": obs_indices,
        "obs_field_ids": obs_field_ids,
    }

@torch.no_grad()
def visualize_reconstruction(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    epoch: int,
    device: torch.device,
    save_dir: str,
    cond_fields: Union[int, Sequence[int]] = (2,),
    n_obs: Union[int, Sequence[int]] = 256,
    n_steps: int = 32,
    ode_solver: Optional[str] = None,
    snapshot_index: int = 0,
    file_tag: Optional[str] = None,
    save_metrics_json: bool = True,

    return_payload: bool = False,
    obs_consistency_mode: str = "default_hard",
    obs_consistency_strength: float = 1.0,
    obs_consistency_sigma: float = 0.05,
    obs_consistency_schedule_power: float = 2.0,
    obs_consistency_final_clamp: bool = True,
    save_obs_consistency_plots: bool = False,
    obs_consistency_compare_modes: Optional[Sequence[str]] = None,
    obs_consistency_chunk_size: int = 8192,
    sparse_condition: Optional[dict] = None,
    derived_fields: Optional[Sequence[str]] = None,
    derived_field_method: str = "spectral",
):
    """
    Reconstruct full fields from arbitrary sparse sensors and save improved plots.

    Example:
        cond_fields=[0, 2], n_obs=[128, 256]

    ``derived_fields`` names diagnostic fields to rebuild from the reconstructed
    channels after sampling (e.g. ["w"] rebuilds vorticity from vx, vy). They get
    their own plot and normalized-L2 metric, computed the same way on truth and
    reconstruction, but are never fed back into the model.

    Returns
    -------
    metrics : dict
        Per-field normalized L2 errors, including any derived fields.
    """
    model.eval()

    cond_fields = _to_int_list(cond_fields)
    n_obs = _broadcast_per_field(n_obs, cond_fields, "n_obs")

    sample = dataset[snapshot_index]

    # Normalized coordinates go into the model.
    coords = sample["coords"].unsqueeze(0).to(device)   # [1, N, D]
    # Original coordinates are used only for plotting.
    coords_raw = sample["coords_raw"].unsqueeze(0)

    truth = sample["fields"].unsqueeze(0).to(device)    # [1, N, C]

    if sparse_condition is None:
        obs_coords, obs_values, obs_mask, obs_indices, obs_field_ids = build_sparse_condition(
            coords_full=coords,
            fields_full=truth,
            cond_fields=cond_fields,
            n_obs_min=n_obs,
            n_obs_max=n_obs,   # exact sensor counts for visualization
        )
    else:
        obs_coords = sparse_condition["obs_coords"].to(device)
        obs_values = sparse_condition["obs_values"].to(device)
        obs_mask = sparse_condition["obs_mask"].to(device)
        obs_indices = sparse_condition["obs_indices"].to(device)
        obs_field_ids = sparse_condition["obs_field_ids"].to(device)

    sample_kwargs = dict(
        coords=coords,
        obs_coords=obs_coords,
        obs_values=obs_values,
        obs_mask=obs_mask,
        obs_field_ids=obs_field_ids,
        n_steps=n_steps,
        clamp_indices=obs_indices,
        obs_consistency_mode=obs_consistency_mode,
        obs_consistency_strength=obs_consistency_strength,
        obs_consistency_sigma=obs_consistency_sigma,
        obs_consistency_schedule_power=obs_consistency_schedule_power,
        obs_consistency_final_clamp=obs_consistency_final_clamp,
        obs_consistency_chunk_size=obs_consistency_chunk_size,
    )
    sig = inspect.signature(model.sample)
    if "ode_solver" in sig.parameters and ode_solver is not None:
        sample_kwargs["ode_solver"] = ode_solver

    recon = model.sample(**sample_kwargs)

    mean = dataset.mean.to(device)
    std = dataset.std.to(device)
    recon_phys = recon * std.view(1, 1, -1) + mean.view(1, 1, -1)
    truth_phys = truth * std.view(1, 1, -1) + mean.view(1, 1, -1)

    recon_phys = recon_phys[0].cpu().numpy()   # [N, C]
    truth_phys = truth_phys[0].cpu().numpy()   # [N, C]

    valid = obs_mask[0].bool()
    obs_indices_cpu = obs_indices[0, valid].cpu().numpy()
    obs_field_ids_cpu = obs_field_ids[0, valid].cpu().numpy()

    # coords_np = coords[0].cpu().numpy()
    coords_np = coords_raw[0].cpu().numpy()
    coords_xy = coords_np[:, :2]

    field_names = tuple(getattr(dataset, "field_names", FIELD_NAMES))
    metrics = {}

    for c, name in enumerate(field_names):
        true_f = truth_phys[:, c]
        pred_f = recon_phys[:, c]

        # Only overlay sensors belonging to this field.
        sensor_coords = None
        field_sensor_mask = (obs_field_ids_cpu == c)
        if np.any(field_sensor_mask):
            sensor_coords = coords_xy[obs_indices_cpu[field_sensor_mask]]

        l2_error = _save_single_field_plot(
            true_f=true_f,
            pred_f=pred_f,
            coords_xy=coords_xy,
            sensor_coords=sensor_coords,
            field_name=name,
            epoch=epoch,
            save_dir=save_dir,
            file_prefix=file_tag,
        )
        metrics[name] = l2_error

    # Diagnostic fields rebuilt from the reconstructed channels (e.g. vorticity
    # from vx, vy). Truth and reconstruction go through the identical operator,
    # so the reported error measures the model, not the derivative scheme.
    derived_names = validate_derived_fields(derived_fields or (), field_names)
    derived_truth: Dict[str, np.ndarray] = {}
    derived_recon: Dict[str, np.ndarray] = {}
    if derived_names:
        layout = infer_regular_grid_layout(coords_xy)
        derived_truth = compute_derived_fields(
            truth_phys, field_names, coords_xy, derived_names,
            method=derived_field_method, layout=layout,
        )
        derived_recon = compute_derived_fields(
            recon_phys, field_names, coords_xy, derived_names,
            method=derived_field_method, layout=layout,
        )
        for name in derived_names:
            metrics[name] = _save_single_field_plot(
                true_f=derived_truth[name],
                pred_f=derived_recon[name],
                coords_xy=coords_xy,
                sensor_coords=None,   # derived fields are never observed directly
                field_name=name,
                epoch=epoch,
                save_dir=save_dir,
                file_prefix=file_tag,
                title_note=f"derived from {', '.join(DERIVED_FIELD_SOURCES[name])}"
                           f" ({derived_field_method})",
            )

    # SenConsis = sensor consistency between generated values and sparse
    # observed values. Added scalar metrics are relative L2 at sensor entries.
    obs_metrics = observation_consistency_metrics(
        recon=recon,
        obs_values=obs_values,
        obs_mask=obs_mask,
        obs_indices=obs_indices,
        obs_field_ids=obs_field_ids,
        field_names=field_names,
    )
    metrics.update(obs_metrics)

    if save_metrics_json:
        prefix = file_tag if file_tag is not None else f"epoch_{epoch:04d}"
        metrics_path = os.path.join(save_dir, f"{prefix}_metrics.json")
        payload = {
            "epoch": int(epoch),
            "snapshot_index": int(snapshot_index),
            "cond_fields": [int(v) for v in cond_fields],
            "n_obs": [int(v) for v in n_obs],
            "n_steps": int(n_steps),
            "ode_solver": ode_solver,
            "obs_consistency_mode": obs_consistency_mode,
            "field_names": list(field_names),
            "derived_fields": list(derived_names),
            "derived_field_method": derived_field_method if derived_names else None,
            "metrics": metrics,
        }
        with open(metrics_path, "w") as f:
            json.dump(payload, f, indent=2)

    payload = {
        "coords": coords.detach().cpu(),
        "coords_xy": coords_xy,
        "truth": truth.detach().cpu(),
        "target": truth.detach().cpu(),
        "recon": recon.detach().cpu(),
        "truth_phys": truth_phys,
        "recon_phys": recon_phys,
        "obs_coords": obs_coords.detach().cpu(),
        "obs_values": obs_values.detach().cpu(),
        "obs_mask": obs_mask.detach().cpu(),
        "obs_indices": obs_indices.detach().cpu(),
        "obs_field_ids": obs_field_ids.detach().cpu(),
        "obs_indices_valid": obs_indices_cpu,
        "obs_field_ids_valid": obs_field_ids_cpu,
        "field_names": list(field_names),
        "derived_fields": list(derived_names),
        "derived_truth_phys": derived_truth,
        "derived_recon_phys": derived_recon,
        "snapshot_index": int(snapshot_index),
        "cond_fields": [int(v) for v in cond_fields],
        "n_obs": [int(v) for v in n_obs],
        "n_steps": int(n_steps),
        "ode_solver": ode_solver,
        "obs_consistency_mode": obs_consistency_mode,
    }

    if save_obs_consistency_plots:
        senconsis_dir = os.path.join(save_dir, "SenConsis")
        os.makedirs(senconsis_dir, exist_ok=True)
        with open(os.path.join(senconsis_dir, "obs_consistency_metrics.json"), "w") as f:
            json.dump(_safe_json_float_dict(obs_metrics), f, indent=2)
        save_sensor_parity_plot(payload, senconsis_dir)
        save_sensor_residual_plot(payload, senconsis_dir)
        if obs_consistency_mode == "endpoint_smooth":
            save_smooth_mask_plot(
                payload,
                senconsis_dir,
                sigma=obs_consistency_sigma,
                chunk_size=obs_consistency_chunk_size,
            )

    if return_payload:
        return metrics, payload

    return metrics

# -------------------------------------------
