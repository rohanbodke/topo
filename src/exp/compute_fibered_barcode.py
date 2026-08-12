"""Extract the fibered barcode of one field pair, for ground truth and each model.

``fibered_dist`` reduces a 2-parameter bifiltration to a fan of monotone lines and
compares the resulting 1-parameter barcodes line by line. Everything downstream --
the matching, the Wasserstein cost, the gradient -- is a function of those
barcodes, but the loss only ever reports their *averaged distance*. This script
dumps the barcodes themselves so they can be looked at.

One deliberate deviation from the loss's own convention: ``_fibered_distance_matrices``
min-max normalizes each field over the pooled (gen, ref) range, which is a *different*
affine frame for every model. That is correct for a pairwise distance but makes four
panels incomparable. Here the pooled range is taken over ground truth *and all models
at once*, and a single line fan is built from it, so every barcode plotted lives in
one filtration coordinate system. The per-line Wasserstein distances reported here are
therefore in that shared frame; the loss's native per-pair numbers are read from an
existing ``topo_trainmatched`` results.json when one is available.

Outputs an ``.npz`` consumed by ``plot_fibered_barcode.py``.

Run from ``0_demo_TurbulentCombustion/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent   # src/exp -- sibling experiment scripts
SRC_DIR = SCRIPT_DIR.parent                    # src -- the importable module root
DEMO_DIR = SRC_DIR.parent                      # demo root, for default output paths
# Both go on the path: siblings live here, but the modules they import
# (evaluate_coherence, coherence_common, ...) live one level up in src/. SCRIPT_DIR
# is inserted last so it wins if a module name ever exists in both.
for _path in (SRC_DIR, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import evaluate_coherence as EC
import eval_topo_trainmatched as ETT
from coherence_common import (
    _base_simplices,
    _fibered_line_fan,
    _lower_star_diagram_tensor,
    _lower_star_generators,
)
from obsolete.coherence_common_obsolete import _diagram_wasserstein_diff


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Dump fibered barcodes for one field pair.")
    p.add_argument("--models", type=str, nargs="+", default=None,
                   help="label=path pairs. Default: the trainmatched triple.")
    p.add_argument("--snapshot-index", type=int, default=2071)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--pair", type=str, nargs=2, default=["phi", "w"],
                   help="The two field names defining the bifiltration axes.")
    p.add_argument("--num-directions", type=int, default=24,
                   help="Slice lines in the fan. The loss uses 32; 24 plots more legibly.")
    p.add_argument("--degrees", type=int, nargs="+", default=[0, 1])
    p.add_argument("--superlevel", action="store_true",
                   help="Superlevel filtration (negated fields) instead of sublevel.")
    p.add_argument("--stride", type=int, default=1,
                   help="Spatial subsample stride on the grid. 1 = the full 128x128.")
    # Sampling protocol -- must match the figure the barcodes are meant to explain.
    p.add_argument("--n-steps", type=int, default=2)
    p.add_argument("--ode-solver", type=str, default="euler")
    p.add_argument("--obs-consistency-mode", type=str, default="endpoint_smooth")
    p.add_argument("--obs-consistency-strength", type=float, default=1.0)
    p.add_argument("--obs-consistency-sigma", type=float, default=0.05)
    p.add_argument("--obs-consistency-schedule-power", type=float, default=2.0)
    p.add_argument("--obs-consistency-final-clamp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cond-fields", type=int, nargs="+", default=None)
    p.add_argument("--n-obs-list", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default=None,
                   help="Output .npz. Default Save_PhyCoEval/fibered_barcode/<stamp>/barcodes.npz")
    return p.parse_args()


def _norm_shared(series: Sequence[np.ndarray]) -> Tuple[List[np.ndarray], float, float]:
    """Min-max normalize to [0, 1] on the range pooled over *all* series."""
    pooled = np.concatenate([np.asarray(s).ravel() for s in series])
    lo = float(pooled.min())
    span = float(pooled.max() - lo)
    span = span if span > 0 else 1.0
    return [(np.asarray(s) - lo) / span for s in series], lo, span


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"[*] device = {device}")

    model_specs = ETT.parse_model_specs(args.models)
    ref_ckpt_path, ref_run_dir = EC.choose_checkpoint(model_specs[0][1])
    ref_cfg, ref_checkpoint = ETT.load_checkpoint_config(ref_ckpt_path, ref_run_dir, device)
    stats_path = ref_run_dir / "dataset_stats.pt"
    dataset, data_path = ETT.build_shared_dataset(ref_cfg, stats_path, args.split, ref_run_dir)

    field_names = list(ref_cfg.get("FIELD_NAMES", ref_cfg.get("field_names", [])) or [])
    if not field_names:
        field_names = [f"field_{i}" for i in range(dataset.num_fields)]
    fi, fj = (field_names.index(n) for n in args.pair)
    print(f"[*] fields = {field_names}; pair = {args.pair} -> channels ({fi}, {fj})")
    print(f"[*] data = {data_path}")

    cond_fields = (
        EC.ensure_list(args.cond_fields) if args.cond_fields is not None
        else EC.ensure_list(ref_cfg.get("vis_cond_fields"))
    )
    if not cond_fields:
        cond_fields = EC.ensure_list(ref_cfg.get("cond_fields", [ref_cfg.get("cond_field", 2)]))
    if args.n_obs_list is not None:
        n_obs_list = EC.broadcast_per_field(
            args.n_obs_list, cond_fields, "n_obs_list",
            source_fields=ref_cfg.get("cond_fields", [ref_cfg.get("cond_field", 2)]))
    else:
        default_obs = ref_cfg.get("vis_n_obs_list",
                                  ref_cfg.get("n_obs_max_list", [ref_cfg.get("n_obs_max", 256)]))
        default_src = (ref_cfg.get("vis_cond_fields") if ref_cfg.get("vis_n_obs_list") is not None
                       else ref_cfg.get("cond_fields", [ref_cfg.get("cond_field", 2)]))
        n_obs_list = EC.broadcast_per_field(default_obs, cond_fields, "n_obs_list",
                                            source_fields=default_src)
    print(f"[*] cond_fields = {cond_fields}; n_obs_list = {n_obs_list}")

    # ---- reconstruct -------------------------------------------------------
    labels: List[str] = []
    fields: Dict[str, np.ndarray] = {}     # label -> (N, C)
    coords_np: np.ndarray | None = None
    meta: Dict[str, Any] = {}

    for label, spec in model_specs:
        ckpt_path, run_dir = EC.choose_checkpoint(spec)
        if label == model_specs[0][0]:
            cfg, checkpoint = ref_cfg, ref_checkpoint
        else:
            cfg, checkpoint = ETT.load_checkpoint_config(ckpt_path, run_dir, device)
        model = ETT.build_loaded_model(cfg, checkpoint, dataset, device)
        coords, truth, recon = ETT.reconstruct(
            model=model, dataset=dataset, device=device,
            snapshot_index=args.snapshot_index, cond_fields=cond_fields,
            n_obs_list=n_obs_list, args=args,
        )
        if coords_np is None:
            coords_np = coords[0].detach().cpu().numpy()
            fields["truth"] = truth[0].detach().cpu().numpy()
        fields[label] = recon[0].detach().cpu().numpy()
        labels.append(label)
        rl2 = ETT.per_field_relative_l2(recon, truth)
        meta[label] = {
            "checkpoint": str(ckpt_path),
            "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
            "training_mode": cfg.get("training_mode"),
            "rel_l2": {field_names[c]: rl2[c] for c in range(len(field_names))},
        }
        print(f"[*] {label:>11s}: epoch={meta[label]['epoch']}  "
              + "  ".join(f"{field_names[c]} L2={rl2[c]:.3f}" for c in range(len(field_names))))
        del model
        torch.cuda.empty_cache()

    assert coords_np is not None
    series = ["truth"] + labels

    # Optional spatial subsample, applied on the grid so the picture stays a picture.
    grid_shape = getattr(dataset, "grid_shape", None)
    keep = np.arange(coords_np.shape[0])
    if args.stride > 1 and grid_shape is not None:
        ny, nx = grid_shape
        sel = np.zeros((ny, nx), dtype=bool)
        sel[::args.stride, ::args.stride] = True
        keep = np.flatnonzero(sel.reshape(-1))
        grid_shape = (len(range(0, ny, args.stride)), len(range(0, nx, args.stride)))
    coords_np = coords_np[keep]
    for k in fields:
        fields[k] = fields[k][keep]
    print(f"[*] {coords_np.shape[0]} points, grid_shape = {grid_shape}")

    # ---- shared filtration frame ------------------------------------------
    sign = -1.0 if args.superlevel else 1.0
    vi_list, _, _ = _norm_shared([sign * fields[s][:, fi] for s in series])
    vj_list, _, _ = _norm_shared([sign * fields[s][:, fj] for s in series])
    vi = {s: vi_list[k] for k, s in enumerate(series)}
    vj = {s: vj_list[k] for k, s in enumerate(series)}

    basepoints, directions = _fibered_line_fan(
        np.concatenate([vi[s] for s in series]),
        np.concatenate([vj[s] for s in series]),
        int(args.num_directions),
    )
    angles = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))

    print(f"[*] building Alpha complex on {coords_np.shape[0]} points ...", flush=True)
    t0 = time.time()
    base = _base_simplices(torch.as_tensor(coords_np, dtype=torch.float64))
    print(f"[*] complex built in {time.time() - t0:.1f}s ({base.n_simplices} simplices)")

    # ---- fibered barcodes --------------------------------------------------
    degrees = tuple(int(d) for d in args.degrees)
    out: Dict[str, np.ndarray] = {}
    dists: Dict[Tuple[str, int], List[float]] = {(s, d): [] for s in labels for d in degrees}

    t0 = time.time()
    for line in range(directions.shape[0]):
        d0, d1 = float(directions[line, 0]), float(directions[line, 1])
        b0, b1 = float(basepoints[line, 0]), float(basepoints[line, 1])
        g = {s: np.maximum((vi[s] - b0) / d0, (vj[s] - b1) / d1) for s in series}
        cap = float(max(g[s].max() for s in series))
        gens = {s: _lower_star_generators(g[s], base, degrees) for s in series}
        gt_t = torch.as_tensor(g["truth"], dtype=torch.float64)
        for k, deg in enumerate(degrees):
            dgm_ref = _lower_star_diagram_tensor(gt_t, gens["truth"][k][0], gens["truth"][k][1], cap=cap)
            out[f"truth|d{deg}|l{line}"] = dgm_ref.numpy()
            for s in labels:
                gs_t = torch.as_tensor(g[s], dtype=torch.float64)
                dgm = _lower_star_diagram_tensor(gs_t, gens[s][k][0], gens[s][k][1], cap=cap)
                out[f"{s}|d{deg}|l{line}"] = dgm.numpy()
                dists[(s, deg)].append(
                    float(_diagram_wasserstein_diff(dgm, dgm_ref, order=1.0, metric="l1")))
        print(f"    line {line + 1}/{directions.shape[0]}  angle={angles[line]:5.1f}deg  "
              f"cap={cap:.3f}  "
              + "  ".join(f"H{d}:{out[f'truth|d{d}|l{line}'].shape[0]}" for d in degrees),
              flush=True)
    print(f"[*] barcodes in {time.time() - t0:.1f}s")

    # ---- native (loss-convention) numbers, if a prior eval left them -------
    native: Dict[str, Any] = {}
    prior = sorted(DEMO_DIR.glob("Save_PhyCoEval/topo_trainmatched/*/results.json"))
    if prior:
        try:
            res = json.loads(prior[-1].read_text())
            native = {"source": str(prior[-1]), "rows": res.get("rows", res)}
        except Exception as exc:  # a missing convenience annotation is not fatal
            print(f"[!] could not read {prior[-1]}: {exc}")

    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (
        DEMO_DIR / "Save_PhyCoEval" / "fibered_barcode" / stamp / "barcodes.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        angles=angles, basepoints=basepoints, directions=directions,
        series=np.array(series), labels=np.array(labels), degrees=np.array(degrees),
        pair=np.array(args.pair), field_names=np.array(field_names),
        snapshot=np.array(args.snapshot_index), superlevel=np.array(bool(args.superlevel)),
        grid_shape=np.array(grid_shape if grid_shape is not None else (0, 0)),
        **{f"field|{s}|{args.pair[0]}": fields[s][:, fi] for s in series},
        **{f"field|{s}|{args.pair[1]}": fields[s][:, fj] for s in series},
        **{f"wdist|{s}|d{d}": np.array(dists[(s, d)]) for s in labels for d in degrees},
        meta=np.array(json.dumps(meta)), native=np.array(json.dumps(native)),
        **out,
    )
    print(f"[*] wrote {out_path}")

    print(f"\n=== mean per-line W1 to ground truth (shared frame), pair {args.pair} ===")
    print(f"{'model':<14s}" + "".join(f"{f'H{d}':>12s}" for d in degrees))
    for s in labels:
        print(f"{s:<14s}" + "".join(f"{np.mean(dists[(s, d)]):>12.5f}" for d in degrees))


if __name__ == "__main__":
    main()
