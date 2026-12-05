"""Run one Deepwave HIP (or CPU) case with knobs; return metrics + optional fidelity."""

from __future__ import annotations

import rocm_preload  # noqa: F401

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from benchmarks.cases import Case
from benchmarks.harness import run_case
from benchmarks import models


def _apply_env(knobs: dict[str, Any]) -> None:
    omp = knobs.get("omp_num_threads")
    if omp is not None:
        os.environ["OMP_NUM_THREADS"] = str(omp)
        os.environ["MKL_NUM_THREADS"] = str(omp)
        os.environ["OPENBLAS_NUM_THREADS"] = str(omp)
        torch.set_num_threads(int(omp))
    hip_dev = knobs.get("hip_visible_devices")
    if hip_dev is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(hip_dev)
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(hip_dev))


def make_case(knobs: dict[str, Any]) -> Case:
    return Case(
        propagator=knobs.get("propagator", "scalar"),
        ndim=int(knobs.get("ndim", 3)),
        accuracy=int(knobs.get("accuracy", 4)),
        dtype=knobs.get("dtype", "float32"),
        mode=knobs.get("mode", "forward"),
        backend=knobs.get("backend", "compiled"),
        tier=knobs.get("tier", "meso"),
        storage_mode=knobs.get("storage_mode", "device"),
        n_shots=int(knobs.get("n_shots", 1)),
        device=knobs.get("device", "cuda"),
    )


def _receiver_peak_and_residual(
    gpu_out: Any, cpu_out: Any
) -> tuple[float, float, float]:
    """Return (peak_abs, max_abs_diff, residual_frac) on receiver tensors."""
    gpu_tensors = [t for t in gpu_out if isinstance(t, torch.Tensor) and t.ndim >= 2]
    cpu_tensors = [t for t in cpu_out if isinstance(t, torch.Tensor) and t.ndim >= 2]
    # Prefer equal-shaped pairs; fall back to first matching ndim layouts.
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    used = set()
    for g in gpu_tensors:
        for i, c in enumerate(cpu_tensors):
            if i in used:
                continue
            if tuple(g.shape) == tuple(c.shape):
                pairs.append((g.detach().float().cpu(), c.detach().float().cpu()))
                used.add(i)
                break
    if not pairs:
        raise RuntimeError("no matching receiver/wavefield tensors for fidelity check")
    peak = 0.0
    max_diff = 0.0
    for g, c in pairs:
        peak = max(peak, float(g.abs().max()), float(c.abs().max()))
        max_diff = max(max_diff, float((g - c).abs().max()))
    frac = max_diff / peak if peak > 0 else float("inf")
    return peak, max_diff, frac


def check_fidelity(knobs: dict[str, Any]) -> dict[str, Any]:
    """Compare one GPU forward shot vs CPU at the same knobs (receivers).

    Uses a ``micro`` tier clone so HIP correctness is checked without waiting
    on a full meso/macro CPU reference.
    """
    try:
        gpu_knobs = dict(knobs)
        gpu_knobs["device"] = "cuda"
        cpu_knobs = dict(knobs)
        cpu_knobs["device"] = "cpu"
        # Fidelity uses forward-only for a stable receiver compare.
        gpu_knobs["mode"] = "forward"
        cpu_knobs["mode"] = "forward"
        # Keep fidelity shots cheap: micro tier, single shot, same accuracy/dtype.
        gpu_knobs["n_shots"] = 1
        cpu_knobs["n_shots"] = 1
        gpu_knobs["tier"] = "micro"
        cpu_knobs["tier"] = "micro"

        gpu_case = make_case(gpu_knobs)
        cpu_case = make_case(cpu_knobs)
        g_built = models.build_inputs(gpu_case)
        c_built = models.build_inputs(cpu_case)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        g_out = g_built.fn(**g_built.kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        c_out = c_built.fn(**c_built.kwargs)
        peak, max_diff, frac = _receiver_peak_and_residual(g_out, c_out)
        ok = frac <= 1e-2 and all(
            torch.isfinite(t).all()
            for t in g_out
            if isinstance(t, torch.Tensor)
        )
        return {
            "ok": bool(ok),
            "peak_abs": peak,
            "max_abs_diff": max_diff,
            "residual_frac": frac,
            "error": None if ok else f"residual_frac={frac:.3e}",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "peak_abs": None,
            "max_abs_diff": None,
            "residual_frac": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_once(
    out_dir: Path,
    knobs: dict[str, Any],
    *,
    reps: int = 3,
    warmup: int = 1,
    check_fid: bool = True,
) -> dict[str, Any]:
    """Time one case; optionally attach HIP-vs-CPU fidelity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_env(knobs)
    case = make_case(knobs)
    t0 = time.perf_counter()
    result = run_case(
        case,
        reps=reps,
        warmup=warmup,
        threads=int(knobs.get("omp_num_threads", 8)),
    )
    wall_s = time.perf_counter() - t0
    fidelity = check_fidelity(knobs) if check_fid else {"ok": True, "skipped": True}

    timing = result.get("timing") or {}
    metrics: dict[str, Any] = {
        "name": knobs.get("name", case.name),
        "knobs": knobs,
        "case_name": case.name,
        "wall_s": wall_s,
        "error": result.get("error"),
        "timing": timing,
        "median_s": timing.get("total_median_s"),
        "mad_s": timing.get("total_mad_s"),
        "mcells_per_s": result.get("mcells_per_s"),
        "cuda_max_memory_allocated_bytes": result.get(
            "cuda_max_memory_allocated_bytes"
        ),
        "vmhwm_bytes": result.get("vmhwm_bytes"),
        "fidelity": fidelity,
        "raw": result,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return metrics


def median_of(runs: list[dict[str, Any]], key: str = "median_s") -> float | None:
    vals = [float(r[key]) for r in runs if r.get(key) is not None and not r.get("error")]
    return float(statistics.median(vals)) if vals else None
