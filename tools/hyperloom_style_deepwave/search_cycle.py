#!/usr/bin/env python
"""Baseline + short Hyperloom-style search cycle for Deepwave HIP on MI300X."""

from __future__ import annotations

import rocm_preload  # noqa: F401

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Repo root + this package dir on sys.path
_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(_HERE))

from run_once import median_of, run_once  # noqa: E402
from validate import validate_candidate  # noqa: E402


# 2-D meso (512², nt=1000): longer compute-bound case than 3-D meso (~35 ms on MI300X).
BASELINE_KNOBS: dict[str, Any] = {
    "name": "baseline",
    "propagator": "scalar",
    "ndim": 2,
    "accuracy": 4,
    "dtype": "float32",
    "mode": "forward",
    "tier": "meso",
    "n_shots": 1,
    "device": "cuda",
    "backend": "compiled",
    "omp_num_threads": 8,
    "hip_visible_devices": "0",
}

# same_problem: True when accuracy/dtype/grid match baseline (fair wall compare).
def _cand(name: str, *, same_problem: bool, **overrides: Any) -> dict[str, Any]:
    knobs = dict(BASELINE_KNOBS)
    knobs.update(overrides)
    knobs["name"] = name
    knobs["same_problem"] = same_problem
    return knobs


DEFAULT_CANDIDATES: list[dict[str, Any]] = [
    _cand("acc2", same_problem=False, accuracy=2),
    _cand("acc8", same_problem=False, accuracy=8),
    _cand("f64", same_problem=False, dtype="float64"),
    _cand("shots4", same_problem=True, n_shots=4),
    _cand("shots8", same_problem=True, n_shots=8),
    _cand("omp4", same_problem=True, omp_num_threads=4),
    _cand("omp16", same_problem=True, omp_num_threads=16),
    _cand("fwdbwd", same_problem=False, mode="forward_backward"),
    _cand("scalar3d_meso", same_problem=False, ndim=3),
]


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(runs),
        "errors": [r.get("error") for r in runs],
        "wall_s": [r.get("wall_s") for r in runs],
        "median_s": [r.get("median_s") for r in runs],
        "mcells_per_s": [r.get("mcells_per_s") for r in runs],
        "median_of_median_s": median_of(runs, "median_s"),
        "fidelity_ok": [((r.get("fidelity") or {}).get("ok")) for r in runs],
        "residual_frac": [
            ((r.get("fidelity") or {}).get("residual_frac")) for r in runs
        ],
    }


def run_cycle(
    out_root: Path,
    *,
    n_baseline: int = 3,
    n_candidate: int = 2,
    reps: int = 3,
    warmup: int = 1,
    budget_s: float = 5400.0,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    candidates = candidates or DEFAULT_CANDIDATES

    cycle: dict[str, Any] = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_knobs": BASELINE_KNOBS,
        "baseline_runs": [],
        "candidates": [],
        "champion": None,
        "budget_s": budget_s,
    }

    print(f"[cycle] baseline x{n_baseline}: {BASELINE_KNOBS}", flush=True)
    base_runs: list[dict[str, Any]] = []
    for i in range(n_baseline):
        if time.perf_counter() - t_start > budget_s:
            break
        wd = out_root / "baseline" / f"run_{i}"
        # Fidelity once on first baseline run (CPU reference is expensive at meso).
        r = run_once(wd, BASELINE_KNOBS, reps=reps, warmup=warmup, check_fid=(i == 0))
        # Drop bulky raw for cycle JSON
        slim = {k: v for k, v in r.items() if k != "raw"}
        base_runs.append(slim)
        print(
            f"  baseline[{i}] median_s={r.get('median_s')} "
            f"mcells={r.get('mcells_per_s')} err={r.get('error')} "
            f"fid={ (r.get('fidelity') or {}).get('ok') }",
            flush=True,
        )

    cycle["baseline_runs"] = base_runs
    cycle["baseline_summary"] = _summarize(base_runs)
    base_median = cycle["baseline_summary"]["median_of_median_s"]
    if base_median is None:
        cycle["error"] = "baseline produced no valid timings"
        cycle["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out_root / "cycle_result.json").write_text(json.dumps(cycle, indent=2))
        return cycle

    base_fid = next(
        (r.get("fidelity") for r in base_runs if (r.get("fidelity") or {}).get("ok") is not None),
        {"ok": False, "error": "no baseline fidelity"},
    )
    if not base_fid.get("ok") and not base_fid.get("skipped"):
        print(f"[cycle] WARNING baseline fidelity: {base_fid}", flush=True)

    champion = {
        "name": "baseline",
        "knobs": BASELINE_KNOBS,
        "median_s": base_median,
        "speedup": 0.0,
    }

    for cand in candidates:
        if time.perf_counter() - t_start > budget_s:
            print("[cycle] budget exhausted", flush=True)
            break
        name = cand["name"]
        same_problem = bool(cand.get("same_problem", False))
        print(f"[cycle] candidate {name} x{n_candidate}", flush=True)
        runs: list[dict[str, Any]] = []
        for i in range(n_candidate):
            if time.perf_counter() - t_start > budget_s:
                break
            wd = out_root / "candidates" / name / f"run_{i}"
            r = run_once(
                wd, cand, reps=reps, warmup=warmup, check_fid=(i == 0)
            )
            slim = {k: v for k, v in r.items() if k != "raw"}
            runs.append(slim)
            print(
                f"  {name}[{i}] median_s={r.get('median_s')} "
                f"mcells={r.get('mcells_per_s')} err={r.get('error')} "
                f"fid={ (r.get('fidelity') or {}).get('ok') }",
                flush=True,
            )

        summary = _summarize(runs)
        cand_median = summary["median_of_median_s"]
        # Prefer first-run fidelity
        fid = next((r.get("fidelity") for r in runs if r.get("fidelity")), None)
        # For same_problem candidates without per-run fidelity (skipped), reuse baseline fid
        if fid and fid.get("skipped") and same_problem:
            fid = base_fid

        decision = validate_candidate(
            baseline_median_s=float(champion["median_s"]),
            candidate_median_s=cand_median,
            fidelity=fid,
            same_problem=same_problem,
        )
        # For batch n_shots, wall time grows; compare per-shot effective rate
        if same_problem and cand.get("n_shots", 1) != BASELINE_KNOBS.get("n_shots", 1):
            # Re-evaluate using per-shot wall as fairer metric
            base_per = float(champion["median_s"]) / float(BASELINE_KNOBS.get("n_shots", 1))
            cand_per = (
                float(cand_median) / float(cand.get("n_shots", 1))
                if cand_median is not None
                else None
            )
            decision = validate_candidate(
                baseline_median_s=base_per,
                candidate_median_s=cand_per,
                fidelity=fid,
                same_problem=True,
            )
            decision["metric"] = "per_shot_median_s"
            decision["baseline_per_shot_s"] = base_per
            decision["candidate_per_shot_s"] = cand_per

        entry = {
            "name": name,
            "knobs": cand,
            "runs": runs,
            "summary": summary,
            "decision": decision,
        }
        cycle["candidates"].append(entry)
        print(
            f"  -> keep={decision['keep']} speedup={decision.get('speedup')} "
            f"reasons={decision.get('reasons')}",
            flush=True,
        )
        if decision.get("keep"):
            # Only promote single-shot same-problem wall champions. Multi-shot
            # keeps are recorded via per-shot metric but must not poison the
            # wall-time champion used for later omp/thread compares.
            n_shots = int(cand.get("n_shots", 1))
            if (
                same_problem
                and cand_median is not None
                and n_shots == int(BASELINE_KNOBS.get("n_shots", 1))
            ):
                champion = {
                    "name": name,
                    "knobs": cand,
                    "median_s": cand_median,
                    "speedup": decision.get("speedup"),
                    "decision": decision,
                }
            else:
                cycle.setdefault("alt_keeps", []).append(
                    {
                        "name": name,
                        "knobs": cand,
                        "median_s": cand_median,
                        "decision": decision,
                        "same_problem": same_problem,
                    }
                )

    cycle["champion"] = champion
    cycle["finished_utc"] = datetime.now(timezone.utc).isoformat()
    cycle["elapsed_wall_s"] = time.perf_counter() - t_start
    (out_root / "cycle_result.json").write_text(json.dumps(cycle, indent=2, default=str))

    # final.md-style summary
    lines = [
        "# deepwave Hyperloom-style cycle summary",
        "",
        f"- started_utc: {cycle['started_utc']}",
        f"- finished_utc: {cycle['finished_utc']}",
        f"- elapsed_wall_s: {cycle['elapsed_wall_s']}",
        f"- baseline median_s: {base_median}",
        f"- baseline median_s list: {cycle['baseline_summary']['median_s']}",
        f"- baseline wall: {cycle['baseline_summary']['wall_s']}",
        f"- baseline mcells/s: {cycle['baseline_summary']['mcells_per_s']}",
        f"- baseline fidelity residual_frac: {cycle['baseline_summary']['residual_frac']}",
        f"- champion: {champion.get('name')}",
        f"- champion knobs: {json.dumps(champion.get('knobs'))}",
        f"- champion median_s: {champion.get('median_s')}",
        "",
        "## Candidates",
        "",
    ]
    for c in cycle["candidates"]:
        d = c["decision"]
        lines.append(
            f"- **{c['name']}**: keep={d.get('keep')} "
            f"median_s={c['summary'].get('median_of_median_s')} "
            f"speedup={d.get('speedup')} reasons={d.get('reasons')}"
        )
    if cycle.get("alt_keeps"):
        lines.extend(["", "## Alt-numerics keeps", ""])
        for a in cycle["alt_keeps"]:
            lines.append(f"- **{a['name']}**: median_s={a.get('median_s')} decision={a.get('decision')}")
    (out_root / "final.md").write_text("\n".join(lines) + "\n")
    (out_root / "cycle_summary.md").write_text("\n".join(lines) + "\n")
    return cycle


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--n-baseline", type=int, default=3)
    p.add_argument("--n-candidate", type=int, default=2)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--budget-s", type=float, default=5400.0)
    args = p.parse_args()
    cycle = run_cycle(
        args.out_root,
        n_baseline=args.n_baseline,
        n_candidate=args.n_candidate,
        reps=args.reps,
        warmup=args.warmup,
        budget_s=args.budget_s,
    )
    print(json.dumps({"champion": cycle.get("champion"), "elapsed_wall_s": cycle.get("elapsed_wall_s")}, indent=2))
    return 0 if cycle.get("baseline_summary", {}).get("median_of_median_s") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
