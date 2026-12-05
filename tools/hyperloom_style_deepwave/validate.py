"""Keep/revert gates for Deepwave Hyperloom-style candidates."""

from __future__ import annotations

from typing import Any


def validate_candidate(
    *,
    baseline_median_s: float,
    candidate_median_s: float | None,
    fidelity: dict[str, Any] | None,
    same_problem: bool,
    keep_speedup: float = 0.05,
    residual_frac_limit: float = 1e-2,
) -> dict[str, Any]:
    """Return keep decision + reasons.

    Fidelity dict expects keys: ok (bool), residual_frac (float|None), error (str|None).
    When ``same_problem`` is False (accuracy/dtype change), speed gate still applies
    to wall time vs baseline but is labeled as a different numerical problem.
    """
    reasons: list[str] = []
    if candidate_median_s is None or candidate_median_s <= 0:
        return {"keep": False, "speedup": None, "reasons": ["missing/invalid candidate timing"]}

    if not fidelity or not fidelity.get("ok"):
        err = (fidelity or {}).get("error") or "fidelity failed"
        return {"keep": False, "speedup": None, "reasons": [f"fidelity: {err}"]}

    residual_frac = fidelity.get("residual_frac")
    if residual_frac is not None and residual_frac > residual_frac_limit:
        return {
            "keep": False,
            "speedup": None,
            "reasons": [
                f"residual_frac {residual_frac:.3e} > limit {residual_frac_limit:.3e}"
            ],
        }

    speedup = (baseline_median_s - candidate_median_s) / baseline_median_s
    if speedup < keep_speedup:
        reasons.append(
            f"speedup {speedup * 100:.3f}% < keep threshold {keep_speedup * 100:.3f}%"
        )
        return {"keep": False, "speedup": speedup, "reasons": reasons}

    tag = "same-problem" if same_problem else "alt-numerics"
    reasons.append(f"correctness + speedup gates passed ({tag})")
    return {"keep": True, "speedup": speedup, "reasons": reasons}
