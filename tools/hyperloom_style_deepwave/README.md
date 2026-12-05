# Hyperloom-style Deepwave search (MI300X / HIP)

Protocol: **baseline → propose → measure → validate → keep/revert → report**.

Mirrors `tools/hyperloom_style_3ph_comp8` from the open-DARTS fork, but targets
Deepwave's compiled HIP propagators on ROCm (`.to("cuda")` device).

## Fixed compute case (default)

- Propagator: `scalar`, 3-D meso (`128³`, `nt=500`), `accuracy=4`, `float32`,
  `mode=forward`, `device=cuda`, `n_shots=1`, `backend=compiled`
- Prefer longer meso/macro FD work over micro toys

## Knobs (first cycle)

| Knob | Candidates | Notes |
|------|------------|-------|
| `accuracy` | 2, 8 | FD order; fidelity checked vs CPU at same knobs |
| `dtype` | float64 | Same |
| `n_shots` | 4, 8 | Batch; same grid/accuracy/dtype as baseline |
| `omp_num_threads` | 4, 16 | Host OpenMP for any CPU helper paths |
| `mode` | forward_backward | Heavier; same accuracy/dtype |

## Gates

1. Hard fail → revert (nonzero exit, NaNs, missing timing)
2. Fidelity: max abs receiver residual vs CPU reference at the **same** knobs
   ≤ `1e-2` of peak (HIP smoke bar from fork README was ~1e-7 of peak on small
   shots; meso GPU uses a looser gate)
3. Speed: keep if median wall improves by **≥ 5%** vs baseline median **and**
   fidelity passes. For knobs that change the numerical problem (accuracy/dtype),
   compare `mcells_per_s` against that candidate's own CPU reference timing is
   not required; compare wall against baseline only when `same_problem=True`
   (`n_shots` / threads / mode variants that keep accuracy+dtype+grid)

## Usage (on Droplet after HIP install)

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate deepwave-hip
export ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export HIP_VISIBLE_DEVICES=0
cd /root/deepwave
python tools/hyperloom_style_deepwave/search_cycle.py \
  --out-root /root/deepwave-opt/cycle \
  --n-baseline 3 --n-candidate 2 --budget-s 5400
```
