# V1 — Classical constructors of VeRyPy on the 22 X instances (Table 7 of paper 1)

- Script: `experiments/baselines_verypy.py --reps 10 --limite 3600` for all methods except Gillett–Miller, and
  `--metodos VRP:GM74 --limite 600` for Gillett–Miller (time limit per instance).
- VeRyPy 0.6.0, commit `8698f91` (github.com/yorak/VeRyPy), installed with `pip install --no-deps`; CMT without LKH
  (VeRyPy's internal 3-opt). racer-cvrp v0.8.8.
- Run on 13-12-2026 on a 2-core cloud machine (Python 3.13). Costs are deterministic (RCW: 10 replicates with fixed
  seeds) and identical to a first run of 28-10-2026; times are not used in the paper. Which instances Gillett–Miller
  completes within 600 s depends on the machine: here all but X-n401-k29, X-n801-k40 and X-n1001-k43.
- "+3opt" columns: VeRyPy's intra-route 3-opt (best accept) applied to the final solution of each constructor.
- Tables: `python scripts/tablas_articulo1.py --tablas T7`.
