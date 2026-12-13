# racer-cvrp

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25166026.svg)](https://doi.org/10.5281/zenodo.25166026)

**RACER** (*Route Absorption Construction with Exact Re-evaluation*) is a constructive heuristic for the
Capacitated Vehicle Routing Problem (CVRP). It starts from one route per customer and repeatedly dissolves the route
whose customers can be reinserted into the other routes at minimum total cost. RACER caches the reinsertion plan of
every candidate route and re-simulates only the candidates that the last absorption can affect; it provably follows
the same trajectory as the exhaustive procedure (RAC) while doing far fewer simulations. A granular variant
(`RACERgK`, reinsertion restricted to the K nearest neighbours) scales to 30 000 customers.

The package also contains the baselines and the improvement engine used in the paper: Clarke–Wright (CW), randomized
parametric savings (RCW), classical insertion heuristics, an ejection-pool route reduction, VND, an iterated local
search (ILS) and a bridge to PyVRP. Everything is written in Python and compiled with Numba.

This repository accompanies the paper

> V. García Carrasco. *RACER: Exact lazy route absorption as a fleet-minimal constructor and warm start for
> large-scale capacitated vehicle routing.* Submitted to *Computers & Operations Research*.

and contains the code, the configuration of every experiment, the raw results and the scripts that turn them into the
tables and figures of the paper. The internal comments, configuration names and CSV column headers are in Spanish.

## Installation

```bash
pip install -e ".[experiments,pyvrp,dev]"     # Python >= 3.10; numpy and numba are the only core dependencies
pytest                                         # 47 tests, about 1 minute (includes the RAC = RACER equivalence)
```

The notebook and the scripts also run without installing, from the repository root (they add `src/` to the path).

## Quick start

```python
import racer as R
R.configurar(hilos=0, float32=True, data_dir="instances")     # 0 = all Numba threads
I = R.get_instance("X-n401-k29")
c = R.construir("RACER", I)            # dict: min_coste=(cost, routes), min_rutas=(cost, routes), tiempo, info
c = R.construir("RACERg50", I)         # granular variant, K = 50 (the value used in the paper)
r = R.resolver("RACERg50+EP-ILS-RVNDi", I, rep=0, tiempo=8.0)  # construction + improvement, 8 s in total
```

Command line: `racer solve X-n1001-k43 --metodo RACER+EP-ILS-RVNDi --s100 2` and `racer info`.

**Constructor names**: `CW`, `CWg200`, `RCW`, `RCWg200`, `RAC`, `RAC-control` (RACER's code re-simulating every
candidate), `RACER`, `RACERgK`, `RACER[r2]` (regret-2), `CI`, `SWEEP-CI`, `REGRET2`, `PyVRP-init`.
**Methods**: `<constructor>+<improvement>`, e.g. `RACERg50+EP-ILS-RVNDi` (ejection pool + ILS, the engine of the
paper), `RCWg200+EP-ILS-RVNDi`, `RACERg50+PyVRP-ILS` (PyVRP's ILS warm-started from RACER), and the rival `PyVRP-ILS`.
Budgets are total wall-clock times with construction included (`tiempo_s`, or `s_100` seconds per 100 customers).

## Reproducing the paper

| Paper | Configuration(s) | Results |
|---|---|---|
| Table 1 (RAC vs RACER, one thread) | `configs/D0b_rac_vs_racer_1hilo.json` | `results/D0b_rac_vs_racer_1hilo/` |
| Table 2, Fig. 1 (empirical complexity) | `configs/F1_complejidad_1hilo.json`, `configs/F2_complejidad_16hilos.json` | `results/F1_*`, `results/F2_*` |
| Table 3 (choice of K) | `D7a_granular_K`, `D6_limite_constructores`, `D6b_rcw_curva_XXL`, `D7b_granular_completo_XL` | same names |
| Table 4 (best of k RCW starts, X) | `configs/D1c_rcw_arranques.json` | `results/D1c_rcw_arranques/` |
| Table 5, Fig. 2 (equal construction time, XXL) | `configs/D6b_rcw_curva_XXL.json` | `results/D6b_rcw_curva_XXL/` |
| Table 6 (published constructors, XXL) | `D6_limite_constructores`, `D6b_rcw_curva_XXL` | same names |
| Table 7 (classical constructors of VeRyPy) | `experiments/baselines_verypy.py` | `results/V1_verypy_X/` |
| Table 8 (warm start of PyVRP-ILS) | `configs/D4_arranque_pyvrp.json`, `configs/F6_arranque_pyvrp_XL.json` | `results/D4_*`, `results/F6_*` |
| Tables 9–10, Fig. 3 (same engine) | `configs/D2_decisivo_X.json`, `configs/F3`, `F4`, `F5` | `results/D2_*`, `results/F3_*`–`F5_*` |
| Constructor quality on X (fleet, D1) | `configs/D1_constructores.json` | `results/D1_constructores/` |

```bash
python scripts/experimento.py configs/F5_motor_XL.json --reanudar   # run one experiment (resumable)
python scripts/tablas_articulo1.py                                  # tables of the paper from results/ (no runs)
python scripts/figuras_articulo1.py results figs                    # figures of the paper from results/
python scripts/comprobar_articulo1.py                               # re-runs the deterministic constructors and
                                                                    # checks costs, routes and simulation counts
```

Configurations `F1`–`F6` are the final campaign (code v0.8.8, K = 50); `D*` are development runs, some of them made
with earlier versions of the package (the version is recorded in each `meta.json`). Times depend on the machine: the
paper used an AMD Ryzen 7 260 (8 cores, 16 threads), 32 GB RAM, Windows 11, Python 3.12, NumPy 2.4 and Numba 0.65.
Costs of the deterministic constructors do not, and `scripts/comprobar_articulo1.py` checks them against the stored
results. Results that include an improvement phase depend on the number of iterations performed within the time
budget, so they vary between machines and sessions; this is why every comparison in the paper is made within one
session.

The VeRyPy baselines need `pip install --no-deps git+https://github.com/yorak/VeRyPy` (commit `8698f91`).

## Notebook

`notebooks/RACER_banco.ipynb` (generated by `notebooks/build_notebook.py`) runs the same code interactively:
constructor experiments, construction + improvement with evolution curves, paired comparisons, loading of stored
campaigns and the deterministic check of the paper results.

## Repository layout

```
src/racer/         package: constructors (cw, rac, lazy, linked, otros), improvement (vnd, vndi, ep, ils),
                   method names (constructores.py, resolver.py), experiment bench (banco.py), PyVRP bridge
configs/           experiment configurations (JSON)
scripts/           experimento.py (runs a configuration), tablas/figuras/comprobar_articulo1.py
experiments/       verificacion_equivalencia.py (adversarial RAC = RACER bank), baselines_verypy.py
results/           one folder per experiment: ejecuciones.csv, resumen.csv, meta.json, trazas.csv, figuras/
instances/         X, XL and XXL instances with their best known solutions (see instances/README.md)
notebooks/         interactive notebook
tests/             equivalence, feasibility and determinism tests
```

## Licence and citation

MIT licence (`LICENSE`). If you use this software, please cite it as described in `CITATION.cff`
(archived release: https://doi.org/10.5281/zenodo.25166026).
