# racer-cvrp

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25166026.svg)](https://doi.org/10.5281/zenodo.25166026)

**RACER** (*Route Absorption Construction with Efficient Re-evaluation*) is a constructive heuristic for the
Capacitated Vehicle Routing Problem (CVRP). It starts from one route per customer and repeatedly dissolves the route
whose customers can be reinserted into the other routes at minimum total cost. RACER caches the reinsertion plan of
every candidate route and re-simulates only the candidates that the last absorption can affect; it provably follows
the same trajectory as the exhaustive procedure (RAC) while doing far fewer simulations. A granular variant
(`RACERgK`, reinsertion restricted to the K nearest neighbours) scales to 30 000 customers.

The package also contains the constructors used as references: Clarke–Wright (CW), randomized parametric savings (RCW)
and classical insertion heuristics. It can hand any of these solutions to two public improvement programs, PyVRP and
FILO2. Everything is written in Python and compiled with Numba. An improvement method of our own (ejection pool, VND
and iterated local search) is also included, but the paper does not use it, except for the descent of Table 10.

This repository accompanies the paper

> V. García Carrasco. *RACER: A route-absorption constructive heuristic for large-scale capacitated vehicle routing.* Manuscript, 2027.

and contains the code, the configuration of every experiment, the raw results and the scripts that turn them into the
tables and figures of the paper. The internal comments, configuration names and CSV column headers are in Spanish.

## Installation

```bash
pip install -e ".[experiments,pyvrp,dev]"     # Python >= 3.10; numpy and numba are the only core dependencies
pytest                                         # 48 tests, about 1 minute (includes the RAC = RACER equivalence)
```

The notebook and the scripts also run without installing, from the repository root (they add `src/` to the path).

## Quick start

```python
import racer as R
R.configurar(hilos=0, float32=True, data_dir="instances")     # 0 = all Numba threads
I = R.get_instance("X-n401-k29")
c = R.construir("RACER", I)            # dict: min_coste=(cost, routes), min_rutas=(cost, routes), tiempo, info
c = R.construir("RACERg50", I)         # granular variant, K = 50 (the value used in the paper)
r = R.resolver("RACERg50+PyVRP-ILS", I, rep=0, tiempo=8.0)     # construction + PyVRP, 8 s in total
```

Command line: `racer solve X-n1001-k43 --metodo RACER+PyVRP-ILS --s100 2` and `racer info`.

**Constructor names**: `CW`, `CWg200`, `RCW`, `RCWg200`, `RAC`, `RAC-control` (RACER's code re-simulating every
candidate), `RACER`, `RACERgK`, `RACER[r2]` (regret-2), `CI`, `SWEEP-CI`, `REGRET2`, `PyVRP-init`.
**Methods**: `<constructor>+<improvement>`, e.g. `RACERg50+PyVRP-ILS` (PyVRP's iterated local search started from RACER),
`RACERg50+FILO2`, or the programs with their own initial solution, `PyVRP-ILS` and `FILO2`.
Budgets are total wall-clock times with construction included (`tiempo_s`, or `s_100` seconds per 100 customers).

## Reproducing the paper

Each file of `configs/` is one experiment, and its results are in the folder of `results/` with the same name. The names say
what is measured and on which instances (`_1h` = one thread, `_12h` = 12 threads, `_1`, `_2`, `_3` = batches of the same
experiment on different instances).

| Paper | Experiments |
|---|---|
| Table 2, RAC and RACER | `rac_racer_X_1h`, `rac_racer_X_12h` |
| Table 3 and Figure 3, growth of the running time | `complejidad_1h`, `complejidad_12h` |
| Table 4, randomized savings on X | `ahorros_X` |
| Table 5, equal construction time by route length | `ahorros_X`, `ahorros_XL`, `ahorros_XXL` |
| Table 6 and Figure 4, equal construction time on the Belgian instances | `ahorros_XXL` |
| Table 7 and number of vehicles, constructors | `constructores_XXL`, `cw_XXL`, `constructores_XL`, `constructores_X` |
| Table 8, classical constructors of VeRyPy | `verypy_X` |
| Table 9 and Figure 5, final solutions with PyVRP | `pyvrp_X_1`, `pyvrp_X_2`, `pyvrp_XL_1`, `pyvrp_XL_2`, `pyvrp_XL_3`, `pyvrp_XXL`, `pyvrp_XXL_2` |
| Table 9 and Figure 5, final solutions with FILO2 | `filo2_XL_1` (also the four Belgian instances up to 7000 customers), `filo2_XL_2`, `filo2_XL_3`, `filo2_XXL` |
| Table 10, shape of the routes | `experiments/forma_rutas.py` |
| Section 3.1, cost along the construction | `experiments/trayectorias.py` |
| Table A.1, choice of K | `vecinos_K`, `constructores_XXL`; check on the other XL instances, `constructores_XL` |

Two instances were measured with PyVRP while the server was running out of memory, which delayed its start by more than 10% of the
time limit in some runs, and they were measured again: XL-n4340-k148 (its first runs are in `descartadas.csv` of `pyvrp_XL_2`) and
Antwerp2 (`pyvrp_XXL_2` replaces it in `pyvrp_XXL`).

`filo2_XXL_control` repeats Flanders2, because that run was interrupted and resumed, and it is not used in the tables.
The first batches (`_1`) contain the 22 X and 13 XL instances on which RACER was developed. The second batch of XL contains the
instances in positions 2 and 4 of every five, with the 100 instances sorted by size, that were not in the first batch, and the third
batch contains the rest. This was fixed before running them, and all the results are reported.

All the results of the paper were obtained on the same server. Results of earlier versions are in release v0.8.8.

```bash
python scripts/experimento.py configs/pyvrp_X_2.json --reanudar     # run one experiment (resumable)
python scripts/tablas_articulo1.py                                  # tables of the paper from results/ (no runs)
python scripts/figuras_articulo1.py                                 # figures of the paper from results/
python scripts/comprobar_articulo1.py                               # re-runs the deterministic constructors and
                                                                    # checks costs, routes and simulation counts
```

Times depend on the machine, which is recorded in the `meta.json` of each experiment. The costs of the deterministic
constructors do not, and `scripts/comprobar_articulo1.py` checks them against the stored results. Results that include an
improvement method depend on the number of iterations performed within the time budget, so they vary between machines; this
is why every comparison in the paper is made within one machine. Gaps are computed with the best known solutions of
`instances/bks.csv`. FILO2 has to be compiled first, on Linux, with `bash scripts/filo2/compilar_filo2.sh`.

The VeRyPy baselines need `pip install --no-deps git+https://github.com/yorak/VeRyPy` (commit `8698f91`),
and run with `configs/verypy_X.json`.

## Notebook

`notebooks/RACER_banco.ipynb` (generated by `notebooks/build_notebook.py`) runs the same code interactively:
constructor experiments, construction + improvement with evolution curves, paired comparisons, loading of stored
campaigns and the deterministic check of the paper results.

## Repository layout

```
src/racer/         package: constructors (cw, rac, lazy, linked, otros), improvement (vnd, vndi, ep, ils),
                   method names (constructores.py, resolver.py), experiment bench (banco.py), PyVRP and FILO2 bridges
configs/           experiment configurations (JSON)
scripts/           experimento.py (runs a configuration), tablas/figuras/comprobar_articulo1.py, ordenar_resultados.py
experiments/       verificacion_equivalencia.py (adversarial RAC = RACER bank), baselines_verypy.py, forma_rutas.py,
                   trayectorias.py
results/           one folder per experiment: ejecuciones.csv, resumen.csv, meta.json, trazas.csv, figuras/
instances/         X, XL and XXL instances with their best known solutions (see instances/README.md)
notebooks/         interactive notebook
tests/             equivalence, feasibility and determinism tests
```

## Licence and citation

MIT licence (`LICENSE`). If you use this software, please cite it as described in `CITATION.cff`
(archived release: https://doi.org/10.5281/zenodo.25166026).
