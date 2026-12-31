# -*- coding: utf-8 -*-
"""Puente con PyVRP en procesos aparte (spawn): PyVRP instalado (>= 0.13: ILS) o una versión fija instalada
en una carpeta propia (p. ej. 0.12.2: HGS). Una semilla por proceso; se queda la mejor. Arranque en
caliente (initial_solution) en PyVRP >= 0.13."""
import importlib.util
import multiprocessing as mp
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from .instances import check_solution, routes_cost

CARPETA = os.path.abspath(os.environ.get("RACER_PYVRP_DIR", "_pyvrp"))   # trabajador y versiones aparte
_PYVRP_SRC = '''
import gc, sys, time
_CACHE = {}                                              # sólo la última instancia: cada matriz ocupa mucho

def iniciar(ruta_extra):
    """Inicializador del proceso: ruta_extra = carpeta con otra versión de PyVRP (o None)."""
    if ruta_extra and ruta_extra not in sys.path:
        sys.path.insert(0, ruta_extra)
    import pyvrp  # noqa: F401

def version():
    import pyvrp
    from importlib.metadata import version as v
    return getattr(pyvrp, "__version__", None) or v("pyvrp"), pyvrp.__file__

def _leer(ruta_vrp):
    from pyvrp import read
    if ruta_vrp not in _CACHE:
        _CACHE.clear()                                   # fuera del tiempo medido (t0 se toma después)
        gc.collect()
        _CACHE[ruta_vrp] = read(ruta_vrp, round_func="round")
    return _CACHE[ruta_vrp]

def precargar(ruta_vrp):
    _leer(ruta_vrp)
    return True

def _rutas(b, nd):
    rutas = []
    for r in b.routes():
        if hasattr(r, "visits"):                         # PyVRP <= 0.12
            rutas.append([0] + [int(v) - nd + 1 for v in r.visits()] + [0])
        else:                                            # PyVRP >= 0.13
            rutas.append([0] + [nd + int(a.idx) for a in r if a.is_client()] + [0])
    return rutas

def construir(ruta_vrp, semilla):
    """Constructor de PyVRP >= 0.13 (el de solve): solución aleatoria + búsqueda local exhaustiva.
    Devuelve (rutas, coste, segundos, factible). El tiempo incluye vecindarios y operadores."""
    from pyvrp import RandomNumberGenerator, Solution, PenaltyManager
    from pyvrp.solve import SolveParams
    from pyvrp.search import LocalSearch, PerturbationManager, compute_neighbours
    data = _leer(ruta_vrp)
    t0 = time.perf_counter()
    p = SolveParams()
    rng = RandomNumberGenerator(seed=semilla)
    ls = LocalSearch(data, rng, compute_neighbours(data, p.neighbourhood), PerturbationManager(p.perturbation))
    for op in p.operators:
        if op.supports(data):
            ls.add_operator(op(data))
    pm = PenaltyManager(p.penalty.midpoint_penalties(data), p.penalty)
    sol = ls(Solution.make_random(data, rng), pm.max_cost_evaluator(), exhaustive=True)
    el = time.perf_counter() - t0
    return _rutas(sol, data.num_depots), float(sol.distance()), el, bool(sol.is_feasible())

def resolver(ruta_vrp, segundos, semilla, inicial=None):
    """Una ejecución. Devuelve (rutas [0,...,0], coste, segundos, factible, curva [(t, mejor coste)]).
    inicial: rutas [0,...,0] para arrancar en caliente (sólo PyVRP >= 0.13)."""
    from pyvrp import solve, Solution
    from pyvrp.stop import MaxRuntime
    data = _leer(ruta_vrp)
    kw = {}
    if inicial is not None:
        nd = data.num_depots
        kw["initial_solution"] = Solution(data, [[int(v) - nd for v in r if v != 0] for r in inicial if len(r) > 2])
    t0 = time.perf_counter()
    res = solve(data, stop=MaxRuntime(segundos), seed=semilla, collect_stats=True, display=False, **kw)
    el = time.perf_counter() - t0
    b = res.best
    nd = data.num_depots
    rutas = []
    for r in b.routes():
        if hasattr(r, "visits"):                         # PyVRP <= 0.12
            rutas.append([0] + [int(v) - nd + 1 for v in r.visits()] + [0])
        else:                                            # PyVRP >= 0.13
            rutas.append([0] + [nd + int(a.idx) for a in r if a.is_client()] + [0])
    st = res.stats
    t, curva, mejor = 0.0, [], float("inf")
    datos = getattr(st, "data", None) or getattr(st, "feas_stats", [])
    for dt, d in zip(st.runtimes, datos):
        t += dt
        c = getattr(d, "best_cost", float("inf"))
        if getattr(d, "best_feas", True) and 0 < c < mejor:
            mejor = c
            curva.append((t, float(c)))
    return rutas, float(b.distance()), el, bool(b.is_feasible()), curva
'''
_POOLS = {}


def _carpeta_version(version):
    """Carpeta con PyVRP==version instalado aparte (pip --target), o None para el instalado."""
    if version is None:
        if importlib.util.find_spec("pyvrp") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyvrp"])
        return None
    carpeta = os.path.join(CARPETA, f"pyvrp_{version}")
    if not os.path.isdir(os.path.join(carpeta, "pyvrp")):
        print(f"Instalando PyVRP {version} en {carpeta} ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", carpeta,
                               f"pyvrp=={version}"])
    return carpeta


def pool(version=None, procesos=None):
    """Pool de procesos 'spawn' para una versión de PyVRP -> (pool, versión, rutas precargadas)."""
    procesos = procesos or cfg.procesos_defecto()
    clave = (version, procesos)
    if clave not in _POOLS:
        os.makedirs(CARPETA, exist_ok=True)
        with open(os.path.join(CARPETA, "pyvrp_trabajador.py"), "w", encoding="utf-8") as fh:
            fh.write(_PYVRP_SRC)
        if CARPETA not in sys.path:
            sys.path.insert(0, CARPETA)
        import pyvrp_trabajador
        carpeta = _carpeta_version(version)
        ex = ProcessPoolExecutor(max_workers=procesos, mp_context=mp.get_context("spawn"),
                                 initializer=pyvrp_trabajador.iniciar, initargs=(carpeta,))
        v, f = ex.submit(pyvrp_trabajador.version).result()
        _POOLS[clave] = (ex, v, set())
        print(f"PyVRP {v} ({'HGS' if es_hgs(v) else 'ILS'}) | {procesos} procesos | {f}", flush=True)
    return _POOLS[clave]


def es_hgs(v):
    return tuple(map(int, v.split(".")[:2])) < (0, 13)


def cerrar():
    for ex, _, _ in _POOLS.values():
        ex.shutdown(cancel_futures=True)
    _POOLS.clear()


def _validar(sol, coste, I, contexto):
    ok, err = check_solution(sol, I["demand"], I["capacity"])
    c = float(routes_cost(sol, I["D"]))
    if not ok or not np.isclose(c, coste, rtol=1e-10, atol=1e-6):
        raise RuntimeError(f"{contexto}: {err} (coste {coste} vs recalculado {c})")
    return [list(map(int, r)) for r in sol], c


def _precargar(ex, precargadas, ruta, procesos):
    import pyvrp_trabajador
    if ruta not in precargadas:                    # lectura y arranque fuera del tiempo medido
        list(ex.map(pyvrp_trabajador.precargar, [ruta] * procesos))
        list(ex.map(pyvrp_trabajador.resolver, [ruta] * procesos, [0.05] * procesos, range(procesos)))
        precargadas.clear()                        # los procesos sólo guardan la última instancia
        precargadas.add(ruta)


def preparar(I, version=None, procesos=None):
    """Crea el pool y precarga la instancia en todos los procesos (fuera de los tiempos medidos)."""
    procesos = procesos or cfg.procesos_defecto()
    ex, v, precargadas = pool(version, procesos)
    _precargar(ex, precargadas, I["ruta"], procesos)
    return v


def correr(I, rep, tiempo, version=None, procesos=None, inicial=None, t_offset=0.0):
    """`procesos` ejecuciones de PyVRP en paralelo (semillas rep*procesos+k+1) con `tiempo` segundos;
    inicial = rutas de arranque (PyVRP >= 0.13). Devuelve dict(min_coste, min_rutas, tiempo, traza)."""
    procesos = procesos or cfg.procesos_defecto()
    ex, v, precargadas = pool(version, procesos)
    import pyvrp_trabajador
    if inicial is not None and es_hgs(v):
        raise RuntimeError(f"PyVRP {v} (HGS) no admite solución inicial.")
    ruta = I["ruta"]
    _precargar(ex, precargadas, ruta, procesos)
    sems = [rep * procesos + k + 1 for k in range(procesos)]
    runs = list(ex.map(pyvrp_trabajador.resolver, [ruta] * procesos, [max(0.05, tiempo)] * procesos, sems,
                       [inicial] * procesos))
    fact = [(r[0], r[1]) for r in runs if r[3]]
    if not fact:
        raise RuntimeError(f"PyVRP sin solución factible en {I.get('name')} (rep {rep})")
    rutas, coste = min(fact, key=lambda t: (t[1], len(t[0])))
    s, c = _validar(rutas, coste, I, f"{I.get('name')}/PyVRP")
    ev = sorted((t, cc) for r in runs for t, cc in r[4])
    traza, mejor = [], np.inf
    for t, cc in ev:
        if cc < mejor:
            mejor = cc
            traza.append(dict(t=t_offset + t, coste=cc, rutas=np.nan, coste_min_rutas=cc, min_rutas=np.nan))
    return dict(min_coste=(c, s), min_rutas=(c, s), tiempo=max(r[2] for r in runs), traza=traza,
                info=dict(version=v, procesos=procesos,
                          costes=[(s, r[1], len(r[0])) for s, r in zip(sems, runs) if r[3]]))


def construir_pyvrp(I, rep):
    """Constructor de PyVRP >= 0.13 en un proceso: (rutas, coste, segundos, factible)."""
    ex, v, precargadas = pool(None, 1)
    import pyvrp_trabajador
    if es_hgs(v):
        raise RuntimeError("PyVRP-init necesita PyVRP >= 0.13.")
    _precargar(ex, precargadas, I["ruta"], 1)
    return ex.submit(pyvrp_trabajador.construir, I["ruta"], int(rep) + 1).result()
