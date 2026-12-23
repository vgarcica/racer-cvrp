# -*- coding: utf-8 -*-
"""Registro de constructores con nombres componibles.

    CW, CWg200              Clarke & Wright (paralelo, numba); gK = lista de ahorros de los K vecinos
    RCW, RCWg200            RCW multiarranque (CW paramétrico + selección sesgada); gK = lista de ahorros
                            restringida a los K vecinos; arranques y tiempo según `rcw` (ver RCW_DEFECTO)
    RAC, RACg30             RAC exhaustivo (referencia; gK = reinserción granular)
    RAC-control             RACER con recompute_all=True (mismo código, sin pereza: mide la ganancia lazy)
    RACER, RACERg30         RACER (lazy exacto); gK = reinserción granular con K vecinos
    RACER[r2], RACER[Rr2]   RACER con regret-2 o Rregret-2 (combinables con gK: RACERg30[Rr2])
    A>B                     cadena: B (RACER/RAC) sigue absorbiendo rutas desde la mejor solución de A
                            (p. ej. RCW>RACER, RCWg200>RACERg30, CW>RACER)
    CI, SWEEP-CI, REGRET2   inserción más barata, sweep + CI, regret-2 (referencias monohilo)
    PyVRP-init              constructor de PyVRP >= 0.13 (aleatoria + búsqueda local); sólo en el banco

construir(nombre, I, rep, ...) devuelve dict(soluciones=[...], min_coste=(c, s), min_rutas=(c, s),
tiempo, info). RAC/RACER devuelven dos soluciones (mínimo coste de la trayectoria y final = mínimas rutas).
"""
import re
import time

import numpy as np

from .cw import clarke_wright, randomized_clarke_wright
from .instances import routes_cost
from .lazy import reduce_routes_lazy, reduce_routes_rregret
from .otros import cheapest_insertion, regret2_insertion, sweep_cheapest_insertion
from .rac import reduce_routes

# Parámetros por defecto del RCW. max_arranques: máximo explícito (None = sin máximo);
# t_s / t_s100 / fraccion: límites de tiempo absoluto, por cada 100 clientes y como fracción del
# presupuesto total del método (sólo en construcción + mejora); manda el más estricto.
RCW_DEFECTO = dict(max_arranques=64, t_s=None, t_s100=None, fraccion=0.05, beta=0.3,
                   lam=(0.1, 2.0), mu=(0.0, 1.0), nu=(0.0, 1.0), semilla=12345)

_PATRON = re.compile(r"^(RAC-control|RACER|RAC|RCW|CW)(?:g(\d+))?(?:\[(r2|Rr2)\])?$")
FIJOS = ("CW", "CI", "SWEEP-CI", "REGRET2", "PyVRP-init")


def analizar(nombre):
    """'RACERg30[Rr2]' -> dict(base='RACER', k=30, politica='rregret'). Error claro si no es válido.
    Cadena 'A>B': B (RACER/RAC) continúa la absorción desde la solución de mínimo coste de A."""
    if ">" in nombre:
        partes = nombre.split(">")
        a = [analizar(x) for x in partes]
        for x, ax in zip(partes[1:], a[1:]):
            if ax["base"] not in ("RACER", "RAC", "RAC-control") or ax["politica"] == "rregret":
                raise KeyError(f"{nombre}: tras '>' sólo RACER/RAC (sin [Rr2]), no {x!r}.")
        return dict(base="CADENA", k=None, politica="original", partes=partes)
    if nombre in FIJOS:
        return dict(base=nombre, k=None, politica="original")
    m = _PATRON.match(nombre)
    if not m:
        raise KeyError(f"Constructor desconocido: {nombre!r}. Válidos: {', '.join(FIJOS)}, CWgK, RCW[gK], RAC[gK], "
                       f"RAC-control, RACER[gK][[r2]|[Rr2]] (p. ej. RACERg30, RCWg200, RACER[Rr2]).")
    base, k, pol = m.group(1), m.group(2), m.group(3)
    if base == "CW" and not k and nombre != "CW":
        raise KeyError(nombre)
    if pol and base != "RACER":
        raise KeyError(f"{nombre}: regret-2 / Rregret-2 sólo para RACER.")
    if base == "RAC-control" and k:
        raise KeyError("RAC-control no admite granular (es la referencia sin pereza).")
    return dict(base=base, k=int(k) if k else None,
                politica={None: "original", "r2": "regret", "Rr2": "rregret"}[pol])


def es_aleatorio(nombre):
    """True si el constructor depende de la réplica (semilla)."""
    a = analizar(nombre)
    if a["base"] == "CADENA":
        return any(es_aleatorio(x) for x in a["partes"])
    return a["base"] in ("RCW", "PyVRP-init") or a["politica"] == "rregret"


def limite_rcw(rcw, n_clientes, presupuesto=None):
    """Segundos del RCW según su configuración (None = sin límite de tiempo)."""
    lims = [rcw.get("t_s"), None if rcw.get("t_s100") is None else rcw["t_s100"] * n_clientes / 100,
            None if (rcw.get("fraccion") is None or presupuesto is None) else rcw["fraccion"] * presupuesto]
    lims = [x for x in lims if x is not None]
    return min(lims) if lims else None


def construir(nombre, I, rep=0, rcw=None, presupuesto=None, hilos=None):
    """Ejecuta el constructor `nombre` sobre la instancia I. rep = réplica (semilla de los aleatorios).
    rcw: parámetros del RCW (se combinan con RCW_DEFECTO); presupuesto: tiempo total del método completo
    (para la fracción del RCW)."""
    a = analizar(nombre)
    D, dem, Q = I["D"], I["demand"], I["capacity"]
    n = len(dem) - 1
    geo = dict(coords=I.get("coords"), ewt=I.get("ewt") or "")   # vecinos con árbol k-d y modo sin matriz
    if D is None and a["base"] not in ("RACER", "RAC-control"):
        raise ValueError(f"{nombre} necesita la matriz de distancias (configurar(sin_matriz_desde=...)).")
    info = {}
    t0 = time.perf_counter()
    base, k = a["base"], a["k"]
    if base == "CADENA":                           # A>B: B continúa la absorción desde la mejor de A
        C = construir(a["partes"][0], I, rep, rcw=rcw, presupuesto=presupuesto, hilos=hilos)
        sols, info = list(C["soluciones"]), dict(C["info"], rutas_inicio=len(C["min_coste"][1]))
        inicio = C["min_coste"][1]
        for x in a["partes"][1:]:
            b = analizar(x)
            if b["base"] == "RAC":
                s, c, i = reduce_routes(D, dem, Q, routes=inicio, granular_k=b["k"], track_best_cost=True)
            else:
                s, c, i = reduce_routes_lazy(D, dem, Q, routes=inicio, granular_k=b["k"], track_best_cost=True,
                                             insertion_policy=b["politica"], regret_k=2,
                                             recompute_all=(b["base"] == "RAC-control"), **geo)
            sols += [s, i["best_cost_solution"][1]]
            inicio = i["best_cost_solution"][1]
        info["rutas_absorbidas"] = info["rutas_inicio"] - min(len(x) for x in sols)
    elif base == "CW" and k is None:
        sols = [clarke_wright(D, dem, Q)]
    elif base == "CW":                             # CW sobre la lista de ahorros granular (k vecinos)
        sols = [randomized_clarke_wright(D, dem, Q, n_starts=1, granular_k=k, workers=1)]
    elif base == "RCW":
        p = dict(RCW_DEFECTO, **(rcw or {}))
        s, info = randomized_clarke_wright(
            D, dem, Q, seed=int(p["semilla"]) + int(rep), n_starts=p["max_arranques"], beta=p["beta"],
            lam=tuple(p["lam"]), mu=tuple(p["mu"]), nu=tuple(p["nu"]), granular_k=k, workers=hilos,
            return_info=True, tiempo=limite_rcw(p, n, presupuesto))
        sols = [s]
        info = dict(arranques=info["n_starts"], mejor_arranque=info["best_start"], coste_cw=info["cw_cost"],
                    theta=info["theta"])
    elif base == "RAC":
        s, c, i = reduce_routes(D, dem, Q, granular_k=k, track_best_cost=True)
        sols = [s, i["best_cost_solution"][1]]
        info = dict(iteraciones=i["iterations"])
    elif base in ("RACER", "RAC-control"):
        if a["politica"] == "rregret":
            s, c, i = reduce_routes_rregret(D, dem, Q, regret_k=2, semilla=int(rep), granular_k=k, **geo)
        else:
            s, c, i = reduce_routes_lazy(D, dem, Q, granular_k=k, track_best_cost=True,
                                         insertion_policy=a["politica"], regret_k=2,
                                         recompute_all=(base == "RAC-control"), **geo)
        sols = [s, i["best_cost_solution"][1]]
        info = dict(evaluaciones=i.get("n_evals"), iteraciones=i.get("iterations"))
    elif base == "CI":
        sols = [cheapest_insertion(D, dem, Q)]
    elif base == "SWEEP-CI":
        if I.get("coords") is None:
            raise ValueError(f"SWEEP-CI necesita coordenadas ({I.get('name')} no las tiene).")
        sols = [sweep_cheapest_insertion(D, dem, Q, coords=I["coords"])]
    elif base == "REGRET2":
        sols = [regret2_insertion(D, dem, Q)]
    elif base == "PyVRP-init":
        from .pyvrp_puente import construir_pyvrp
        s, c, el, fact = construir_pyvrp(I, rep)
        if not fact:
            raise RuntimeError(f"PyVRP-init no factible en {I.get('name')} (rep {rep})")
        sols, t0 = [s], time.perf_counter() - el
    tiempo = time.perf_counter() - t0
    sols = [[list(map(int, r)) for r in s] for s in sols]
    costes = [float(routes_cost(s, D, **geo)) for s in sols]
    ic = int(np.argmin(costes))
    ir = min(range(len(sols)), key=lambda j: (len(sols[j]), costes[j]))
    return dict(soluciones=sols, min_coste=(costes[ic], sols[ic]), min_rutas=(costes[ir], sols[ir]),
                tiempo=tiempo, info=info)


def nombres_ejemplo():
    return ["CW", "CWg200", "RCW", "RCWg100", "RCWg200", "RAC", "RAC-control", "RACER", "RACERg30", "RACERg100",
            "RACER[r2]", "RACER[Rr2]", "RACERg30[Rr2]", "CI", "SWEEP-CI", "REGRET2", "PyVRP-init"]
