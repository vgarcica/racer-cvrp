# -*- coding: utf-8 -*-
"""Métodos completos = constructor + mejora, con presupuesto total (la construcción cuenta).

Nombre:  <constructor>[+<mejora>]   (constructores: ver racer.constructores)
    mejora: VND | RVND                        VND (modo cfg.VND_MODO) / orden aleatorio, una vez
            EP-VND | EP-VNDi | EP-RVNDi       ronda 0 de EP (+ VND por nivel y bifurcación) y, con
                                              presupuesto, rondas completas en todos los niveles
            EP2-VND | EP2-VNDi | EP2-RVNDi    ronda 0 + fase 2 enfocada (niveles objetivo, EP a nivel fijo)
            EP-ILS-VNDi | EP-ILS-RVNDi        ronda 0 de EP (<= ep_fraccion_ils) + ILS-1 el resto
            ILS-VNDi | ILS-RVNDi              VND + ILS-1 directamente (sin EP)
            PyVRP-ILS                         PyVRP >= 0.13 arrancando desde la solución construida
            FILO2                             FILO2 modificado, arrancando desde la solución construida
            sufijo -gran                      VND con filtro granular de pares de rutas (k = 20) para todo n
    Rivales: PyVRP-ILS (instalado, >= 0.13), PyVRP-HGS (0.12.2) y FILO2 (Clarke-Wright propio), cada uno con sus propios constructores.
Ejemplos: RACER+EP-ILS-RVNDi, RCWg200+ILS-RVNDi, CW+EP-ILS-VNDi, RACERg30+EP2-VNDi, RACER+PyVRP-ILS.
Los nombres antiguos (RRE-EP-ILS-RVNDi, RREg30-EP2-VNDi, "RRE lazy + VND", ...) se traducen solos.
"""
import os
import re
import time

import numba
import numpy as np

from . import config as cfg
from .constructores import analizar, construir, es_aleatorio
from .ep import rre_ep_vnd
from .instances import check_solution, routes_cost
from .vnd import vnd_fast

MEJORAS = ("VND", "RVND", "EP-VND", "EP-VNDi", "EP-RVNDi", "EP2-VND", "EP2-VNDi", "EP2-RVNDi",
           "EP-ILS-VNDi", "EP-ILS-RVNDi", "ILS-VNDi", "ILS-RVNDi", "PyVRP-ILS", "FILO2")
RIVALES = {"PyVRP-ILS": None, "PyVRP-HGS": "0.12.2", "FILO2": None}          # nombre -> versión (None = instalada)

# Parámetros por defecto de la mejora (se combinan con los del experimento)
MEJORA_DEFECTO = dict(semillas_ronda="auto", margen_tercera=0.005, ep_fraccion_ils=0.3, ils_kw={},
                      procesos_pyvrp=None, procesos_filo2=None, version_hgs="0.12.2")


def normalizar(nombre):
    """Traduce nombres antiguos (RRE...) a la gramática nueva."""
    nombre = nombre.strip()
    viejos = {"RRE lazy + VND": "RACER+VND", "CW + VND": "CW+VND", "RREg30 + VND": "RACERg30+VND"}
    if nombre in viejos:
        return viejos[nombre]
    m = re.match(r"^RRE(g\d+)?(\[(?:r2|Rr2)\])?( \+ VND|-(.+))$", nombre)
    if m:
        cons = "RACER" + (m.group(1) or "") + (m.group(2) or "")
        return cons + ("+VND" if m.group(3) == " + VND" else "+" + m.group(4))
    m = re.match(r"^(.+?) \+ VND$", nombre)
    if m:
        return f"{m.group(1)}+VND"
    return nombre


def analizar_metodo(nombre):
    """-> dict(nombre, rival=None|versión, constructor, mejora, gran)."""
    nombre = normalizar(nombre)
    if nombre in RIVALES:
        return dict(nombre=nombre, rival=True, version=RIVALES[nombre], constructor=None, mejora=None, gran=False)
    cons, _, mej = nombre.partition("+")
    analizar(cons)
    gran = mej.endswith("-gran")
    if gran:
        mej = mej[:-5]
    if mej and mej not in MEJORAS:
        raise KeyError(f"Mejora desconocida en {nombre!r}: {mej!r}. Válidas: {', '.join(MEJORAS)} "
                       f"(+ sufijo -gran).")
    return dict(nombre=nombre, rival=False, version=None, constructor=cons, mejora=mej or None, gran=gran)


def es_determinista(nombre):
    a = analizar_metodo(nombre)
    if a["rival"]:
        return False
    if es_aleatorio(a["constructor"]):
        return False
    return a["mejora"] in (None, "VND")


def necesita_tiempo(nombre):
    a = analizar_metodo(nombre)
    return a["rival"] or (a["mejora"] or "").startswith(("EP-ILS", "ILS", "PyVRP", "FILO2"))


def semillas_por_ronda(valor="auto"):
    """'auto' = nº de hilos numba, con un mínimo de 8."""
    return max(8, numba.get_num_threads()) if valor == "auto" else int(valor)


def _validar(sol, coste, I, contexto):
    ok, err = check_solution(sol, I["demand"], I["capacity"])
    c = float(routes_cost(sol, I["D"]))
    if not ok or not np.isclose(c, coste, rtol=1e-10, atol=1e-6):
        raise RuntimeError(f"{contexto}: {err} (coste {coste} vs recalculado {c})")
    return [list(map(int, r)) for r in sol], c


def resolver(nombre, I, rep=0, tiempo=None, objetivo="coste", rcw=None, mejora=None, max_semillas=None):
    """Ejecuta el método `nombre` sobre la instancia I con un presupuesto total `tiempo` (segundos, la
    construcción incluida; None = sin límite: la EP hace sólo la ronda 0). rep = réplica (semillas).
    objetivo: "coste" | "rutas" | "ambos". rcw: parámetros del RCW; mejora: parámetros de la mejora
    (MEJORA_DEFECTO). Devuelve dict(min_coste=(c, s), min_rutas=(c, s), tiempo, tiempo_constructor,
    traza=[dict(t, coste, rutas, coste_min_rutas, min_rutas)], info)."""
    a = analizar_metodo(nombre)
    p = dict(MEJORA_DEFECTO, **(mejora or {}))
    D, dem, Q = I["D"], I["demand"], I["capacity"]
    ctx = f"{I.get('name')}/{a['nombre']}/rep {rep}"
    if necesita_tiempo(a["nombre"]) and tiempo is None:
        raise ValueError(f"{a['nombre']} necesita un límite de tiempo.")
    if a["nombre"] == "FILO2":
        from .filo2_puente import correr
        r = correr(I, rep, tiempo, p["procesos_filo2"])
        r["tiempo_constructor"] = np.nan
        return r
    if a["rival"]:
        from .pyvrp_puente import correr
        version = p["version_hgs"] if a["nombre"] == "PyVRP-HGS" else None
        r = correr(I, rep, tiempo, version, p["procesos_pyvrp"])
        r["tiempo_constructor"] = np.nan
        return r
    t0 = time.perf_counter()
    C = construir(a["constructor"], I, rep, rcw=rcw, presupuesto=tiempo)
    tc = time.perf_counter() - t0
    (cc, sc), (cr, sr) = C["min_coste"], C["min_rutas"]
    traza = [dict(t=tc, coste=cc, rutas=len(sc), coste_min_rutas=cr, min_rutas=len(sr))]
    info = dict(constructor=C["info"], coste_constructor=cc, rutas_constructor=len(sc))
    mej = a["mejora"]
    gk = 20 if a["gran"] else "auto"
    if mej is None:
        res = dict(min_coste=(cc, sc), min_rutas=(cr, sr))
    elif mej in ("VND", "RVND"):
        rng = np.random.default_rng(rep)
        out = []
        for s in {tuple(map(tuple, x)) for x in C["soluciones"]}:
            kw = (dict(mode="original", order=tuple(int(o) for o in rng.permutation(12))) if mej == "RVND"
                  else dict(mode=cfg.VND_MODO))
            s2, c2, _ = vnd_fast([list(r) for r in s], D, dem, Q,
                                 granular_k=gk, **kw)
            out.append((float(c2), s2))
        res = dict(min_coste=min(out, key=lambda t: (t[0], len(t[1]))),
                   min_rutas=min(out, key=lambda t: (len(t[1]), t[0])))
    elif mej == "PyVRP-ILS":
        from .pyvrp_puente import correr
        r = correr(I, rep, max(0.05, tiempo - tc), None, p["procesos_pyvrp"], inicial=sc, t_offset=tc)
        res = dict(min_coste=r["min_coste"], min_rutas=r["min_rutas"])
        traza += r["traza"]
        info["pyvrp"] = r["info"]
        info["costes"] = r["info"].get("costes")
    elif mej == "FILO2":
        from .filo2_puente import correr
        r = correr(I, rep, tiempo, p["procesos_filo2"], inicial=sc, coste_inicial=cc, t_constructor=tc)
        res = dict(min_coste=r["min_coste"], min_rutas=r["min_rutas"])
        info["filo2"] = r["info"]
        info["costes"] = r["info"]["costes"]
    else:
        vnd_kw = dict(vnd_inc=not mej.endswith("-VND"), vnd_modo="rvnd" if mej.endswith("RVNDi") else None)
        if mej.startswith("EP2"):
            fase = dict(fase2="enfocada")
        elif mej.startswith("EP-ILS") or mej.startswith("ILS"):
            fase = dict(fase2="ils", ronda0=mej.startswith("EP"), ep_fraccion_ils=p["ep_fraccion_ils"],
                        ils_kw=dict(p["ils_kw"]))
        else:
            fase = dict(fase2="todos", nivel_fijo=False)
        resto = None if tiempo is None else max(0.0, tiempo - tc)
        s, c, i = rre_ep_vnd(D, dem, Q, inicial=C["soluciones"], semillas=semillas_por_ronda(p["semillas_ronda"]),
                             semilla_base=int(rep), tiempo=resto, max_semillas=max_semillas, objetivo=objetivo,
                             margen_tercera=p["margen_tercera"], granular_k=gk, **vnd_kw, **fase)
        res = dict(min_coste=tuple(i["best_cost_solution"]), min_rutas=(float(c), s))
        for x in i.get("traza", []):
            traza.append(dict(t=tc + x["t"], coste=x["coste"], rutas=x["rutas"],
                              coste_min_rutas=x["coste_min_rutas"], min_rutas=x["min_rutas"]))
        info.update(rondas=i.get("ep_rondas"), semillas=i.get("ep_semillas_usadas"),
                    tiempos=i.get("tiempos"), ils=i.get("ils"))
    el = time.perf_counter() - t0
    sc2, cc2 = _validar(res["min_coste"][1], res["min_coste"][0], I, ctx + " (mín. coste)")
    sr2, cr2 = _validar(res["min_rutas"][1], res["min_rutas"][0], I, ctx + " (mín. rutas)")
    if (len(sc2), cc2) < (len(sr2), cr2):          # coherencia lexicográfica
        sr2, cr2 = sc2, cc2
    if cr2 < cc2:
        sc2, cc2 = sr2, cr2
    traza.append(dict(t=el, coste=cc2, rutas=len(sc2), coste_min_rutas=cr2, min_rutas=len(sr2)))
    return dict(min_coste=(cc2, sc2), min_rutas=(cr2, sr2), tiempo=el, tiempo_constructor=tc, traza=traza,
                info=info)
