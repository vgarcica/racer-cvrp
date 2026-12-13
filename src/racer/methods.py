# -*- coding: utf-8 -*-
"""Métodos compuestos: RRE lazy + VND y portafolio de variantes."""
import time
from . import config as cfg
from .vnd import vnd_fast
from .lazy import reduce_routes_lazy, reduce_routes_rregret
from .vndi import rre_vndi

# ============================================================================
# Métodos compuestos
# ============================================================================


def vnd(routes, D, dem, Q, **kw):
    """vnd_fast con el modo cfg.VND_MODO salvo que se pase mode=... explícitamente."""
    kw.setdefault("mode", cfg.VND_MODO)
    return vnd_fast(routes, D, dem, Q, **kw)


def _mejores(candidatas):
    """candidatas: [(coste, rutas, etiqueta)] -> (mínimas rutas, mínimo coste)."""
    min_rutas = min(candidatas, key=lambda t: (len(t[1]), t[0]))
    min_coste = min(candidatas, key=lambda t: (t[0], len(t[1])))
    return min_rutas, min_coste


def rre_lazy_vnd(D, dem, Q, insertion_policy="original", regret_k=2, granular_k=None,
                 vnd_modo=None, p_regret=0.5, semilla=0):
    """RRE lazy + VND final sobre la solución de mínimo coste y la de mínimas rutas.
    insertion_policy: "original" | "regret" (regret-k) | "rregret" (por tramos al azar, semilla).
    Devuelve (rutas de mínimas rutas, coste, info) con info['best_cost_solution']."""
    modo = vnd_modo or cfg.VND_MODO
    if insertion_policy == "rregret":
        s, c, i = reduce_routes_rregret(D, dem, Q, regret_k=regret_k, p_regret=p_regret, semilla=semilla,
                                        granular_k=granular_k)
    else:
        s, c, i = reduce_routes_lazy(D, dem, Q, insertion_policy=insertion_policy, regret_k=regret_k,
                                     granular_k=granular_k, track_best_cost=True)
    cb, sb = i["best_cost_solution"]
    sb2, cb2, _ = vnd_fast(sb, D, dem, Q, mode=modo)
    if [list(r) for r in sb] == [list(r) for r in s]:
        s2, c2 = sb2, cb2
    else:
        s2, c2, _ = vnd_fast(s, D, dem, Q, mode=modo)
    (cf, sf, _), (cbest, sbest, _) = _mejores([(c2, s2, ""), (cb2, sb2, "")])
    return sf, float(cf), {"best_cost_solution": (float(cbest), sbest), "vnd": modo}


PORTAFOLIO = [                     # (etiqueta, política de reinserción, VND intercalada)
    ("lazy + VND", "original", False),
    ("lazy + VNDi", "original", True),
    ("regret-2 + VND", "regret", False),
    ("regret-2 + VNDi", "regret", True),
]


def rre_portafolio(D, dem, Q, variantes=PORTAFOLIO, regret_k=2, vnd_modo=None):
    """Ejecuta las variantes EN SECUENCIA (cada una usa todos los hilos numba por dentro) y
    devuelve la mejor: solución de mínimas rutas (desempate coste) y de mínimo coste."""
    modo = vnd_modo or cfg.VND_MODO
    candidatas, tiempos = [], {}
    for etiqueta, politica, intercalada in variantes:
        t0 = time.perf_counter()
        if intercalada:
            s, c, i = rre_vndi(D, dem, Q, insertion_policy=politica, regret_k=regret_k, vnd_final=modo)
        else:
            s, c, i = rre_lazy_vnd(D, dem, Q, insertion_policy=politica, regret_k=regret_k, vnd_modo=modo)
        tiempos[etiqueta] = time.perf_counter() - t0
        cb, sb = i["best_cost_solution"]
        candidatas += [(float(c), s, etiqueta), (float(cb), sb, etiqueta)]
    (cf, sf, gf), (cb, sb, gb) = _mejores(candidatas)
    return sf, cf, {"best_cost_solution": (cb, sb), "ganador": {"Mínimas rutas": gf, "Mínimo coste": gb},
                    "tiempos_variantes": tiempos, "vnd": modo}
