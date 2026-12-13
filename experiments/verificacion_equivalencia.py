# -*- coding: utf-8 -*-
"""Banco adversarial de la equivalencia RAC = RACER (artículo 1, §4).

Instancias aleatorias pequeñas con muchas distancias iguales (coordenadas enteras en rejillas pequeñas, distancias
redondeadas), capacidades ajustadas y demandas unitarias o pequeñas; variantes exhaustiva y granular (K = 1, 2, 3, 5, 10)
y reinserción cheapest / regret-2. Compara trayectoria, estado de mínimo coste y estado final de RACER con RAC
(cheapest) o con el control sin pereza (regret). Con K pequeño ejercita la regla I3.

    python experiments/verificacion_equivalencia.py SEMILLA N_INSTANCIAS N_MAX
    (p. ej. 21 1500 60  ->  ~17 600 comparaciones;  31 120 250 -> ~1 400)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import racer as R  # noqa: E402


def instancia(rng, n, grid, Qf, dmax):
    xy = rng.integers(0, grid + 1, size=(n + 1, 2)).astype(float)
    if rng.random() < 0.5:
        xy[0] = grid / 2
    D = np.rint(np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)))
    dem = np.zeros(n + 1, np.int64)
    dem[1:] = rng.integers(1, dmax + 1, n)
    return D, dem, int(max(dem.max(), np.ceil(Qf * dem[1:].sum())))


def tray(i):
    return [tuple(x) for x in i["trajectory"]]


def main(semilla, N, nmax):
    rng = np.random.default_rng(semilla)
    fallos, casos, t0 = {}, 0, time.time()
    for it in range(N):
        n = int(rng.integers(5, nmax))
        D, dem, Q = instancia(rng, n, int(rng.choice([3, 5, 8, 20, 100])), float(rng.choice([0.05, 0.08, 0.15, 0.3, 0.6])),
                              int(rng.choice([1, 3, 10])))
        for pol in ("original", "regret"):
            for gk in (None, 1, 2, 3, 5, 10):
                if gk is not None and gk >= n:
                    continue
                casos += 1
                try:
                    a = R.reduce_routes_lazy(D, dem, Q, granular_k=gk, track_best_cost=True, insertion_policy=pol)
                    if pol == "original":
                        b = R.reduce_routes(D, dem, Q, granular_k=gk, track_best_cost=True)
                    else:
                        b = R.reduce_routes_lazy(D, dem, Q, granular_k=gk, track_best_cost=True, insertion_policy=pol,
                                                 recompute_all=True)
                    ok = (a[0] == b[0] and tray(a[2]) == tray(b[2])
                          and a[2]["best_cost_solution"] == b[2]["best_cost_solution"])
                    motivo = "" if ok else "distinto"
                except RuntimeError:
                    ok, motivo = False, "discrepancia caché/fresco"
                if not ok:
                    fallos.setdefault(f"{pol}-K{gk}", []).append((it, n, motivo))
    print(f"semilla {semilla}: {N} instancias, {casos} comparaciones, {time.time() - t0:.0f} s")
    for k, v in fallos.items():
        print("  FALLOS", k, len(v), v[:5])
    if not fallos:
        print("  sin fallos")


if __name__ == "__main__":
    R.configurar(hilos=0)
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
