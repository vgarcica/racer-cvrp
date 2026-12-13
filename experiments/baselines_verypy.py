# -*- coding: utf-8 -*-
"""Constructores clásicos de VeRyPy (Rasku et al. 2019) frente a CW, RCW y RACER en las 22 X.

Heurísticas de VeRyPy (implementaciones fieles de los originales, deterministas):
    VRP:PS      Clarke & Wright paralelo (control: debe coincidir con nuestro CW)
    VRP:Pa88    Paessens (1988), estrategia M4 (8 juegos (g, f)), sin 3-opt
    VRP:Ga67    Gaskell (1967), criterios lambda y pi (el mejor)
    VRP:HP76    Holmes & Parker (1976), savings con supresión
    VRP:CMT79   Christofides, Mingozzi & Toth (1979), dos fases (con 3-opt propio; sin LKH usa r-opt)
    VRP:GM74    Gillett & Miller (1974), sweep con mejora intra-ruta, todos los arranques
Nuestros: CW, RCW (64 arranques, R réplicas), RACER (exhaustivo, n <= 1000).

A cada solución se le aplica además 3-opt intra-ruta de VeRyPy (columna «+3opt»), porque Paessens y
CMT lo incluyen en su definición original: así la comparación con y sin post-optimización es la misma
para todos. Los tiempos de VeRyPy (Python puro) no son comparables con los nuestros (numba).

Requisitos: pip install --no-deps git+https://github.com/yorak/VeRyPy   (sólo usa numpy y scipy)
Uso:        python experiments/baselines_verypy.py [--reps 10] [--limite 1800] [--salida results/V1_verypy_X]
            [--instancias X-n101-k25 ...] [--reanudar]
"""
import argparse
import csv
import logging
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

X22 = ["X-n101-k25", "X-n106-k14", "X-n120-k6", "X-n148-k46", "X-n157-k13", "X-n200-k36", "X-n219-k73",
       "X-n247-k50", "X-n266-k58", "X-n303-k21", "X-n331-k15", "X-n393-k38", "X-n401-k29", "X-n469-k138",
       "X-n502-k39", "X-n586-k159", "X-n655-k131", "X-n701-k44", "X-n801-k40", "X-n856-k95",
       "X-n916-k207", "X-n1001-k43"]
VERYPY = ["VRP:PS", "VRP:Pa88", "VRP:Ga67", "VRP:HP76", "VRP:CMT79", "VRP:GM74"]
NUESTROS = ["CW", "RCW", "RACER"]
CAMPOS = ["Instancia", "n", "BKS", "Método", "rep", "Coste", "Rutas", "Gap", "Tiempo (s)",
          "Coste +3opt", "Rutas +3opt", "Gap +3opt", "Tiempo 3opt (s)", "Estado"]


def _rutas(sol):
    """Formato VeRyPy [0, a, b, 0, c, 0] -> [[a, b], [c]]."""
    from verypy.util import sol2routes
    return [[v for v in r if v != 0] for r in sol2routes(sol) if len(r) > 2]


def _sol(rutas):
    s = [0]
    for r in rutas:
        s += list(r) + [0]
    return s


def _trabajo(args):
    """Ejecuta un método sobre una instancia (en un proceso hijo). Devuelve (rutas, tiempo)."""
    nombre, metodo, rep = args
    logging.disable(logging.CRITICAL)
    from racer.instances import get_instance
    I = get_instance(nombre)
    D, Q = I["D"], float(I["capacity"])
    d = [float(x) for x in I["demand"]]
    t0 = time.perf_counter()
    if metodo.startswith("VRP:"):
        h = metodo[4:]
        if h == "PS":
            from verypy.classic_heuristics.parallel_savings import parallel_savings_init
            s = parallel_savings_init(D, d, Q)
        elif h == "Pa88":
            from verypy.classic_heuristics.paessens_savings import paessens_savings_init
            s = paessens_savings_init(D, d, Q, None, strategy="M4", do_3opt=False)
        elif h == "Ga67":
            from verypy.classic_heuristics.gaskell_savings import gaskell_savings_init
            s = gaskell_savings_init(D, d, Q, None)
        elif h == "HP76":
            from verypy.classic_heuristics.suppression_savings import suppression_savings_init
            s = suppression_savings_init(D, d, Q, None)
        elif h == "CMT79":
            from verypy.classic_heuristics.cmt_2phase import cmt_2phase_init
            s = cmt_2phase_init(D, d, Q, None)
        elif h == "GM74":
            from verypy.classic_heuristics.gillet_miller_sweep import gillet_miller_init
            s = gillet_miller_init([tuple(p) for p in I["coords"]], D, d, Q, None)
        else:
            raise KeyError(metodo)
        rutas = _rutas(s)
    else:
        from racer.constructores import construir
        C = construir(metodo, I, rep=rep, rcw=dict(max_arranques=64, fraccion=None), hilos=1)
        rutas = [list(r) for r in C["min_coste"][1]]
    return rutas, time.perf_counter() - t0


def _tres_opt(rutas, D, d, Q):
    from verypy.local_search import LSOPT, do_local_search
    from verypy.local_search.intra_route_operators import do_3opt_move
    from verypy.util import without_empty_routes
    s = do_local_search([do_3opt_move], _sol(rutas), D, d, Q, None, LSOPT.BEST_ACCEPT)
    return _rutas(without_empty_routes(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10, help="réplicas del RCW (los deterministas, 1)")
    ap.add_argument("--limite", type=float, default=1800, help="segundos máximos por método e instancia")
    ap.add_argument("--salida", default="results/V1_verypy_X")
    ap.add_argument("--instancias", nargs="*", default=X22)
    ap.add_argument("--metodos", nargs="*", default=VERYPY + NUESTROS)
    ap.add_argument("--reanudar", action="store_true")
    a = ap.parse_args()
    try:
        import verypy  # noqa: F401
    except ImportError:
        sys.exit("Falta VeRyPy: pip install --no-deps git+https://github.com/yorak/VeRyPy")
    logging.disable(logging.CRITICAL)
    from racer.instances import check_solution, get_instance, routes_cost

    os.makedirs(a.salida, exist_ok=True)
    f = os.path.join(a.salida, "ejecuciones.csv")
    hechos = set()
    if a.reanudar and os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            hechos = {(r["Instancia"], r["Método"], int(r["rep"])) for r in csv.DictReader(fh)}
    nuevo = not os.path.exists(f) or not a.reanudar
    fh = open(f, "w" if nuevo else "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=CAMPOS)
    if nuevo:
        w.writeheader()
    ctx = mp.get_context("spawn")
    for nombre in a.instancias:
        I = get_instance(nombre)
        D, Q, bks = I["D"], float(I["capacity"]), I["bks"]
        d = [float(x) for x in I["demand"]]
        for m in a.metodos:
            for rep in range(a.reps if m == "RCW" else 1):
                if (os.path.basename(nombre).removesuffix(".vrp"), m, rep) in hechos:
                    continue
                fila = dict(Instancia=os.path.basename(nombre).removesuffix(".vrp"), n=len(d) - 1, BKS=bks, Método=m, rep=rep)
                with ctx.Pool(1) as pool:
                    res = pool.apply_async(_trabajo, ((nombre, m, rep),))
                    try:
                        rutas, t = res.get(timeout=a.limite)
                    except mp.TimeoutError:
                        pool.terminate()
                        fila.update(Estado=f"límite {a.limite:.0f} s")
                        w.writerow(fila); fh.flush()
                        print(f"{nombre:12s} {m:10s} límite de tiempo", flush=True)
                        continue
                ok, err = check_solution(rutas, I["demand"], I["capacity"])
                if not ok:
                    fila.update(Estado="no factible: " + "; ".join(err)[:200])
                    w.writerow(fila); fh.flush()
                    continue
                c = routes_cost(rutas, D)
                t3 = time.perf_counter()
                r3 = _tres_opt(rutas, D, d, Q)
                t3 = time.perf_counter() - t3
                c3 = routes_cost(r3, D)
                fila.update(Coste=round(c), Rutas=len(rutas), Gap=round(100 * (c / bks - 1), 3),
                            **{"Tiempo (s)": round(t, 3), "Coste +3opt": round(c3), "Rutas +3opt": len(r3),
                               "Gap +3opt": round(100 * (c3 / bks - 1), 3), "Tiempo 3opt (s)": round(t3, 2)},
                            Estado="ok")
                w.writerow(fila); fh.flush()
                print(f"{nombre:12s} {m:10s} rep {rep}: gap {fila['Gap']:6.2f}  +3opt {fila['Gap +3opt']:6.2f}"
                      f"  ({t:.1f} s)", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
