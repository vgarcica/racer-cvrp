# -*- coding: utf-8 -*-
"""Constructores clásicos de VeRyPy (Rasku et al. 2019) frente a CW, RCW y RACER en las 100 X.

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

Cada método se ejecuta en su propio proceso, con su límite de tiempo, y «hilos» es el número de procesos a la vez.

Requisitos: pip install --no-deps git+https://github.com/yorak/VeRyPy@8698f91   (sólo usa numpy y scipy)
Uso:        python scripts/experimento.py configs/verypy_X.json [--reanudar] [--hilos 12]
"""
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# VeRyPy (baselines clásicas): en la imagen vive en /opt/lab-pyvrp/verypy; instalación local en .private/verypy.
for _p_verypy in ("/opt/lab-pyvrp/verypy",
                  os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".private", "verypy")):
    if os.path.isdir(_p_verypy) and _p_verypy not in sys.path:
        sys.path.insert(0, _p_verypy)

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
    """Ejecuta un método sobre una instancia y después el 3-opt (en un proceso hijo). Devuelve la fila del CSV."""
    nombre, metodo, rep, data_dir = args
    logging.disable(logging.CRITICAL)
    import racer
    from racer.instances import check_solution, get_instance, routes_cost
    racer.configurar(hilos=1, data_dir=data_dir)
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
    t = time.perf_counter() - t0
    ok, err = check_solution(rutas, I["demand"], I["capacity"])
    if not ok:
        return dict(Estado="no factible: " + "; ".join(err)[:200])
    bks, c = I["bks"], routes_cost(rutas, D)
    t0 = time.perf_counter()
    r3 = _tres_opt(rutas, D, d, Q)
    t3, c3 = time.perf_counter() - t0, routes_cost(r3, D)
    return {"n": len(d) - 1, "BKS": bks, "Coste": round(c), "Rutas": len(rutas), "Gap": round(100 * (c / bks - 1), 3),
            "Tiempo (s)": round(t, 3), "Coste +3opt": round(c3), "Rutas +3opt": len(r3),
            "Gap +3opt": round(100 * (c3 / bks - 1), 3), "Tiempo 3opt (s)": round(t3, 2), "Estado": "ok"}


def _tres_opt(rutas, D, d, Q):
    from verypy.local_search import LSOPT, do_local_search
    from verypy.local_search.intra_route_operators import do_3opt_move
    from verypy.util import without_empty_routes
    s = do_local_search([do_3opt_move], _sol(rutas), D, d, Q, None, LSOPT.BEST_ACCEPT)
    return _rutas(without_empty_routes(s))


def experimento_verypy(instancias, metodos=tuple(VERYPY + NUESTROS), replicas=10, limite=3600, limites=None, hilos=0,
                       nombre="verypy_X", salida="results", reanudar=False, **_):
    """Métodos × instancias, cada uno en su proceso; RCW con las réplicas pedidas. Guarda ejecuciones.csv y resumen.csv.

    limite: segundos por método e instancia (contando el arranque del proceso); limites: {método: segundos} para excepciones."""
    try:
        import verypy  # noqa: F401
    except ImportError:
        raise SystemExit("Falta VeRyPy: pip install --no-deps git+https://github.com/yorak/VeRyPy@8698f91")
    import pandas as pd
    from racer import banco, config as cfg
    from racer.instances import get_instance
    d = os.path.join(salida, nombre)
    os.makedirs(d, exist_ok=True)
    procesos = hilos or os.cpu_count()
    conf = dict(tipo="verypy", instancias=list(instancias), metodos=list(metodos), replicas=replicas, limite=limite,
                limites=limites or {}, hilos=procesos)
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(config=conf, entorno=banco.entorno()), fh, indent=2, ensure_ascii=False, default=str)
    f = os.path.join(d, "ejecuciones.csv")
    hechas = set()
    if reanudar and os.path.exists(f):
        v = pd.read_csv(f)
        hechas = set(zip(v["Instancia"], v["Método"], v["rep"].astype(int)))
    else:
        pd.DataFrame(columns=CAMPOS).to_csv(f, index=False)
    tareas = [(i, m, r) for i in instancias for m in metodos for r in range(replicas if m.startswith("RCW") else 1)
              if (i, m, r) not in hechas]
    print(f"[{nombre}] {len(tareas)} ejecuciones, {procesos} procesos", flush=True)
    ctx, data_dir = mp.get_context("spawn"), cfg.DATA_DIR

    def una(tarea):
        i, m, r = tarea
        lim = (limites or {}).get(m, limite)
        with ctx.Pool(1) as pool:
            try:
                fila = pool.apply_async(_trabajo, ((i, m, r, data_dir),)).get(timeout=lim)
            except mp.TimeoutError:
                pool.terminate()
                I = get_instance(i)
                fila = {"n": len(I["demand"]) - 1, "BKS": I["bks"], "Estado": f"límite {lim:.0f} s"}
        return {"Instancia": i, "Método": m, "rep": r, **fila}

    with ThreadPoolExecutor(procesos) as ex:
        for q in as_completed([ex.submit(una, t) for t in tareas]):
            fila = q.result()
            pd.DataFrame([fila]).reindex(columns=CAMPOS).to_csv(f, mode="a", header=False, index=False)
            print(f"{fila['Instancia']:13s} {fila['Método']:10s} rep {fila['rep']}: "
                  + (f"gap {fila['Gap']:6.2f}  +3opt {fila['Gap +3opt']:6.2f}  ({fila['Tiempo (s)']:.1f} s)"
                     if fila["Estado"] == "ok" else fila["Estado"]), flush=True)
    v = pd.read_csv(f)
    orden = {(i, m): k for k, (i, m) in enumerate((i, m) for i in instancias for m in metodos)}
    v = v.iloc[sorted(range(len(v)), key=lambda k: (orden.get((v["Instancia"].iloc[k], v["Método"].iloc[k]), 1e9),
                                                    v["rep"].iloc[k]))]
    v.to_csv(f, index=False)
    res = v[v["Estado"] == "ok"].groupby(["Método", "Instancia"])[["Gap", "Gap +3opt", "Rutas"]].mean().groupby("Método")
    res = res.mean().assign(Instancias=res.size()).sort_values("Gap")
    res.to_csv(os.path.join(d, "resumen.csv"))
    return res


if __name__ == "__main__":
    sys.exit("Usa: python scripts/experimento.py configs/verypy_X.json")
