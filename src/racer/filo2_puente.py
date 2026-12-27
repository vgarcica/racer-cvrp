# -*- coding: utf-8 -*-
"""Puente con FILO2 (Accorsi y Vigo 2024) modificado para aceptar una solución inicial (variable FILO2_INICIAL).

El binario se compila con scripts/filo2/compilar_filo2.sh (Linux o WSL2) en _filo2/filo2; otra ruta: $RACER_FILO2.
Un FILO2 sin el parche NO sirve: ignoraría la solución inicial, y por eso se comprueba en cada ejecución.

FILO2 es de un hilo: se lanzan `procesos` ejecuciones con semillas distintas y se queda la mejor, como con PyVRP.
Sólo admite segundos enteros: recibe la parte entera del presupuesto y, si arranca desde una solución dada, se le
resta el tiempo de construcción redondeado hacia arriba (nunca se favorece al constructor externo)."""
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as cfg
from .instances import check_solution, routes_cost

_INICIAL = re.compile(r"Initial solution: obj = ([0-9.]+(?:e[+-]?\d+)?)")   # 6 cifras: desde 10^6, «4.73566e+06»


def binario():
    b = os.path.abspath(os.environ.get("RACER_FILO2", os.path.join("_filo2", "filo2")))
    if not (os.path.isfile(b) and os.access(b, os.X_OK)):
        raise FileNotFoundError(f"No está FILO2 en {b}. Compilar: bash scripts/filo2/compilar_filo2.sh")
    return b


def _una(b, vrp, segundos, semilla, inicial, coste_inicial, limite):
    with tempfile.TemporaryDirectory(prefix="racer_filo2_") as d:
        env = {k: v for k, v in os.environ.items() if k != "FILO2_INICIAL"}
        if inicial is not None:
            env["FILO2_INICIAL"] = os.path.join(d, "inicial.sol")
            with open(env["FILO2_INICIAL"], "w") as fh:
                for i, r in enumerate(inicial):
                    fh.write(f"Route #{i + 1}: " + " ".join(str(int(v)) for v in r if v != 0) + "\n")
        t0 = time.perf_counter()
        p = subprocess.run([b, vrp, "--outpath", d + os.sep, "--seed", str(semilla),
                            "--optimization-seconds", str(segundos)], env=env, capture_output=True, text=True,
                           errors="replace", timeout=limite)
        el = time.perf_counter() - t0
        fsol = os.path.join(d, f"{os.path.basename(vrp)}_seed-{semilla}.vrp.sol")
        if p.returncode != 0 or not os.path.isfile(fsol):
            raise RuntimeError(f"FILO2 sin solución (código {p.returncode}): {p.stdout[-800:]}{p.stderr[-800:]}")
        m = _INICIAL.search(p.stdout)
        if inicial is not None and (m is None or abs(float(m.group(1)) - coste_inicial) > 0.5 + 1e-5 * coste_inicial):
            raise RuntimeError(f"FILO2 no ha arrancado desde la solución dada (coste {coste_inicial}, informa "
                               f"{m.group(1) if m else None}): ¿binario sin el parche?")
        with open(fsol) as fh:
            sol = [[0] + [int(v) for v in ln.split(":", 1)[1].split()] + [0] for ln in fh if ln.startswith("Route")]
    return sol, el


def correr(I, rep, tiempo, procesos=None, inicial=None, coste_inicial=None, t_constructor=0.0):
    """Mismo formato que pyvrp_puente.correr. `tiempo` = presupuesto TOTAL (construcción incluida)."""
    procesos = procesos or cfg.procesos_defecto()
    b, vrp = binario(), os.path.abspath(I["ruta"])
    seg = max(1, int(tiempo) - (math.ceil(t_constructor) if inicial is not None else 0))
    sems = [rep * procesos + k + 1 for k in range(procesos)]
    with ThreadPoolExecutor(procesos) as ex:
        runs = list(ex.map(lambda s: _una(b, vrp, seg, s, inicial, coste_inicial, 3 * seg + 600), sems))
    res = []
    for s, (sol, _) in zip(sems, runs):
        ok, err = check_solution(sol, I["demand"], I["capacity"])
        if not ok:
            raise RuntimeError(f"{I.get('name')}/FILO2/semilla {s}: {err}")
        res.append((float(routes_cost(sol, I["D"])), sol))
    c, s = min(res, key=lambda t: (t[0], len(t[1])))
    return dict(min_coste=(c, s), min_rutas=(c, s), tiempo=max(r[1] for r in runs), traza=[],
                info=dict(version="FILO2", procesos=procesos, segundos=seg,
                          costes=[(sm, x[0], len(x[1])) for sm, x in zip(sems, res)]))
