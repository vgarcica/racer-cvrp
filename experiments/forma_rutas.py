# -*- coding: utf-8 -*-
"""Forma de las rutas de cada constructor en las instancias de rutas largas, antes y después de la misma búsqueda local.

    python experiments/forma_rutas.py [--min-clientes 20] [--max-n 4000] [--salida results/forma_rutas]

Compara CW, los ahorros aleatorizados con 64 arranques, RACER y la mejor solución conocida. Medidas: gap, longitud de los
arcos del depósito (% del coste de la BKS), anchura media de las rutas (extensión perpendicular a la recta que une el depósito
con el centro de la ruta, % del lado de la región) y arcos en común con la BKS (%). La búsqueda local es un descenso con los
movimientos habituales dentro de una ruta y entre dos rutas (racer.vnd). Es determinista: no depende de la máquina."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import racer as R  # noqa: E402
from racer.vnd import vnd_fast  # noqa: E402


def leer_bks(nombre):
    with open(os.path.join(RAIZ, "instances", nombre + ".sol"), encoding="utf-8") as fh:
        return [[0] + [int(x) for x in q.split(":")[1].split()] + [0] for q in fh if q.lower().startswith("route")]


def arcos(rutas):
    return {frozenset(p) for r in rutas for p in zip(r, r[1:]) if 0 not in p}


def medir(rutas, I, bks, coste_bks):
    D, xy = I["D"], I["coords"]
    total = sum(float(D[a, b]) for r in rutas for a, b in zip(r, r[1:]))
    deposito = sum(float(D[0, r[1]]) + float(D[r[-2], 0]) for r in rutas)
    anchos = []
    for r in rutas:
        P = xy[r[1:-1]] - xy[0]
        g = P.mean(0)
        if len(P) > 1 and np.hypot(*g) > 0:
            q = (P[:, 0] * g[1] - P[:, 1] * g[0]) / np.hypot(*g)
            anchos.append(q.max() - q.min())
    E, E0 = arcos(rutas), arcos(bks)
    return {"Rutas": len(rutas), "Gap (%)": 100 * (total / coste_bks - 1), "Arcos del depósito (%)": 100 * deposito / coste_bks,
            "Anchura (%)": 100 * np.mean(anchos) / np.ptp(xy, axis=0).max(), "Arcos de la BKS (%)": 100 * len(E & E0) / max(1, len(E0))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-clientes", type=float, default=20, help="clientes por ruta (en la mejor solución conocida)")
    ap.add_argument("--max-n", type=int, default=4000)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "results", "forma_rutas"))
    a = ap.parse_args()
    R.configurar(data_dir=os.path.join(RAIZ, "instances"))
    b = pd.read_csv(os.path.join(RAIZ, "instances", "bks.csv"))
    b = b[(b.n / b.rutas_bks >= a.min_clientes) & (b.n <= a.max_n)]
    os.makedirs(a.salida, exist_ok=True)
    filas = []
    for nombre, n in zip(b.instancia, b.n):
        I, bks = R.get_instance(nombre), leer_bks(nombre)
        coste = sum(float(I["D"][x, y]) for r in bks for x, y in zip(r, r[1:]))
        g = "g200" if n > 1000 else ""
        base = {"Instancia": nombre, "n": n, "Clientes por ruta": n / len(bks)}
        filas.append({**base, "Constructor": "BKS", "Fase": "antes", **medir(bks, I, bks, coste)})
        for c in ("CW", "RCW" + g, "RACER" + ("g50" if n > 1000 else "")):
            s = R.construir(c, I, 0, rcw=dict(max_arranques=64, fraccion=None))["min_coste"][1]
            d = vnd_fast([list(r) for r in s], I["D"], I["demand"], I["capacity"], mode="original",
                         order=(0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 6, 7), granular_k="auto")[0]
            for fase, q in (("antes", s), ("después", d)):
                filas.append({**base, "Constructor": c.split("g")[0], "Fase": fase, **medir([list(map(int, r)) for r in q], I, bks, coste)})
        pd.DataFrame(filas).to_csv(os.path.join(a.salida, "ejecuciones.csv"), index=False)
        print(nombre, flush=True)


if __name__ == "__main__":
    main()
