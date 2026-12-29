# -*- coding: utf-8 -*-
"""Cómo evoluciona el coste durante la construcción de RACER, y cuántas veces se mueve cada cliente.

    python experiments/trayectorias.py [--salida results/trayectorias] [--instancias X-n101-k25 ...]

Para cada instancia guarda las rutas y el coste de la solución más barata del recorrido (X_C) y de la última (X_T), la primera
solución a partir de la cual el coste sube, y los movimientos por cliente. Hasta 1000 clientes, recorrido completo; por
encima, 50 vecinos. Es determinista: no depende de la máquina ni de los hilos."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import racer as R  # noqa: E402


def fila(nombre):
    I = R.get_instance(nombre)
    n = len(I["demand"]) - 1
    rutas, coste, info = R.reduce_routes_lazy(I["D"], I["demand"], I["capacity"], granular_k=None if n <= 1000 else 50,
                                              track_best_cost=True, coords=I["coords"], ewt=I["ewt"])
    t = np.array(info["trajectory"])
    c, sube = t[:, 1], np.flatnonzero(np.diff(t[:, 1]) > 1e-9)
    j, u = int(np.argmin(c)), int(sube[0]) if len(sube) else len(c) - 1
    return {"Instancia": nombre, "n": n, "Rutas X_T": len(rutas), "Rutas X_C": int(t[j, 0]), "Coste X_C": c[j],
            "Exceso X_T (%)": 100 * (coste / c[j] - 1), "Rutas al subir": int(t[u, 0]),
            "Exceso al subir (%)": 100 * (c[u] / c[j] - 1), "Movimientos por cliente": info["moved_per_iter"][1:].sum() / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "results", "trayectorias"))
    ap.add_argument("--instancias", nargs="*")
    a = ap.parse_args()
    R.configurar(data_dir=os.path.join(RAIZ, "instances"))
    ins = a.instancias or pd.read_csv(os.path.join(RAIZ, "instances", "bks.csv")).instancia.tolist()
    os.makedirs(a.salida, exist_ok=True)
    f, filas = os.path.join(a.salida, "ejecuciones.csv"), []
    for i in ins:
        filas.append(fila(i))
        pd.DataFrame(filas).to_csv(f, index=False)
        print(i, flush=True)
    d = pd.DataFrame(filas)
    print(f"{len(d)} instancias | el coste no sube antes de X_C en {(d['Exceso al subir (%)'] < 1e-9).sum()} | "
          f"X_C = X_T en {(d['Rutas X_T'] == d['Rutas X_C']).sum()} | exceso máximo de X_T {d['Exceso X_T (%)'].max():.2f} % | "
          f"movimientos por cliente {d['Movimientos por cliente'].mean():.2f}")


if __name__ == "__main__":
    main()
