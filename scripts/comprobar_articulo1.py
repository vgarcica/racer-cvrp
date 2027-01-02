# -*- coding: utf-8 -*-
"""Comprueba que el código actual reproduce los resultados deterministas del artículo 1.

Vuelve a ejecutar los constructores deterministas (CW, RAC-control, RACER, RACERg50) y compara coste, número
de rutas y número de simulaciones de candidatos con los CSV guardados en results/:

    X     instancias X     · CW y RACER (constructores_X), RAC-control y RACER con evaluaciones (rac_racer_X_1h)
    SINT  sintéticas       · CW, RAC-control, RACER y RACERg50 con n <= N_MAX_SINT (complejidad_1h)
    XL    13 XL            · CW y RACERg50: coste de la construcción en pyvrp_XL_1
    XXL   Leuven1, Leuven2 · RACERg50: coste de la construcción en pyvrp_XXL

Los tiempos y los resultados con mejora (PyVRP, FILO2) dependen de la máquina y no se comparan.

Uso:  python scripts/comprobar_articulo1.py [--conjuntos X SINT XL XXL] [--salida results/comprobacion_articulo1.csv]
Desde el notebook: from comprobar_articulo1 import comprobar; df = comprobar(["X"])
"""
import argparse
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))

import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(RAIZ, "scripts"))
from tablas_articulo1 import carpeta  # noqa: E402

N_MAX_SINT = 2000
XXL = ["Leuven1", "Leuven2"]


def _ref(experimento):
    return pd.read_csv(os.path.join(carpeta(experimento), "ejecuciones.csv"))


def _tareas(conjuntos):
    """Lista de (conjunto, instancia, constructor, fila de referencia) a reproducir."""
    t = []
    if "X" in conjuntos:
        d1, d0 = _ref("constructores_X"), _ref("rac_racer_X_1h")
        for c, ref in (("CW", d1), ("RACER", d1), ("RAC-control", d0)):
            r = ref[(ref.Constructor == c) & (ref.rep == 0)]
            t += [("X", f["Instancia"], c, f) for f in r.to_dict("records")]
        r = d0[(d0.Constructor == "RACER") & (d0.rep == 0)]            # simulaciones de la Table 2
        t += [("X", f["Instancia"], "RACER", f) for f in r.to_dict("records")]
    if "SINT" in conjuntos:
        f1 = _ref("complejidad_1h")
        r = f1[f1.Constructor.isin(["CW", "RAC-control", "RACER", "RACERg50"]) & (f1.n <= N_MAX_SINT)
               & (f1.rep.astype(str) == "0")]
        t += [("SINT", f["Instancia"], f["Constructor"], f) for f in r.to_dict("records")]
    for nombre, exp, insts in (("XL", "pyvrp_XL_1", None), ("XXL", "pyvrp_XXL", XXL)):
        if nombre not in conjuntos:
            continue
        f = _ref(exp)
        cons = ("CW", "RACERg50") if nombre == "XL" else ("RACERg50",)
        for c in cons:
            r = f[(f["Método"] == f"{c}+PyVRP-ILS") & (f.rep == 0)]
            if insts:
                r = r[r.Instancia.isin(insts)]
            t += [(nombre, x["Instancia"], c, x) for x in r.to_dict("records")]
    return t


def comprobar(conjuntos=("X", "SINT", "XL", "XXL"), hilos=0, verbose=True):
    import racer as R
    from racer import banco
    R.configurar(hilos=hilos, float32=True, data_dir=os.path.join(RAIZ, "instances"))
    filas = []
    for conj, inst, c, ref in _tareas(conjuntos):
        I = banco.instancia(inst)
        r = R.construir(c, I, 0)
        coste, sol = r["min_coste"]
        ev = r["info"].get("evaluaciones")
        if "Constructor" in ref:                                 # experimento de constructores
            c_ref, rut_ref, ev_ref = ref["Coste (mín. coste)"], ref["Rutas (mín. coste)"], ref.get("Evaluaciones")
        else:                                                    # experimento completo: coste del constructor
            c_ref = ref["BKS"] * (1 + ref["Gap constructor"] / 100)
            rut_ref, ev_ref = None, None
        igual_c = abs(coste - c_ref) <= 1e-6 * max(1.0, c_ref)   # el gap guardado tiene 15 cifras
        igual_r = rut_ref is None or len(sol) == rut_ref
        igual_e = (ev_ref is None or pd.isna(ev_ref) or ev is None or int(ev) == int(ev_ref)
                   or ("g" in c and int(ev) < int(ev_ref)))      # v0.9.0: el granular recalcula menos planes que v0.8.8
        filas.append(dict(Conjunto=conj, Instancia=inst, Constructor=c, Coste=coste, **{"Coste artículo": c_ref},
                          Rutas=len(sol), **{"Rutas artículo": rut_ref},
                          Evaluaciones=ev, **{"Evaluaciones artículo": ev_ref},
                          Igual=bool(igual_c and igual_r and igual_e)))
        if verbose:
            print(f"{conj:4s} {inst:16s} {c:12s} coste {coste:12.1f} / {c_ref:12.1f}  "
                  f"{'OK' if filas[-1]['Igual'] else 'DISTINTO'}", flush=True)
    df = pd.DataFrame(filas)
    if verbose:
        print(df.groupby("Conjunto")["Igual"].agg(["sum", "count"]).rename(columns={"sum": "iguales",
                                                                                "count": "comprobados"}))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", nargs="*", default=["X", "SINT", "XL", "XXL"])
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "results", "comprobacion_articulo1.csv"))
    a = ap.parse_args()
    df = comprobar(a.conjuntos, a.hilos)
    df.to_csv(a.salida, index=False)
    print(f"-> {a.salida}")
    sys.exit(0 if df["Igual"].all() else 1)


if __name__ == "__main__":
    main()
