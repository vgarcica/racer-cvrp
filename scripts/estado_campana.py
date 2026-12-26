# -*- coding: utf-8 -*-
"""¿Qué ha terminado de una campaña y qué medidas son sospechosas (p. ej. tomadas durante una suspensión)?

    python scripts/estado_campana.py                  # bloque A, sólo lee
    python scripts/estado_campana.py --limpiar        # copia de seguridad y quita las filas sospechosas
    python scripts/estado_campana.py configs/F5_motor_XL.json configs/F3_motor_XXL.json

Una medida es sospechosa si tarda más de 3 veces + 30 s lo que tardó en la campaña de octubre (results/), porque el
reloj sigue contando mientras el equipo está suspendido. También lo son las filas «omitido» o «error» que en octubre
no lo eran. Al final escribe la orden que falta por lanzar. No usar --limpiar con la campaña en marcha."""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BLOQUE_A = ["D0b_rac_vs_racer_1hilo", "D0_rac_vs_racer", "D1_constructores", "D1c_rcw_arranques", "F1_complejidad_1hilo",
            "F2_complejidad_16hilos", "D6_limite_constructores", "D6b_rcw_curva_XXL"]
ALEATORIOS = ("RCW", "PyVRP-init")


def arreglar_filas(df):  # copia de racer.banco: así no se carga numba con una campaña en marcha
    """Recoloca las filas «omitido»/«error» que versiones anteriores guardaban desplazadas (con menos columnas)."""
    if not len(df) or "Constructor" not in df or "Rutas BKS" not in df:
        return df
    mal = pd.to_numeric(df["Rutas BKS"], errors="coerce").isna() & df["Rutas BKS"].notna()
    if mal.any():
        df = df.astype(object)
        viejas = df[mal].copy()
        df.loc[mal, [c for c in df.columns if c not in ("Instancia", "n", "BKS", "Cota rutas")]] = np.nan
        df.loc[mal, "Constructor"] = viejas["Rutas BKS"]
        df.loc[mal, "rep"] = viejas["Constructor"]
        df.loc[mal, "Estado"] = viejas["rep"]
    for c in df.columns:
        if c not in ("Instancia", "Constructor", "Estado"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["rep"] = df["rep"].astype(int)
    return df


def leer(p):
    try:
        return arreglar_filas(pd.read_csv(p)) if os.path.exists(p) else None
    except pd.errors.EmptyDataError:
        return None


def sospechosas(d, o, col):
    """Máscara de filas sospechosas de d comparando con las de octubre (o)."""
    est = d["Estado"].astype(str) if "Estado" in d else pd.Series("ok", index=d.index)
    ref, ok_oct = {}, set()
    if o is not None:
        eo = o["Estado"].astype(str) if "Estado" in o else pd.Series("ok", index=o.index)
        ref = o[eo == "ok"].groupby(["Instancia", col])["Tiempo (s)"].max().to_dict()
        ok_oct = set(ref)
    m = []
    for k, t, e in zip(zip(d["Instancia"], d[col]), d["Tiempo (s)"], est):
        m.append((e != "ok" and k in ok_oct) or (e == "ok" and k in ref and t > 3 * ref[k] + 30))
    return pd.Series(m, index=d.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--salida", default="results_v090")
    ap.add_argument("--referencia", default="results")
    ap.add_argument("--limpiar", action="store_true")
    a = ap.parse_args()
    fs = [f for p in a.configs for f in sorted(glob.glob(p))] or \
         [os.path.join(RAIZ, "configs", n + ".json") for n in BLOQUE_A]
    sal = a.salida if os.path.isabs(a.salida) else os.path.join(RAIZ, a.salida)
    orc = a.referencia if os.path.isabs(a.referencia) else os.path.join(RAIZ, a.referencia)
    faltan, pend_limpiar, ultima = [], 0, 0.0
    print(f"{'Experimento':<27}{'Hecho':>12}  {'Estado':<12}{'Última escritura':<18}{'Tiempo/oct.':>11}")
    detalle = []
    for f in fs:
        with open(f, encoding="utf-8") as fh:
            c = json.load(fh)
        nom = c.get("nombre", os.path.splitext(os.path.basename(f))[0])
        curva = c["tipo"] == "rcw_arranques"
        fich = "curvas.csv" if curva else "ejecuciones.csv"
        p = os.path.join(sal, nom, fich)
        d, o = leer(p), leer(os.path.join(orc, nom, fich))
        n_inst = len(c["instancias"])
        if d is None:
            print(f"{nom:<27}{'0':>12}  {'sin empezar' if not os.path.isdir(os.path.join(sal, nom)) else 'sin datos'}")
            faltan.append(f)
            continue
        mt = os.path.getmtime(p)
        ultima = max(ultima, mt)
        razon = float("nan")
        if curva:
            col, hecho, total, unidad = "RCW", d["Instancia"].nunique(), n_inst, "inst."
            k = ["Instancia", "RCW", "rep"]
            t = d.groupby(k)["Tiempo estimado (s)"].max()
            mala = pd.Series(False, index=t.index)
            if o is not None:
                to = o.groupby(k)["Tiempo estimado (s)"].max().reindex(t.index)
                mala, razon = t > 3 * to + 30, (t / to).median()
            for q in t.index[mala]:
                detalle.append(f"  {nom}: {q[0]} {q[1]} rep {q[2]}: {t[q]:.0f} s (hay que repetir el experimento entero)")
            completo = hecho >= total and not mala.any()
        else:
            col = "Método" if "Método" in d else "Constructor"
            if o is not None and len(o):
                total = len(o.drop_duplicates(["Instancia", col, "rep"]))
            elif c["tipo"] == "completo":
                total = n_inst * len(c["metodos"]) * c["replicas"]
            else:
                total = sum(n_inst * (c.get("replicas", 3) if m.startswith(ALEATORIOS) else
                                      c.get("replicas_deterministas", 1)) for m in c["constructores"])
            m = sospechosas(d, o, col)
            unidad, hecho = "medidas", len(d[~m].drop_duplicates(["Instancia", col, "rep"]))
            if o is not None:
                j = d[~m].merge(o, on=["Instancia", col, "rep"], suffixes=("", "_o"))
                j = j[j[col].isin(["RAC", "CW", "CWg200", "RCW", "RCWg200"]) & (j["Tiempo (s)_o"] > 0.005)]
                razon = (j["Tiempo (s)"] / j["Tiempo (s)_o"]).median()
            for _, r in d[m].iterrows():
                detalle.append(f"  {nom}: {r['Instancia']} {r[col]} rep {r['rep']}: {r['Tiempo (s)']:.0f} s "
                               f"[{r.get('Estado', 'ok')}]")
            if m.any():
                pend_limpiar += int(m.sum())
                if a.limpiar:
                    copia = p + time.strftime(".copia_%Y%m%d_%H%M%S")
                    shutil.copy2(p, copia)
                    d[~m].to_csv(p, index=False)
                    detalle.append(f"  {nom}: quitadas {int(m.sum())} filas; copia en {os.path.basename(copia)}")
            completo = hecho >= total
        if not completo:
            faltan.append(f)
        print(f"{nom:<27}{f'{hecho}/{total}':>12}  {'COMPLETO' if completo else 'a medias':<12}"
              f"{time.strftime('%d-%m %H:%M', time.localtime(mt)):<18}{razon:>11.2f}   ({unidad})")
    if ultima:
        print(f"\nÚltima medida guardada: hace {(time.time() - ultima) / 60:.0f} min.")
    print("Tiempo/oct.: mediana de RAC, CW y ahorros, que no han cambiado. Cerca de 1 = misma velocidad que en octubre.")
    print("\nMedidas sospechosas:" + ("\n" + "\n".join(detalle) if detalle else " ninguna."))
    if pend_limpiar and not a.limpiar:
        print("\nAntes de reanudar:  python scripts/estado_campana.py --limpiar")
    if faltan:
        rel = " ".join(os.path.relpath(f, RAIZ).replace(os.sep, "/") for f in faltan)
        print(f"\nFalta lanzar:\npython scripts/experimento.py {rel} --salida {a.salida} --reanudar")
    else:
        print("\nTodo completo.")


if __name__ == "__main__":
    main()
