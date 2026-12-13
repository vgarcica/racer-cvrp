# -*- coding: utf-8 -*-
"""Recalcula las tablas del artículo 1 a partir de los CSV de results/ (sin volver a ejecutar nada).

    python scripts/tablas_articulo1.py [RESULTADOS] [--salida results/tablas_articulo1]

Cada tabla se imprime y se guarda como CSV. Numeración de la versión v8 del manuscrito:
    T1 tab:equiv       RAC frente a RACER con un hilo (D0b)
    T2 tab:complexity  pendiente b de log t frente a log n y tiempo en el tamaño mayor (F1, F2)
    T3 tab:granular    elección de K (D7a, D6, D6b, D7b)
    T4 tab:rcwk        mejor de k arranques del RCW en X (D1c)
    T5 tab:eqtime      igual tiempo de construcción en XXL (D6b)
    T6 tab:pub         construcción en las XXL belgas: columnas propias (D6, D6b)
    T7 tab:verypy      constructores clásicos de VeRyPy (V1)
    T8 tab:warm        arranque en caliente de PyVRP-ILS en X (D4) y XL (F6)
    T9 tab:engine      mismo motor, distintos constructores (D2, F5, F3, F4)
    T10 tab:routelen   gap final por longitud de ruta (F5, F3, F4)
Las pruebas de Wilcoxon son pareadas por instancia × réplica salvo que se diga otra cosa.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

R = "results"
GAP = "Gap (mín. coste)"


def _csv(exp, f="ejecuciones.csv"):
    return pd.read_csv(os.path.join(R, exp, f))


def _ok(d):
    """Filas válidas: réplicas numéricas (descarta 'omitido'/'error')."""
    rep = pd.to_numeric(d["rep"], errors="coerce")
    return d[rep.notna()].assign(rep=rep[rep.notna()].astype(int))


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return stats.wilcoxon(x).pvalue if len(x) > 0 and np.any(x != 0) else np.nan


def _rutas_k(nombre):
    m = re.search(r"-k(\d+)$", nombre)
    return int(m.group(1)) if m else None


# Rutas de la BKS de las XXL belgas (para n/k); las X y XL lo llevan en el nombre.
K_XXL = dict(Leuven1=203, Leuven2=46, Antwerp1=343, Antwerp2=120, Ghent1=485, Ghent2=110, Brussels1=512,
             Brussels2=182, Flanders1=684, Flanders2=256)


def n_por_ruta(inst, n):
    k = _rutas_k(inst) or K_XXL.get(inst)
    return n / k


# ----------------------------------------------------------------------------------------------- T1
def t1_equiv():
    d = _ok(_csv("D0b_rac_vs_racer_1hilo"))
    t = d.pivot_table(index=["Instancia", "n"], columns="Constructor", values="Tiempo (s)", aggfunc="median") * 1000
    e = d.pivot_table(index=["Instancia", "n"], columns="Constructor", values="Evaluaciones", aggfunc="first")
    out = pd.DataFrame({"RAC (ms)": t["RAC-control"], "RACER (ms)": t["RACER"],
                        "S": t["RAC-control"] / t["RACER"], "Eval. RAC": e["RAC-control"], "Eval. RACER": e["RACER"]})
    out["Ratio"] = out["Eval. RAC"] / out["Eval. RACER"]
    out = out.reset_index().sort_values("n").set_index("Instancia")
    pie = pd.DataFrame({"S": [out.S.mean(), f"{out.S.min():.1f}-{out.S.max():.1f}"],
                        "Ratio": [out.Ratio.mean(), f"{out.Ratio.min():.1f}-{out.Ratio.max():.1f}"]},
                       index=["Media (22)", "Rango (22)"])
    return pd.concat([out, pie])


# ----------------------------------------------------------------------------------------------- T2
def t2_complexity():
    filas = []
    for exp, col in (("F1_complejidad_1hilo", "1 hilo"), ("F2_complejidad_16hilos", "16 hilos")):
        d = _ok(_csv(exp))
        d["L"] = d.Instancia.str.extract(r"-L(\d+)")[0].astype(int)
        for (c, L), g in d.groupby(["Constructor", "L"]):
            g = g.groupby("n")["Tiempo (s)"].median()
            g2 = g[g.index >= 1000]
            r = stats.linregress(np.log(g2.index), np.log(g2.values))
            hw = stats.t.ppf(0.975, len(g2) - 2) * r.stderr
            filas.append(dict(Experimento=col, L=L, Constructor=c, b=r.slope, semianchura=hw, n_max=g.index.max(),
                              t_nmax=g.iloc[-1]))
    return pd.DataFrame(filas).pivot_table(index="Constructor", columns=["Experimento", "L"],
                                            values=["b", "semianchura", "t_nmax", "n_max"]).round(2)


# ----------------------------------------------------------------------------------------------- T3
def t3_granular():
    d = _ok(_csv("D7a_granular_K"))
    d["Conjunto"] = np.where(d.Instancia.str.startswith("XL"), "XL",
                             np.where(d.Instancia.str.startswith("X-"), "X", "XXL4"))
    g = d.groupby(["Conjunto", "Constructor", "Instancia"]).agg(gap=(GAP, "mean"), t=("Tiempo (s)", "median"))
    out = g.groupby(["Conjunto", "Constructor"]).agg(gap=("gap", "mean"), tiempo=("t", "sum")).unstack(0)
    d6 = _ok(_csv("D6_limite_constructores"))
    r6 = d6[d6.Constructor.isin(["RACER", "RACERg30", "RACERg100"])].groupby("Constructor").agg(
        gap=(GAP, "mean"), tiempo=("Tiempo (s)", "sum"))
    ref = _csv("D6b_rcw_curva_XXL", "referencias.csv")
    r50 = ref[ref.Constructor == "RACERg50"].agg({"Gap (%)": "mean", "Tiempo (s)": "sum"})
    r6.loc["RACERg50"] = [r50["Gap (%)"], r50["Tiempo (s)"]]
    out[("gap", "XXL10")] = r6["gap"]
    out[("tiempo", "XXL10")] = r6["tiempo"]
    d7 = _ok(_csv("D7b_granular_completo_XL"))
    f = d7.groupby("Método")[GAP].mean()
    f.index = [i.split("+")[0] for i in f.index]
    out[("gap", "XL final (D7b)")] = f
    return out.round(2)


# ----------------------------------------------------------------------------------------------- T4
def t4_rcwk():
    c = _csv("D1c_rcw_arranques", "curvas.csv")
    k = [1, 16, 32, 64, 256, 1024]
    c = c[c.Arranques.isin(k)]
    return c.groupby(["RCW", "Arranques"]).agg(gap=("Gap mejor (%)", "mean"),
                                               tiempo=("Tiempo estimado (s)", "mean")).unstack(1).round(3)


# ----------------------------------------------------------------------------------------------- T5
def t5_eqtime():
    c = _csv("D6b_rcw_curva_XXL", "curvas.csv")
    ref = _csv("D6b_rcw_curva_XXL", "referencias.csv")
    ref = ref[ref.Constructor == "RACERg50"].set_index("Instancia")
    filas = []
    for inst in dict.fromkeys(c.Instancia):
        g = c[c.Instancia == inst].groupby("Arranques").agg(gap=("Gap mejor (%)", "mean"),
                                                            t=("Tiempo estimado (s)", "mean"))
        gr, tr = ref.loc[inst, "Gap (%)"], ref.loc[inst, "Tiempo (s)"]
        if tr >= g.t.iloc[-1]:
            gap_t, k_t = g.gap.iloc[-1], f">={g.index[-1]}"
        else:
            gap_t = float(np.interp(tr, g.t, g.gap))
            k_t = int(round(np.interp(tr, g.t, g.index)))
        alc = g.index[g.gap <= gr]
        filas.append({"Instancia": inst, "RACERg50 gap": gr, "RACERg50 s": tr, "RCW mismo tiempo gap": gap_t,
                      "k": k_t, "RCW 1024 gap": g.gap.iloc[-1], "RCW 1024 s": g.t.iloc[-1],
                      "Arranques para igualar": int(alc[0]) if len(alc) else None})
    out = pd.DataFrame(filas).set_index("Instancia")
    out.loc["Media"] = [out["RACERg50 gap"].mean(), np.nan, out["RCW mismo tiempo gap"].mean(), None,
                        out["RCW 1024 gap"].mean(), np.nan, None]
    return out.round(2)


# ----------------------------------------------------------------------------------------------- T6
def t6_pub():
    d6 = _ok(_csv("D6_limite_constructores"))
    g = d6.pivot_table(index="Instancia", columns="Constructor", values=GAP, aggfunc="mean")
    t = d6.pivot_table(index="Instancia", columns="Constructor", values="Tiempo (s)", aggfunc="median")
    ref = _csv("D6b_rcw_curva_XXL", "referencias.csv")
    r50 = ref[ref.Constructor == "RACERg50"].set_index("Instancia")
    out = pd.DataFrame({"CW (ours)": g["CW"].fillna(g["CWg200"]), "CW granular (†)": g["CW"].isna(),
                        "RCWg200": g["RCWg200"], "RACERg50": r50["Gap (%)"], "RACERg100": g["RACERg100"],
                        "t_RCW": t["RCWg200"], "t_g50": r50["Tiempo (s)"]})
    return out.loc[list(K_XXL)].round(2)


# ----------------------------------------------------------------------------------------------- T7
def t7_verypy():
    d = pd.read_csv(os.path.join(R, "V1_verypy_X", "ejecuciones.csv"))
    d = d[d.Estado == "ok"]
    g = d.groupby(["Instancia", "Método"])[["Gap", "Gap +3opt"]].mean()
    G, G3 = g["Gap"].unstack(), g["Gap +3opt"].unstack()
    filas = []
    for m in G.columns:
        idx = G[m].dropna().index
        fila = {"Método": m, "Instancias": len(idx), "Gap": G.loc[idx, m].mean(), "Gap +3opt": G3.loc[idx, m].mean(),
                "RACER (mismas inst.)": G.loc[idx, "RACER"].mean(),
                "RACER +3opt (mismas inst.)": G3.loc[idx, "RACER"].mean()}
        if m != "RACER":
            for col, T in (("", G), (" +3opt", G3)):
                x = (T.loc[idx, "RACER"] - T.loc[idx, m])
                fila["RACER mejor" + col] = f"{int((x < 0).sum())}/{len(idx)}"
                fila["p" + col] = _wil(x)
        filas.append(fila)
    return pd.DataFrame(filas).set_index("Método").sort_values("Gap")


# ----------------------------------------------------------------------------------------------- T8
def t8_warm():
    salida = {}
    for exp, ref in (("D4_arranque_pyvrp", "RACER+PyVRP-ILS"), ("F6_arranque_pyvrp_XL", "RACERg50+PyVRP-ILS")):
        d = _ok(_csv(exp))
        p = d.pivot_table(index=["Instancia", "rep"], columns="Método", values=GAP)
        filas = []
        for m in p.columns:
            x = p[ref] - p[m]
            gi = x.groupby(level=0).mean()
            filas.append({"Método": m, "Gap medio": p[m].mean(),
                          "Instancias con RACER mejor": f"{int((gi < 0).sum())}/{len(gi)}" if m != ref else "",
                          "Δ RACER − método": x.mean() if m != ref else np.nan,
                          "p": _wil(x) if m != ref else np.nan})
        salida[exp] = pd.DataFrame(filas).set_index("Método")
    return pd.concat(salida)


# ----------------------------------------------------------------------------------------------- T9
MOTOR = {"D2_decisivo_X": ("RACER+EP-ILS-RVNDi", "RCW+EP-ILS-RVNDi"),
         "F5_motor_XL": ("RACERg50+EP-ILS-RVNDi", "RCWg200+EP-ILS-RVNDi"),
         "F3_motor_XXL": ("RACERg50+EP-ILS-RVNDi", "RCWg200+EP-ILS-RVNDi"),
         "F4_motor_XXL_grandes": ("RACERg50+EP-ILS-RVNDi", "RCWg200+EP-ILS-RVNDi")}


def t9_engine():
    filas = []
    for exp, (a, b) in MOTOR.items():
        d = _ok(_csv(exp))
        p = d.pivot_table(index=["Instancia", "rep"], columns="Método", values=GAP)
        fila = {"Experimento": exp, "Instancias": p.index.get_level_values(0).nunique()}
        for m in p.columns:
            fila[m.replace("+EP-ILS-RVNDi", "")] = p[m].mean()
        x = p[a] - p[b]
        fila["Δ"] = x.mean()
        fila["p"] = _wil(x)
        fila["pares RACER mejor"] = f"{int((x < 0).sum())}/{len(x)}"
        fila["instancias RACER mejor"] = f"{int((x.groupby(level=0).mean() < 0).sum())}/{fila['Instancias']}"
        filas.append(fila)
    cols = ["Experimento", "Instancias", "CW", "RCW", "RCWg200", "RACER", "RACERg50", "PyVRP-ILS", "Δ", "p",
            "pares RACER mejor", "instancias RACER mejor"]
    out = pd.DataFrame(filas)
    return out[[c for c in cols if c in out]].set_index("Experimento")


# ----------------------------------------------------------------------------------------------- T10
def t10_routelen(umbral=44):
    filas = []
    for exp in ("F5_motor_XL", "F3_motor_XXL", "F4_motor_XXL_grandes"):
        d = _ok(_csv(exp))
        d["larga"] = [n_por_ruta(i, n) >= umbral for i, n in zip(d.Instancia, d.n)]
        a, b = MOTOR[exp]
        for larga, g in d.groupby("larga"):
            p = g.pivot_table(index="Instancia", columns="Método", values=GAP, aggfunc="mean")
            filas.append({"Experimento": exp, "Rutas": "largas" if larga else "cortas", "Instancias": len(p),
                          "RCWg200": p[b].mean(), "RACERg50": p[a].mean()})
    return pd.DataFrame(filas).set_index(["Experimento", "Rutas"]).round(2)


TABLAS = dict(T1=t1_equiv, T2=t2_complexity, T3=t3_granular, T4=t4_rcwk, T5=t5_eqtime, T6=t6_pub, T7=t7_verypy,
              T8=t8_warm, T9=t9_engine, T10=t10_routelen)


def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("resultados", nargs="?", default="results")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--tablas", nargs="*", default=list(TABLAS))
    a = ap.parse_args()
    R = a.resultados
    out = a.salida or os.path.join(R, "tablas_articulo1")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for k in a.tablas:
        t = TABLAS[k]()
        print(f"\n=== {k} ({TABLAS[k].__name__}) ===")
        print(t.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"))
        t.to_csv(os.path.join(out, f"{k}_{TABLAS[k].__name__}.csv"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
