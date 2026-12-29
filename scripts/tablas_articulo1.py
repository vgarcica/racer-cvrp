# -*- coding: utf-8 -*-
"""Recalcula las tablas del artículo 1 a partir de los CSV guardados (sin volver a ejecutar nada).

    python scripts/tablas_articulo1.py [RESULTADOS] [--salida CARPETA] [--tablas T2 T8]

Cada experimento se busca en RESULTADOS (por defecto results_v090) y, si no está, en results/; las carpetas del servidor,
que llevan fecha y máquina en el nombre, se encuentran por el principio. Numeración de la versión v3 del manuscrito:
    T2  tab:equiv       RAC frente a RACER con un hilo (D0b); con 16 hilos, T2b (D0)
    T3  tab:complexity  pendiente b de log t frente a log n y tiempo en el tamaño mayor (F1 y F2b, servidor)
    T3b                 lo mismo con el número de simulaciones, que no depende de la máquina (F2b)
    T4  tab:rcwk        mejor de k arranques de los ahorros aleatorizados en X (D1c); T4b, a igual tiempo que RACER
    T5  tab:eqtime      igual tiempo de construcción en las belgas (D6b)
    T6  tab:pub         construcción en las belgas (D6, D6b)
    T7  tab:verypy      constructores clásicos de VeRyPy (V1)
    T8  tab:final       solución final con PyVRP (F10, F6, F7) y FILO2 (F8, F9), por solución inicial
    A1  tab:granular    elección de K (D7a, D6, D6b)
Wilcoxon por instancia: primero se promedian las réplicas."""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

R = "results_v090"
GAP = "Gap (mín. coste)"


def carpeta(exp):
    """Carpeta del experimento, primero en R y después en results/. Si hay campañas del servidor («exp__fecha__máquina»), la
    última; si no, la del nombre exacto (en results/, las de octubre con la versión 0.8.8)."""
    for r in dict.fromkeys((R, "results")):
        c = [d for d in sorted(glob.glob(os.path.join(r, exp + "__*"))) if os.path.exists(os.path.join(d, "ejecuciones.csv"))
             or os.path.exists(os.path.join(d, "curvas.csv"))]
        if c:
            return c[-1]
        if os.path.isdir(os.path.join(r, exp)):
            return os.path.join(r, exp)
    raise FileNotFoundError(exp)


def _csv(exp, f="ejecuciones.csv"):
    return pd.read_csv(os.path.join(carpeta(exp), f))


def _ok(d):
    """Filas válidas: réplicas numéricas y ejecuciones terminadas (descarta 'omitido'/'error')."""
    rep = pd.to_numeric(d["rep"], errors="coerce")
    ok = rep.notna()
    if "Estado" in d:
        ok &= d["Estado"].astype(str) == "ok"
    return d[ok].assign(rep=rep[ok].astype(int))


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


# ----------------------------------------------------------------------------------------------- T2
def t2_equiv(exp="D0b_rac_vs_racer_1hilo"):
    d = _ok(_csv(exp))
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


# ----------------------------------------------------------------------------------------------- T3
def t3_complexity(col="Tiempo (s)", exps=(("F1_complejidad_1hilo", "1 hilo"), ("F2b_complejidad_12hilos", "12 hilos"))):
    filas = []
    for exp, tit in exps:
        d = _ok(_csv(exp))
        d["L"] = d.Instancia.str.extract(r"-L(\d+)")[0].astype(int)
        for (c, L), g in d.dropna(subset=[col]).groupby(["Constructor", "L"]):
            g = g.groupby("n")[col].median()
            g2 = g[g.index >= 1000]
            r = stats.linregress(np.log(g2.index), np.log(g2.values))
            hw = stats.t.ppf(0.975, len(g2) - 2) * r.stderr
            filas.append({"Experimento": tit, "L": L, "Constructor": c, "b": r.slope, "semianchura": hw,
                          "n_max": g.index.max(), "en n_max": g.iloc[-1]})
    return pd.DataFrame(filas).pivot_table(index="Constructor", columns=["Experimento", "L"],
                                            values=["b", "semianchura", "en n_max", "n_max"]).round(2)


def t3b_simulaciones():
    return t3_complexity("Evaluaciones", (("F2b_complejidad_12hilos", "simulaciones"),))


# ----------------------------------------------------------------------------------------------- A1
def a1_granular():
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
    return out.round(2)


# ----------------------------------------------------------------------------------------------- T4
def t4_rcwk():
    c = _csv("D1c_rcw_arranques", "curvas.csv")
    k = [1, 16, 32, 64, 256, 1024]
    c = c[c.Arranques.isin(k)]
    return c.groupby(["RCW", "Arranques"]).agg(gap=("Gap mejor (%)", "mean"),
                                               tiempo=("Tiempo estimado (s)", "mean")).unstack(1).round(3)


def t4b_eqtime_x():
    """Ahorros aleatorizados en el tiempo de RACER en cada instancia X (interpolando su curva)."""
    c, ref = _csv("D1c_rcw_arranques", "curvas.csv"), _csv("D1c_rcw_arranques", "referencias.csv")
    ref = ref[ref.Constructor == "RACER"].set_index("Instancia")
    filas = []
    for (v, i), g in c.groupby(["RCW", "Instancia"]):
        g = g.groupby("Arranques").agg(gap=("Gap mejor (%)", "mean"), t=("Tiempo estimado (s)", "mean"))
        t = ref.loc[i, "Tiempo (s)"]
        filas.append({"RCW": v, "Instancia": i, "RACER": ref.loc[i, "Gap (%)"], "s": t, "gap RCW": np.interp(t, g.t, g.gap),
                      "k": np.interp(t, g.t, g.index)})
    f = pd.DataFrame(filas).assign(dif=lambda x: x.RACER - x["gap RCW"])
    return f.groupby("RCW").agg(RACER=("RACER", "mean"), s=("s", "mean"), RCW=("gap RCW", "mean"), k=("k", "mean"),
                                mejor=("dif", lambda x: int((x < 0).sum())), p=("dif", _wil))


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
    d = _csv("V1_verypy_X")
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
BELGAS = tuple(K_XXL)
INICIAL = {"": "Own", "CW": "CW", "RCW": "Savings", "RCWg200": "Savings", "RACER": "RACER", "RACERg50": "RACER"}
FINAL = {"PyVRP": ("F10_arranque_pyvrp_X", "F6_arranque_pyvrp_XL", "F7_arranque_pyvrp_XXL"),
         "FILO2": ("F8_arranque_filo2", "F9_arranque_filo2_grandes", "F9b_arranque_filo2_Flanders2")}


def _grupo(i, n):
    return ("X" if i.startswith("X-") else "XL" if i.startswith("XL-") else
            "Belgas 3000-7000" if n <= 7000 else "Belgas 10000-30000")


def final_por_instancia():
    """Gap final medio por método de mejora, instancia y solución inicial (los experimentos que falten se saltan)."""
    partes = []
    for motor, exps in FINAL.items():
        for exp in exps:
            try:
                d = _ok(_csv(exp))
                v = json.load(open(os.path.join(carpeta(exp), "meta.json"), encoding="utf-8"))["entorno"].get("racer", "")
            except FileNotFoundError:
                print(f"  (falta {exp})")
                continue
            if str(v) < "0.9":          # los de octubre (v0.8.8) no son de este artículo
                print(f"  ({exp}: sólo está el de la versión {v})")
                continue
            d["Inicial"] = [INICIAL[m.split("+")[0] if "+" in m else ""] for m in d["Método"]]
            g = d.pivot_table(index=["Instancia", "n"], columns="Inicial", values=GAP, aggfunc="mean").reset_index()
            g["Rutas"] = [n / n_por_ruta(i, n) for i, n in zip(g.Instancia, g.n)]
            partes.append(g.assign(Motor=motor, Grupo=[_grupo(i, n) for i, n in zip(g.Instancia, g.n)]))
    f = pd.concat(partes, ignore_index=True)
    # Flanders2 está en F9 (terminado con --reanudar) y en F9b, que la repite entera. Vale F9, la campaña prevista; F9b, de control
    f = f.drop_duplicates(["Motor", "Instancia"], keep="first")
    return f[f["RACER"].notna()].reset_index(drop=True)


def t8_final():
    f = final_por_instancia()
    filas = []
    for motor, fm in f.groupby("Motor", sort=False):
        grupos = [(k, g) for k, g in fm.groupby("Grupo", sort=False)] + [("Más de 1000", fm[fm.Grupo != "X"])]
        for k, g in grupos:
            fila = {"Motor": motor, "Grupo": k, "Inst.": len(g)}
            fila.update({c: g[c].mean() for c in ("Own", "CW", "Savings", "RACER") if c in g and g[c].notna().any()})
            for c in ("Own", "CW", "Savings"):
                if c in fila:
                    x = (g.RACER - g[c]).values
                    fila.update({f"dif {c}": x.mean(), f"mejor {c}": f"{int((x < 0).sum())}/{len(x)}",
                                 f"p {c}": _wil(x) if len(x) > 5 else np.nan})
            filas.append(fila)
    return pd.DataFrame(filas).set_index(["Motor", "Grupo"])


TABLAS = dict(T2=t2_equiv, T2b=lambda: t2_equiv("D0_rac_vs_racer"), T3=t3_complexity, T3b=t3b_simulaciones, T4=t4_rcwk,
              T4b=t4b_eqtime_x, T5=t5_eqtime, T6=t6_pub, T7=t7_verypy, T8=t8_final, A1=a1_granular)


def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("resultados", nargs="?", default=R)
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
        print(f"\n=== {k} ===")
        print(t.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"))
        t.to_csv(os.path.join(out, f"{k}.csv"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
