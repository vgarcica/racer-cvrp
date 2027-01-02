# -*- coding: utf-8 -*-
"""Recalcula las tablas del artículo a partir de los CSV guardados (sin volver a ejecutar nada).

    python scripts/tablas_articulo1.py [--salida CARPETA] [--tablas T2 T9]

Cada tabla lee la carpeta de results/ que se llama como su experimento de configs/:
    T2  tab:equiv       RAC frente a RACER con un hilo (rac_racer_X_1h); con 12 hilos, T2b (rac_racer_X_12h)
    T3  tab:complexity  pendiente b de log t frente a log n y tiempo en el tamaño mayor (complejidad_1h y complejidad_12h)
    T3b                 lo mismo con el número de simulaciones, que no depende de la máquina
    T4  tab:rcwk        mejor de k arranques de los ahorros aleatorizados en X (ahorros_X); T4b, a igual tiempo que RACER
    T5  tab:bands       igual tiempo de construcción por longitud de ruta (ahorros_X, ahorros_XL, ahorros_XXL)
    T6  tab:eqtime      igual tiempo de construcción en las belgas (ahorros_XXL)
    T7  tab:pub         construcción en las belgas (constructores_XXL, cw_XXL)
    T8  tab:verypy      constructores clásicos de VeRyPy (verypy_X)
    T9  tab:final       solución final con PyVRP (pyvrp_*) y FILO2 (filo2_*), por solución inicial; T9b, por lote y longitud de ruta
    T10 tab:shape       forma de las rutas (forma_rutas, que genera experiments/forma_rutas.py)
    A1  tab:granular    elección de K (vecinos_K, constructores_XXL)
Los gaps se calculan con las mejores soluciones conocidas de instances/bks.csv. Wilcoxon por instancia: primero se promedian
las réplicas."""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(RAIZ, "results")
GAP = "Gap (mín. coste)"


def carpeta(exp):
    """Carpeta del experimento: la del nombre exacto o, si sólo está la del panel («exp__fecha__máquina»), la última."""
    c = [os.path.join(R, exp)] + sorted(glob.glob(os.path.join(R, exp + "__*")), reverse=True)
    for d in c:
        if any(os.path.exists(os.path.join(d, f)) for f in ("ejecuciones.csv", "curvas.csv")):
            return d
    raise FileNotFoundError(exp)


def _bks():
    return pd.read_csv(os.path.join(RAIZ, "instances", "bks.csv")).set_index("instancia")["bks"]


def _csv(exp, f="ejecuciones.csv"):
    """CSV del experimento, con los gaps referidos a instances/bks.csv (alguna BKS ha mejorado después de una campaña)."""
    d = pd.read_csv(os.path.join(carpeta(exp), f))
    if "BKS" in d:
        hoy = d["Instancia"].map(_bks()).fillna(d["BKS"])
        for c in [c for c in d.columns if c.startswith("Gap")]:
            g = pd.to_numeric(d[c], errors="coerce")
            d[c] = np.where(hoy == d["BKS"], g, 100 * ((1 + g / 100) * d["BKS"] / hoy - 1))
        d["BKS"] = hoy
    return d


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
def t2_equiv(exp="rac_racer_X_1h"):
    d = _ok(_csv(exp))
    t = d.pivot_table(index=["Instancia", "n"], columns="Constructor", values="Tiempo (s)", aggfunc="median") * 1000
    e = d.pivot_table(index=["Instancia", "n"], columns="Constructor", values="Evaluaciones", aggfunc="first")
    out = pd.DataFrame({"RAC (ms)": t["RAC-control"], "RACER (ms)": t["RACER"],
                        "S": t["RAC-control"] / t["RACER"], "Eval. RAC": e["RAC-control"], "Eval. RACER": e["RACER"]})
    out["Ratio"] = out["Eval. RAC"] / out["Eval. RACER"]
    out = out.reset_index().sort_values("n").set_index("Instancia")
    pie = pd.DataFrame({"S": [out.S.mean(), f"{out.S.min():.1f}-{out.S.max():.1f}"],
                        "Ratio": [out.Ratio.mean(), f"{out.Ratio.min():.1f}-{out.Ratio.max():.1f}"]},
                       index=[f"Media ({len(out)})", f"Rango ({len(out)})"])
    return pd.concat([out, pie])


# ----------------------------------------------------------------------------------------------- T3
def t3_complexity(col="Tiempo (s)", exps=(("complejidad_1h", "1 hilo"), ("complejidad_12h", "12 hilos"))):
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
    return t3_complexity("Evaluaciones", (("complejidad_12h", "simulaciones"),))


def _belgas():
    """Constructores en las 10 belgas: constructores_XXL y cw_XXL. En la campaña del portátil CW iba en la misma carpeta y
    RACERg50 estaba en la de los arranques."""
    d = _ok(_csv("constructores_XXL"))
    if "RACERg50" not in set(d.Constructor):
        r = _csv("ahorros_XXL", "referencias.csv")
        r = r[r.Constructor == "RACERg50"].rename(columns={"Gap (%)": GAP})
        d = pd.concat([d, r[["Instancia", "Constructor", GAP, "Tiempo (s)"]].assign(rep=0)], ignore_index=True)
    try:
        d = pd.concat([d, _ok(_csv("cw_XXL"))], ignore_index=True)
    except FileNotFoundError:
        pass
    return d


# ----------------------------------------------------------------------------------------------- A1
def a1_granular():
    d = _ok(_csv("vecinos_K"))
    d["Conjunto"] = np.where(d.Instancia.str.startswith("XL"), "XL",
                             np.where(d.Instancia.str.startswith("X-"), "X", "XXL4"))
    g = d.groupby(["Conjunto", "Constructor", "Instancia"]).agg(gap=(GAP, "mean"), t=("Tiempo (s)", "median"))
    out = g.groupby(["Conjunto", "Constructor"]).agg(gap=("gap", "mean"), tiempo=("t", "sum")).unstack(0)
    d6 = _belgas()
    r6 = d6[d6.Constructor.isin(["RACER", "RACERg30", "RACERg50", "RACERg100"])].groupby(["Constructor", "Instancia"]).agg(
        gap=(GAP, "mean"), tiempo=("Tiempo (s)", "median")).groupby("Constructor").agg(gap=("gap", "mean"), tiempo=("tiempo", "sum"))
    out[("gap", "XXL10")] = r6["gap"]
    out[("tiempo", "XXL10")] = r6["tiempo"]
    return out.round(2)


# ----------------------------------------------------------------------------------------------- T4
def t4_rcwk():
    c = _csv("ahorros_X", "curvas.csv")
    k = [1, 16, 32, 64, 256, 1024]
    c = c[c.Arranques.isin(k)]
    return c.groupby(["RCW", "Arranques"]).agg(gap=("Gap mejor (%)", "mean"),
                                               tiempo=("Tiempo estimado (s)", "mean")).unstack(1).round(3)


def t4b_eqtime_x():
    """Ahorros aleatorizados en el tiempo de RACER en cada instancia X (interpolando su curva)."""
    c, ref = _csv("ahorros_X", "curvas.csv"), _csv("ahorros_X", "referencias.csv")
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


# ----------------------------------------------------------------------------------------------- T6
def t6_eqtime(exp="ahorros_XXL"):
    c, ref = _csv(exp, "curvas.csv"), _csv(exp, "referencias.csv")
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


def igual_tiempo():
    """Por instancia: gap de RACER (recorrido completo en X, K = 50 por encima) y de los ahorros aleatorizados en el mismo tiempo
    (interpolando su curva) y con 1024 arranques, en las X, las XL y las belgas."""
    filas = []
    for exp, ref in (("ahorros_X", "RACER"), ("ahorros_XL", "RACERg50"), ("ahorros_XXL", "RACERg50")):
        c, r = _csv(exp, "curvas.csv"), _csv(exp, "referencias.csv")
        r = r[r.Constructor == ref].set_index("Instancia")
        for inst, g in c[c.RCW == "RCWg200"].groupby("Instancia", sort=False):
            g = g.groupby("Arranques").agg(gap=("Gap mejor (%)", "mean"), t=("Tiempo estimado (s)", "mean"))
            t, n = r.loc[inst, "Tiempo (s)"], int(r.loc[inst, "n"])
            filas.append({"Instancia": inst, "n": n, "Rutas": n_por_ruta(inst, n), "RACER": r.loc[inst, "Gap (%)"], "s": t,
                          "RCW": np.interp(t, g.t, g.gap), "k": np.interp(t, g.t, g.index), "RCW1024": g.gap.iloc[-1]})
    f = pd.DataFrame(filas)
    f["Tamaño"] = np.where(f.n <= 1000, "X", "Más de 1000")
    f["Tramo"] = f.Rutas.map(_tramo)
    return f


def t5_tramos():
    """Igual tiempo de construcción, por tamaño y longitud de ruta (tab:bands)."""
    f = igual_tiempo()
    f["dif"], f["dif1024"] = f.RACER - f.RCW, f.RACER - f.RCW1024
    orden = {"todas": 0, "menos de 20": 1, "20 a 40": 2, "40 o más": 3}
    g = pd.concat([f, f.assign(Tramo="todas")]).groupby(["Tamaño", "Tramo"])
    t = g.agg(inst=("dif", "size"), RACER=("RACER", "mean"), RCW=("RCW", "mean"), dif=("dif", "mean"),
              mejor=("dif", lambda x: int((x < 0).sum())), p=("dif", _wil), k=("k", "median"), RCW1024=("RCW1024", "mean"),
              mejor1024=("dif1024", lambda x: int((x < 0).sum())), p1024=("dif1024", _wil))
    return t.loc[sorted(t.index, key=lambda i: (i[0] != "X", orden[i[1]]))]


# ----------------------------------------------------------------------------------------------- T7
def t7_pub():
    d6 = _belgas()
    g = d6.pivot_table(index="Instancia", columns="Constructor", values=GAP, aggfunc="mean")
    t = d6.pivot_table(index="Instancia", columns="Constructor", values="Tiempo (s)", aggfunc="median")
    out = pd.DataFrame({"CW (ours)": g["CW"].fillna(g["CWg200"]), "CW granular (†)": g["CW"].isna(),
                        "RCWg200": g["RCWg200"], "RACERg50": g["RACERg50"], "RACERg100": g["RACERg100"],
                        "t_RCW": t["RCWg200"], "t_g50": t["RACERg50"]})
    return out.loc[list(K_XXL)].round(2)


# ----------------------------------------------------------------------------------------------- T8
def t8_verypy():
    d = _csv("verypy_X")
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


# ----------------------------------------------------------------------------------------------- T9
BELGAS = tuple(K_XXL)
INICIAL = {"": "Own", "CW": "CW", "RCW": "Savings", "RCWg200": "Savings", "RACER": "RACER", "RACERg50": "RACER"}
FINAL = {"PyVRP": ("pyvrp_X_1", "pyvrp_X_2", "pyvrp_XL_1", "pyvrp_XL_2", "pyvrp_XL_3", "pyvrp_XXL", "pyvrp_XXL_2"),
         "FILO2": ("filo2_XL_1", "filo2_XL_2", "filo2_XL_3", "filo2_XXL")}


def _tramo(x):
    """Longitud de ruta (clientes por ruta) en tres tramos, los mismos en todas las tablas."""
    return "menos de 20" if x < 20 else "20 a 40" if x < 40 else "40 o más"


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
            except FileNotFoundError:
                print(f"  (falta {exp})")
                continue
            d["Inicial"] = [INICIAL[m.split("+")[0] if "+" in m else ""] for m in d["Método"]]
            g = d.pivot_table(index=["Instancia", "n"], columns="Inicial", values=GAP, aggfunc="mean").reset_index()
            g["Rutas"] = [n / n_por_ruta(i, n) for i, n in zip(g.Instancia, g.n)]
            partes.append(g.assign(Motor=motor, Lote=exp, Grupo=[_grupo(i, n) for i, n in zip(g.Instancia, g.n)]))
    f = pd.concat(partes, ignore_index=True)
    f = f[f["RACER"].notna()].drop_duplicates(["Motor", "Instancia"], keep="last")    # Antwerp2: vale pyvrp_XXL_2
    return f.reset_index(drop=True)


def _comparar(g):
    fila = {"Inst.": len(g)}
    fila.update({c: g[c].mean() for c in ("Own", "CW", "Savings", "RACER") if c in g and g[c].notna().any()})
    for c in ("Own", "CW", "Savings"):
        if c in fila:
            x = (g.RACER - g[c]).values
            fila.update({f"dif {c}": x.mean(), f"mejor {c}": f"{int((x < 0).sum())}/{len(x)}",
                         f"p {c}": _wil(x) if len(x) > 5 else np.nan})
    return fila


def t9_final():
    f = final_por_instancia()
    filas = []
    for motor, fm in f.groupby("Motor", sort=False):
        for k, g in [(k, g) for k, g in fm.groupby("Grupo", sort=False)] + [("Más de 1000", fm[fm.Grupo != "X"])]:
            filas.append({"Motor": motor, "Grupo": k, **_comparar(g)})
    return pd.DataFrame(filas).set_index(["Motor", "Grupo"])


def t9b_desglose():
    """Las mismas comparaciones en las instancias con las que se desarrolló el método y en las nuevas (lotes _2 y _3), y por
    longitud de ruta."""
    f = final_por_instancia()
    f["Tam"] = np.where(f.Grupo == "X", "X", "Más de 1000")
    f["Nuevas"] = np.where(f.Lote.str.contains(r"_X_2$|_XL_[23]$"), "nuevas", "desarrollo")
    f["Largas"] = [_tramo(x) for x in f.n / f.Rutas]
    filas = []
    for (motor, tam), fm in f.groupby(["Motor", "Tam"], sort=False):
        for c in ("Nuevas", "Largas"):
            filas += [{"Motor": motor, "Tamaño": tam, "Grupo": k, **_comparar(g)} for k, g in fm.groupby(c, sort=False)]
    return pd.DataFrame(filas).set_index(["Motor", "Tamaño", "Grupo"])


# ----------------------------------------------------------------------------------------------- T10
def t10_forma():
    """Gap, arcos del depósito y anchura antes y después de la misma búsqueda local, y pruebas entre RACER y los ahorros."""
    d = _csv("forma_rutas")
    med = ["Gap (%)", "Arcos del depósito (%)", "Anchura (%)"]
    d["Tramo"] = d["Clientes por ruta"].map(_tramo)
    out = d.groupby(["Tramo", "Constructor", "Fase"])[med].mean().unstack(2)
    p = d.pivot_table(index="Instancia", columns=["Constructor", "Fase"], values=med)
    tramo = d.drop_duplicates("Instancia").set_index("Instancia")["Tramo"][p.index]
    for k in ("20 a 40", "40 o más"):
        for m in med:
            for f in ("antes", "después"):
                x = (p[m]["RACER"][f] - p[m]["RCW"][f])[tramo == k]
                print(f"  {k}: RACER - ahorros, {m} {f}: {x.mean():+.2f}, menor en {(x < 0).sum()}/{len(x)}, p = {_wil(x):.2g}")
    ancho = p["Anchura (%)"]["RACER"]["antes"] / p["Anchura (%)"]["RCW"]["antes"]
    r = stats.spearmanr(ancho, p["Gap (%)"]["RACER"]["después"] - p["Gap (%)"]["RCW"]["después"])
    print(f"  Spearman entre anchura relativa y diferencia final de gap: {r.statistic:.2f} (p = {r.pvalue:.2g})")
    return out


TABLAS = dict(T2=t2_equiv, T2b=lambda: t2_equiv("rac_racer_X_12h"), T3=t3_complexity, T3b=t3b_simulaciones, T4=t4_rcwk,
              T4b=t4b_eqtime_x, T5=t5_tramos, T6=t6_eqtime, T7=t7_pub, T8=t8_verypy, T9=t9_final, T9b=t9b_desglose, T10=t10_forma, A1=a1_granular)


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
        try:
            t = TABLAS[k]()
        except FileNotFoundError as e:
            print(f"\n=== {k} ===\n  (falta {e})")
            continue
        print(f"\n=== {k} ===")
        print(t.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"))
        t.to_csv(os.path.join(out, f"{k}.csv"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
