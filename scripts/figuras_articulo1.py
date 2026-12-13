# -*- coding: utf-8 -*-
"""Figuras del artículo 1 a partir de las carpetas de resultados.

    python scripts/figuras_articulo1.py RESULTADOS SALIDA
RESULTADOS contiene D6b_rcw_curva_XXL, F1_complejidad_1hilo, F2_complejidad_16hilos, F3_motor_XXL,
F4_motor_XXL_grandes y F5_motor_XL; SALIDA recibe fig_curvas.pdf, fig_complejidad.pdf y fig_longitud.pdf."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C_RCW, C_RACER, C_CW, C_RAC = "#2b6cb0", "#c0392b", "#7f8c8d", "#8e44ad"

# 1) curvas del RCW frente a RACERg50 (D6b)
c = pd.read_csv(os.path.join(R, "D6b_rcw_curva_XXL", "curvas.csv"))
r = pd.read_csv(os.path.join(R, "D6b_rcw_curva_XXL", "referencias.csv"))
insts = list(dict.fromkeys(c["Instancia"]))
fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.4), constrained_layout=True)
for ax, ni in zip(axs.flat, insts):
    g = c[c.Instancia == ni].groupby("Arranques").agg(gap=("Gap mejor (%)", "mean"), t=("Tiempo estimado (s)", "mean"))
    ax.plot(g.t, g.gap, "-o", ms=2, lw=1.2, color=C_RCW, label="RCWg200, best of $k$")
    q = r[(r.Instancia == ni) & (r.Constructor == "RACERg50")].iloc[0]
    ax.plot(q["Tiempo (s)"], q["Gap (%)"], "D", ms=5, color=C_RACER, label="RACERg50")
    ax.set_xscale("log")
    ax.set_title(ni, fontsize=8)
    ax.grid(True, lw=0.3, alpha=0.5)
for ax in axs[1]:
    ax.set_xlabel("time (s)")
for ax in axs[:, 0]:
    ax.set_ylabel("gap (%)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=7, frameon=False)
fig.savefig(os.path.join(OUT, "fig_curvas.pdf"))

# 2) complejidad (F1 y F2)
orden = [("CW", "CW", C_CW, "-"), ("CWg200", "CW granular", C_CW, ":"), ("RCWg200", "RCWg200, 64 starts", C_RCW, "--"),
         ("RAC-control", "RAC", C_RAC, "-"), ("RACER", "RACER", C_RACER, "-"), ("RACERg50", "RACERg50", C_RACER, "--")]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), constrained_layout=True, sharey=False)
for j, (exp, tit) in enumerate([("F1_complejidad_1hilo", "1 thread"), ("F2_complejidad_16hilos", "16 threads")]):
    d = pd.read_csv(os.path.join(R, exp, "ejecuciones.csv"))
    d = d[d.Estado == "ok"]
    d["L"] = d.Instancia.str.extract(r"-L(\d+)-")[0].astype(int)
    for i, L in enumerate((20, 100)):
        ax = axs[2 * j + i]
        for k, lab, col, ls in orden:
            h = d[(d.Constructor == k) & (d.L == L)].sort_values("n")
            ax.plot(h.n, h["Tiempo (s)"], ls, color=col, lw=1.1, marker="o", ms=2, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{tit}, $L\\approx{L}$", fontsize=8)
        ax.set_xlabel("$n$")
        ax.grid(True, lw=0.3, alpha=0.5)
axs[0].set_ylabel("time (s)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=6, fontsize=7, frameon=False)
fig.savefig(os.path.join(OUT, "fig_complejidad.pdf"))

# 3) diferencia final RACERg50 - RCWg200 frente a clientes por ruta (F5, F3, F4)
fig, ax = plt.subplots(figsize=(3.5, 2.4), constrained_layout=True)
for exp, mk, lab in [("F5_motor_XL", "o", "XL (F5)"), ("F3_motor_XXL", "s", "XXL (F3)"), ("F4_motor_XXL_grandes", "^", "large XXL (F4)")]:
    d = pd.read_csv(os.path.join(R, exp, "ejecuciones.csv"))
    p = d.pivot_table(index="Instancia", columns="Método", values="Gap (mín. coste)", aggfunc="mean")
    rt = d.groupby("Instancia")["Rutas (mín. rutas)"].min()
    n = d.groupby("Instancia")["n"].first()
    diff = p["RACERg50+EP-ILS-RVNDi"] - p["RCWg200+EP-ILS-RVNDi"]
    ax.scatter(n / rt, diff, marker=mk, s=18, label=lab, color=C_RACER if exp != "F5_motor_XL" else C_RCW)
ax.axhline(0, color="k", lw=0.6)
ax.set_xscale("log")
ax.set_xlabel("customers per route")
ax.set_ylabel("RACERg50 $-$ RCWg200\n(final gap, points)")
ax.legend(fontsize=6, frameon=False)
ax.grid(True, lw=0.3, alpha=0.5)
fig.savefig(os.path.join(OUT, "fig_longitud.pdf"))
print("ok")
