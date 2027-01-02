# -*- coding: utf-8 -*-
"""Figuras del artículo a partir de los resultados guardados.

    python scripts/figuras_articulo1.py [RESULTADOS] [SALIDA]      # por defecto, results y figs
SALIDA recibe fig_curvas.pdf (ahorros_XXL), fig_complejidad.pdf (complejidad_12h) y fig_final.pdf (pyvrp_* y filo2_*, con los que haya)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tablas_articulo1 as T

T.R = sys.argv[1] if len(sys.argv) > 1 else T.R
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C_RCW, C_RACER, C_CW, C_RAC = "#2b6cb0", "#c0392b", "#7f8c8d", "#8e44ad"


def rejilla(ax):
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.set_axisbelow(True)


def curvas():
    """Mejor de k arranques de los ahorros aleatorizados frente a RACER (K = 50) en las belgas."""
    c, r = T._csv("ahorros_XXL", "curvas.csv"), T._csv("ahorros_XXL", "referencias.csv")
    insts = list(dict.fromkeys(c["Instancia"]))
    orden = [i for i in insts if i.endswith("1")] + [i for i in insts if i.endswith("2")]    # rutas cortas arriba, largas abajo
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.4), constrained_layout=True)
    for ax, ni in zip(axs.flat, orden):
        g = c[c.Instancia == ni].groupby("Arranques").agg(gap=("Gap mejor (%)", "mean"), t=("Tiempo estimado (s)", "mean"))
        ax.plot(g.t, g.gap, "-o", ms=2, lw=1.2, color=C_RCW, label="Randomized savings, best of $k$ starts")
        q = r[(r.Instancia == ni) & (r.Constructor == "RACERg50")].iloc[0]
        ax.plot(q["Tiempo (s)"], q["Gap (%)"], "D", ms=5, color=C_RACER, label="RACER, $K=50$")
        ax.set_xscale("log")
        ax.set_title(ni, fontsize=8)
        rejilla(ax)
    for ax in axs[1]:
        ax.set_xlabel("time (s)")
    axs[0, 0].set_ylabel("short routes\ngap (%)")
    axs[1, 0].set_ylabel("long routes\ngap (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    fig.savefig(os.path.join(OUT, "fig_curvas.pdf"))


def complejidad(exp="complejidad_12h"):
    orden = [("RAC-control", "RAC", C_RAC, "-", "s"), ("RACER", "RACER, full scan", C_RACER, "-", "o"),
             ("RACERg50", "RACER, $K=50$", C_RACER, "--", "D"), ("CW", "Clarke–Wright", C_CW, "-", "^"),
             ("RCWg200", "Rand. savings, 64 starts", C_RCW, "--", "v"), ("CWg200", "Clarke–Wright, 200 neighbours", C_CW, ":", "x")]
    d = T._ok(T._csv(exp))
    d["L"] = d.Instancia.str.extract(r"-L(\d+)-")[0].astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1), constrained_layout=True, sharey=True)
    for ax, L in zip(axs, (20, 100)):
        for k, lab, col, ls, mk in orden:
            h = d[(d.Constructor == k) & (d.L == L)].groupby("n")["Tiempo (s)"].median()
            ax.plot(h.index, h.values, ls, color=col, lw=1.2, marker=mk, ms=3, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([500, 1000, 2000, 4000, 8000, 16000], ["500", "1000", "2000", "4000", "8000", "16 000"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"({'a' if L == 20 else 'b'}) about {L} customers per route", fontsize=8)
        ax.set_xlabel("customers")
        rejilla(ax)
    axs[0].set_ylabel("time (s)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7, frameon=False)
    fig.savefig(os.path.join(OUT, "fig_complejidad.pdf"))


def final():
    """Diferencia final RACER - ahorros aleatorizados frente a clientes por ruta, un panel por método de mejora."""
    f = T.final_por_instancia()
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), constrained_layout=True, sharey=True, sharex=True)
    est = {"X": ("X", "o", C_CW), "XL": ("XL", "s", C_RCW), "Belgas": ("XXL (Belgian)", "D", C_RACER)}
    for ax, m, a in zip(axs, ("PyVRP", "FILO2"), "ab"):
        g = f[f.Motor == m]
        for k, (lab, mk, col) in est.items():
            h = g[g.Grupo.str.split().str[0] == k]
            if len(h):
                ax.plot(h.n / h.Rutas, h.RACER - h.Savings, mk, ms=3.5, color=col, mec="white", mew=0.4, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        for x in (20, 40):                          # límites de los tramos de longitud de ruta
            ax.axvline(x, color="k", lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([3, 10, 20, 40, 100, 200], ["3", "10", "20", "40", "100", "200"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"({a}) {m}", fontsize=8)
        ax.set_xlabel("customers per route")
        rejilla(ax)
        ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel("final gap, RACER $-$ rand. savings\n(percentage points)")
    fig.savefig(os.path.join(OUT, "fig_final.pdf"))


if __name__ == "__main__":
    curvas()
    complejidad()
    final()
    print("ok ->", OUT)
