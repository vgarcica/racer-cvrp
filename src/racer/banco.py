# -*- coding: utf-8 -*-
"""Banco de experimentos (lo usan el notebook y scripts/experimento.py).

experimento_constructores(...)  sólo la fase constructiva: gap, rutas y tiempo de cada constructor.
experimento_completo(...)       construcción + mejora con presupuesto total (la construcción cuenta),
                                rivales PyVRP, trazas anytime y curvas de evolución.
Cada experimento guarda en <salida>/<nombre>/: CSV de ejecuciones (y trazas), resumen, meta.json
(entorno y configuración) y figuras PNG. Los CSV se escriben fila a fila: con reanudar=True una
campaña interrumpida continúa donde se quedó (se saltan las ejecuciones ya guardadas).
"""
import datetime
import json
import os
import platform
import subprocess
import time

import numba
import numpy as np
import pandas as pd

from . import config as cfg
from .constructores import RCW_DEFECTO, analizar, construir, es_aleatorio
from .instances import get_instance, read_sol
from .resolver import (MEJORA_DEFECTO, analizar_metodo, es_determinista, necesita_tiempo, resolver,
                       semillas_por_ronda)

# ----------------------------------------------------------------------------- utilidades
_INST = {}


def instancia(nombre):
    """get_instance con caché por (nombre, float32): la lectura queda fuera de los tiempos."""
    clave = (nombre, cfg.D_FLOAT32)
    if clave not in _INST:
        _INST[clave] = get_instance(nombre)
    return _INST[clave]


def comprobar_instancias(nombres, cargar=True):
    """Carga todas las instancias antes de empezar (y las deja en caché). Si falta alguna, error con la lista
    completa: X y XXL se descargan solas; XL y otras hay que copiarlas a mano en config.DATA_DIR."""
    faltan = []
    from .instances import _PATRON_SINT, _download, generar_sintetica
    for nm in nombres:
        try:
            if cargar:
                instancia(nm)
            elif _PATRON_SINT.match(nm):                 # sintéticas: se generan (sin cargarlas)
                generar_sintetica(*map(int, _PATRON_SINT.match(nm).groups()))
            elif not (nm.endswith(".vrp") and os.path.exists(nm)) and _download(nm, "vrp") is None:
                raise FileNotFoundError(nm)
        except FileNotFoundError:
            faltan.append(nm)
    if faltan:
        raise FileNotFoundError(
            f"Faltan {len(faltan)} instancias: {faltan}. X y XXL se descargan solas del espejo de PyVRP; las demás "
            f"(p. ej. XL) hay que copiarlas como <nombre>.vrp (y <nombre>.sol) en {os.path.abspath(cfg.DATA_DIR)}")


def entorno():
    """Versiones, hardware y configuración (se guarda con cada experimento)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=os.path.dirname(__file__), timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    from . import __version__
    return dict(racer=__version__, git_commit=commit, python=platform.python_version(), numpy=np.__version__,
                numba=numba.__version__, plataforma=platform.platform(),
                procesador=platform.processor() or platform.machine(), cpu_count=os.cpu_count(), cpus=cfg.cpus(),
                hilos_numba=numba.get_num_threads(), capa_hilos=numba.threading_layer()
                if _hay_capa() else None, fecha=datetime.datetime.now().isoformat(timespec="seconds"),
                config={k: getattr(cfg, k) for k in ("D_FLOAT32", "GRANULAR_DESDE", "VND_GRANULAR_K",
                                                     "VNDI_GRANULAR_K", "VND_MODO", "ILS_GRANULAR_DESDE",
                                                     "ILS_KREC_DESDE")})


def _hay_capa():
    try:
        numba.threading_layer()
        return True
    except ValueError:
        return False


_T_REF = {}


def rcw_para(I, rcw):
    """Parámetros del RCW para la instancia I. Con rcw["t_como"] = "RACER" (u otro constructor), el límite
    de tiempo del RCW es el tiempo mediano (3 ejecuciones) de ese constructor en esta instancia."""
    if not rcw or not rcw.get("t_como"):
        return rcw
    ref = rcw["t_como"]
    clave = (I.get("name"), ref, cfg.D_FLOAT32, numba.get_num_threads())
    if clave not in _T_REF:
        _T_REF[clave] = float(np.median([construir(ref, I, 0)["tiempo"] for _ in range(3)]))
    return dict(rcw, t_s=_T_REF[clave], t_s100=None, fraccion=None)


def limite_tiempo(n_clientes, tiempo_s=None, s_100=None):
    """Segundos del límite más estricto (None si no hay límite de tiempo)."""
    lims = [x for x in (tiempo_s, None if s_100 is None else s_100 * n_clientes / 100) if x is not None]
    return min(lims) if lims else None


def _gap(c, bks):
    return 100.0 * (c / bks - 1.0) if bks else np.nan


def _rutas_bks(I):
    ruta = I.get("ruta", "")[:-4] + ".sol"
    return len(read_sol(ruta)[0]) if ruta and os.path.exists(ruta) else np.nan


def arreglar_filas(df):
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


class _Salida:
    """Carpeta del experimento y escritura incremental de CSV."""

    def __init__(self, salida, nombre, config, reanudar):
        self.dir = None if salida is None else os.path.join(salida, nombre)
        self.hechas = set()
        if self.dir is None:
            return
        os.makedirs(os.path.join(self.dir, "figuras"), exist_ok=True)
        meta = dict(config=config, entorno=entorno())
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)
        f = self.ruta("ejecuciones.csv")
        if reanudar and os.path.exists(f):
            prev = arreglar_filas(pd.read_csv(f))
            prev.to_csv(f, index=False)
            col = "Método" if "Método" in prev else "Constructor"
            self.hechas = {(a, b, int(c)) for a, b, c in zip(prev["Instancia"], prev[col], prev["rep"])}
        else:
            for x in ("ejecuciones.csv", "trazas.csv", "procesos.csv"):
                if os.path.exists(self.ruta(x)):
                    os.remove(self.ruta(x))

    def ruta(self, f):
        return os.path.join(self.dir, f)

    def anadir(self, f, filas):
        if self.dir is None or not filas:
            return
        p = self.ruta(f)
        df, nuevo = pd.DataFrame(filas), not os.path.exists(p)
        if not nuevo:                              # mismas columnas y orden que la cabecera (las omitidas traen menos)
            df = df.reindex(columns=pd.read_csv(p, nrows=0).columns)
        df.to_csv(p, mode="a", header=nuevo, index=False)

    def leer(self, f):
        p = None if self.dir is None else self.ruta(f)
        return pd.read_csv(p) if p and os.path.exists(p) else pd.DataFrame()


def _calentamiento():
    """Instancia aleatoria pequeña (mismo tipo de D que las reales) para compilar fuera de los tiempos."""
    rng = np.random.default_rng(0)
    xy = rng.integers(0, 1000, (40, 2)).astype(float)
    D = np.floor(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) + 0.5)
    D = D.astype(np.float32 if cfg.D_FLOAT32 else np.float64)
    dem = np.r_[0, rng.integers(1, 10, 39)].astype(np.int64)
    return dict(name="calentamiento", D=np.ascontiguousarray(D), demand=dem, capacity=30, bks=None, coords=xy,
                ruta=None)


def calentar_constructores(constructores, rcw=None):
    I = _calentamiento()
    if any(c.startswith("RCW") for c in constructores) and (rcw or {}).get("t_como"):
        construir(rcw["t_como"], I, 0)
    rcw = {k: v for k, v in (rcw or {}).items() if k != "t_como"}
    for c in constructores:
        if analizar(c)["base"] != "PyVRP-init":
            construir(c, I, 0, rcw=dict(rcw or {}, max_arranques=4, t_s=None, t_s100=None, fraccion=None))


def calentar_metodos(metodos, rcw=None, mejora=None):
    I = _calentamiento()
    if (rcw or {}).get("t_como"):
        construir(rcw["t_como"], I, 0)
    rcw = {k: v for k, v in (rcw or {}).items() if k != "t_como"}
    for m in metodos:
        a = analizar_metodo(m)
        if a["rival"] or a["mejora"] in ("PyVRP-ILS", "FILO2") or analizar(a["constructor"])["base"] == "PyVRP-init":
            if a["constructor"] and analizar(a["constructor"])["base"] != "PyVRP-init":   # sólo el constructor
                construir(a["constructor"], I, 0, rcw=dict(rcw or {}, max_arranques=4, fraccion=None))
            continue
        r = dict(rcw or {}, max_arranques=4, fraccion=0.05)
        for t in ((None, 0.6) if not necesita_tiempo(m) else (0.6,)):
            resolver(m, I, 0, tiempo=t, rcw=r, mejora=dict(mejora or {}, semillas_ronda=2))


# ----------------------------------------------------------------------------- fase constructiva
def _memoria_pico_gb():
    """Pico de memoria del proceso (GB) hasta ahora: peak_wset en Windows (psutil), ru_maxrss en Linux."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, "peak_wset"):
            return mi.peak_wset / 2 ** 30
    except ImportError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    except Exception:
        return np.nan


def _agotados_previos(prev, instancias, t_max):
    """Constructores que en la parte ya hecha superaron t_max o fallaron: {constructor: (índice de instancia, motivo)}."""
    res = {}
    if not len(prev):
        return res
    pos = {ni: i for i, ni in enumerate(instancias)}
    for f in prev.to_dict("records"):
        ni, c, est = f["Instancia"], f["Constructor"], str(f.get("Estado", "ok"))
        t = f.get("Tiempo (s)", np.nan)
        if ni not in pos:
            continue
        if est.startswith("error"):
            motivo = f"{est.split(':')[1].strip()} en {ni}"
        elif t_max is not None and est == "ok" and t > t_max:
            motivo = f"{t:.0f} s > t_max en {ni}"
        else:
            continue
        if c not in res or pos[ni] < res[c][0]:
            res[c] = (pos[ni], motivo)
    return res


def experimento_constructores(instancias, constructores, replicas=3, replicas_deterministas=1, rcw=None,
                              hilos=None, float32=None, nombre="constructores", salida="results",
                              reanudar=False, verbose=True, figura=True, t_max=None, liberar=False):
    """Cada constructor sobre cada instancia: los aleatorios (RCW, Rregret, PyVRP-init) `replicas` veces,
    los deterministas `replicas_deterministas` veces (para medir tiempos). rcw: parámetros del RCW
    (RCW_DEFECTO; aquí no hay presupuesto total, así que cuentan max_arranques, t_s y t_s100).
    t_max: segundos; si un constructor lo supera (o falla, p. ej. por memoria) en una instancia, se omite en las
    siguientes (ordénalas de menor a mayor). liberar: no guardar las instancias en caché (instancias enormes).
    Devuelve (df_ejecuciones, df_resumen)."""
    cfg.configurar(hilos=hilos, float32=float32)
    for c in constructores:
        analizar(c)
    conf = dict(tipo="constructores", instancias=instancias, constructores=constructores, replicas=replicas,
                replicas_deterministas=replicas_deterministas, rcw=dict(RCW_DEFECTO, **(rcw or {})),
                hilos=numba.get_num_threads(), float32=cfg.D_FLOAT32)
    conf.update(t_max=t_max, liberar=liberar)
    comprobar_instancias(instancias, cargar=not liberar)
    out = _Salida(salida, nombre, conf, reanudar)
    if verbose:
        print(f"[{nombre}] {numba.get_num_threads()} hilos | D {'float32' if cfg.D_FLOAT32 else 'float64'} | "
              f"RCW {conf['rcw']}", flush=True)
    calentar_constructores(constructores, rcw)
    filas, agotados = [], {}
    previos = _agotados_previos(out.leer("ejecuciones.csv"), instancias, t_max) if reanudar else {}
    for i_ni, ni in enumerate(instancias):
        for c, (i_c, motivo) in previos.items():       # al reanudar: lo que ya se omitía se sigue omitiendo
            if i_ni > i_c and c in constructores:
                agotados.setdefault(c, motivo)
        t_lec = time.perf_counter()
        if liberar:
            _INST.clear()
            import gc
            gc.collect()
        I = instancia(ni)
        t_lec = time.perf_counter() - t_lec
        n = len(I["demand"]) - 1
        bks = float(I["bks"]) if I.get("bks") is not None else np.nan
        lb = int(np.ceil(I["demand"][1:].sum() / I["capacity"]))
        if verbose:
            print(f"  {ni}: n = {n}, D {I['D'].dtype} {I['D'].nbytes / 2 ** 30:.2f} GB, lectura {t_lec:.1f} s, "
                  f"memoria pico {_memoria_pico_gb():.2f} GB", flush=True)
        for c in constructores:
            for rep in range(replicas if es_aleatorio(c) else replicas_deterministas):
                if (ni, c, rep) in out.hechas:
                    continue
                base_f = {"Instancia": ni, "n": n, "BKS": bks, "Cota rutas": lb, "Constructor": c, "rep": rep}
                if c in agotados:
                    f = dict(base_f, Estado=f"omitido ({agotados[c]})")
                    filas.append(f)
                    out.anadir("ejecuciones.csv", [f])
                    if verbose:
                        print(f"  {ni:<13} {c:<16} omitido: {agotados[c]}", flush=True)
                    continue
                try:
                    r = construir(c, I, rep, rcw=rcw_para(I, rcw) if c.startswith("RCW") else rcw)
                except (MemoryError, ValueError, RuntimeError) as e:
                    agotados[c] = f"{type(e).__name__} en {ni}"
                    f = dict(base_f, Estado=f"error: {type(e).__name__}: {str(e)[:120]}",
                             **{"Memoria pico (GB)": _memoria_pico_gb()})
                    filas.append(f)
                    out.anadir("ejecuciones.csv", [f])
                    if verbose:
                        print(f"  {ni:<13} {c:<16} ERROR {type(e).__name__}: {str(e)[:120]}", flush=True)
                    continue
                if t_max is not None and r["tiempo"] > t_max:
                    agotados[c] = f"{r['tiempo']:.0f} s > t_max en {ni}"
                (cc, sc), (cr, sr) = r["min_coste"], r["min_rutas"]
                f = {"Instancia": ni, "n": n, "BKS": bks, "Cota rutas": lb, "Rutas BKS": _rutas_bks(I),
                     "Constructor": c, "rep": rep, "Coste (mín. coste)": cc, "Rutas (mín. coste)": len(sc),
                     "Gap (mín. coste)": _gap(cc, bks), "Coste (mín. rutas)": cr, "Rutas (mín. rutas)": len(sr),
                     "Gap (mín. rutas)": _gap(cr, bks), "Tiempo (s)": r["tiempo"],
                     "Arranques RCW": r["info"].get("arranques", np.nan),
                     "Evaluaciones": r["info"].get("evaluaciones", np.nan), "Estado": "ok",
                     "Memoria pico (GB)": _memoria_pico_gb()}
                filas.append(f)
                out.anadir("ejecuciones.csv", [f])
                if verbose:
                    print(f"  {ni:<13} {c:<16} rep {rep} | gap {f['Gap (mín. coste)']:6.2f}% ({len(sc)} r) | "
                          f"mín. rutas {len(sr)} r {f['Gap (mín. rutas)']:6.2f}% | {r['tiempo']:8.3f} s"
                          + (f" | {int(f['Arranques RCW'])} arranques" if c.startswith("RCW") else ""), flush=True)
    df = pd.concat([out.leer("ejecuciones.csv"), pd.DataFrame(filas)]) if reanudar else pd.DataFrame(filas)
    df = df.drop_duplicates(subset=["Instancia", "Constructor", "rep"], keep="last").reset_index(drop=True)
    res = resumen_constructores(df)
    if out.dir:
        res.to_csv(out.ruta("resumen.csv"), index=False)
    if figura and len(df):
        fig = grafico_constructores(df)
        if out.dir:
            fig.savefig(out.ruta(os.path.join("figuras", f"{nombre.split('__')[0]}.png")), dpi=150)
    return df, res


def experimento_rcw_arranques(instancias, rcws=("RCW", "RCWg200"), referencias=("RACER", "RACERg30"),
                              max_arranques=1024, replicas=5, rcw=None, hilos=None, float32=None,
                              nombre="rcw_arranques", salida="results", verbose=True, figura=True, liberar=False):
    """¿Cuántos arranques de RCW merecen la pena? Cada variante de RCW se ejecuta con `max_arranques`
    arranques (oleadas de tantos como hilos) y se guarda el coste de cada arranque: la curva «mejor de
    los k primeros» frente a k y frente al tiempo estimado (tiempo · k / arranques) se compara con los
    constructores de `referencias` (gap y tiempo mediano de 3 ejecuciones). liberar: sin caché de instancias
    (XXL grandes). Los CSV se reescriben tras cada instancia. Devuelve (df_curvas, df_ref)."""
    cfg.configurar(hilos=hilos, float32=float32)
    comprobar_instancias(instancias, cargar=not liberar)
    p = dict(RCW_DEFECTO, **(rcw or {}))
    conf = dict(tipo="rcw_arranques", instancias=instancias, rcws=list(rcws), referencias=list(referencias),
                max_arranques=max_arranques, replicas=replicas, rcw=p, hilos=numba.get_num_threads(),
                float32=cfg.D_FLOAT32)
    out = _Salida(salida, nombre, conf, False)
    calentar_constructores(list(rcws) + list(referencias))
    from .cw import randomized_clarke_wright
    ks = sorted({1, max_arranques} | {2 ** e for e in range(int(np.log2(max_arranques)) + 1)})
    curvas, refs = [], []
    for ni in instancias:
        if liberar:
            _INST.clear()
            import gc
            gc.collect()
        I = instancia(ni)
        n = len(I["demand"]) - 1
        bks = float(I["bks"]) if I.get("bks") is not None else np.nan
        for c in referencias:
            ts = [construir(c, I, 0) for _ in range(3)]
            refs.append({"Instancia": ni, "n": n, "Constructor": c, "Gap (%)": _gap(ts[0]["min_coste"][0], bks),
                         "Rutas": len(ts[0]["min_coste"][1]), "Tiempo (s)": float(np.median([t["tiempo"] for t in ts]))})
        for v in rcws:
            k = analizar(v)["k"]
            for rep in range(replicas):
                _, inf = randomized_clarke_wright(
                    I["D"], I["demand"], I["capacity"], seed=int(p["semilla"]) + rep, n_starts=max_arranques,
                    beta=p["beta"], lam=tuple(p["lam"]), mu=tuple(p["mu"]), nu=tuple(p["nu"]), granular_k=k,
                    return_info=True)
                c = np.minimum.accumulate(np.array(inf["costs"]))
                for kk in ks:
                    curvas.append({"Instancia": ni, "n": n, "RCW": v, "rep": rep, "Arranques": kk,
                                   "Gap mejor (%)": _gap(c[kk - 1], bks),
                                   "Tiempo estimado (s)": inf["tiempo"] * kk / len(c)})
                if verbose:
                    print(f"  {ni:<13} {v:<9} rep {rep} | 1: {_gap(c[0], bks):5.2f}%  16: {_gap(c[min(15, len(c)-1)], bks):5.2f}%  "
                          f"64: {_gap(c[min(63, len(c)-1)], bks):5.2f}%  {len(c)}: {_gap(c[-1], bks):5.2f}% | "
                          f"{inf['tiempo']:.2f} s", flush=True)
        if verbose:
            print("  " + " | ".join(f"{r['Constructor']} {r['Gap (%)']:.2f}% {r['Tiempo (s)']:.3f} s"
                                    for r in refs if r["Instancia"] == ni), flush=True)
        if out.dir:                                # guardado parcial: una interrupción no pierde lo hecho
            pd.DataFrame(curvas).to_csv(out.ruta("curvas.csv"), index=False)
            pd.DataFrame(refs).to_csv(out.ruta("referencias.csv"), index=False)
    dc, dr = pd.DataFrame(curvas), pd.DataFrame(refs)
    if out.dir:
        dc.to_csv(out.ruta("curvas.csv"), index=False)
        dr.to_csv(out.ruta("referencias.csv"), index=False)
    if figura and len(dc):
        fig = grafico_rcw_arranques(dc, dr)
        if out.dir:
            fig.savefig(out.ruta(os.path.join("figuras", f"{nombre.split('__')[0]}.png")), dpi=150)
    return dc, dr


def grafico_rcw_arranques(dc, dr):
    """Por instancia: gap medio del mejor de los k primeros arranques frente al tiempo (log), y las
    referencias (RACER...) como puntos (tiempo, gap)."""
    plt = _estilo()
    insts = list(dict.fromkeys(dc["Instancia"]))
    fig, axs = plt.subplots(1, len(insts), figsize=(3.2 * len(insts), 3.2), constrained_layout=True, squeeze=False)
    for ax, inst in zip(axs[0], insts):
        g = dc[dc["Instancia"] == inst].groupby(["RCW", "Arranques"], sort=False).mean(numeric_only=True).reset_index()
        for k, v in enumerate(dict.fromkeys(g["RCW"])):
            h = g[g["RCW"] == v]
            ax.plot(h["Tiempo estimado (s)"], h["Gap mejor (%)"], marker=MARCAS[k], color=PALETA[k], lw=2, ms=4,
                    label=v)
            for _, r in h.iterrows():
                if r["Arranques"] in (16, 64, 256):
                    ax.annotate(int(r["Arranques"]), (r["Tiempo estimado (s)"], r["Gap mejor (%)"]), fontsize=6,
                                xytext=(2, 3), textcoords="offset points", color=PALETA[k])
        for k, (_, r) in enumerate(dr[dr["Instancia"] == inst].iterrows()):
            ax.plot(r["Tiempo (s)"], r["Gap (%)"], "D", color=PALETA[4 + k], ms=7, label=r["Constructor"],
                    markeredgecolor=_SURF)
        ax.set_xscale("log")
        ax.grid(True, color=_GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(inst, loc="left", fontsize=9)
        ax.set_xlabel("segundos")
    axs[0][0].set_ylabel("gap del mejor arranque (%)")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=max(1, min(len(l), 2 * len(insts), 5)), frameon=False)
    return fig


def resumen_constructores(df):
    if "Estado" in df:
        df = df[df["Estado"].fillna("ok") == "ok"]
    g = df.groupby(["Instancia", "Constructor"], sort=False)
    return g.agg(**{"Réplicas": ("rep", "count"), "Gap medio (%)": ("Gap (mín. coste)", "mean"),
                    "Gap mejor (%)": ("Gap (mín. coste)", "min"), "Rutas": ("Rutas (mín. coste)", "mean"),
                    "Mín. rutas": ("Rutas (mín. rutas)", "mean"), "Gap mín. rutas (%)": ("Gap (mín. rutas)", "mean"),
                    "Cota rutas": ("Cota rutas", "first"), "Tiempo mediano (s)": ("Tiempo (s)", "median"),
                    "Arranques RCW": ("Arranques RCW", "mean")}).reset_index()


def pivote(df, valor, columnas="Constructor", media=True):
    """Instancias × métodos de `valor` (media de réplicas), con fila de media si media=True."""
    p = df.pivot_table(index="Instancia", columns=columnas, values=valor, aggfunc="mean", sort=False)
    p = p.reindex(index=list(dict.fromkeys(df["Instancia"])), columns=list(dict.fromkeys(df[columnas])))
    return pd.concat([p, p.mean().to_frame("Media").T]) if media else p


# ----------------------------------------------------------------------------- construcción + mejora
def experimento_completo(instancias, metodos, replicas=3, tiempo_s=None, s_100=2.0, objetivo="coste",
                         rcw=None, mejora=None, hilos=None, float32=None, procesos_pyvrp=None, graficar=None,
                         puntos=10, escala="log", estadistico="media", nombre="completo", salida="results",
                         reanudar=False, verbose=True, max_semillas=None, liberar=False):
    """Métodos (constructor[+mejora] o rivales PyVRP) × instancias × réplicas con presupuesto total
    min(tiempo_s, s_100·n/100). graficar: métodos que salen en las curvas (None = todos).
    liberar: sin caché de instancias (XXL grandes). Devuelve (df_ejecuciones, df_trazas)."""
    cfg.configurar(hilos=hilos, float32=float32)
    metodos = [analizar_metodo(m)["nombre"] for m in metodos]
    mejora = dict(MEJORA_DEFECTO, **(mejora or {}))
    if procesos_pyvrp is not None:
        mejora["procesos_pyvrp"] = procesos_pyvrp
    conf = dict(tipo="completo", instancias=instancias, metodos=metodos, replicas=replicas, tiempo_s=tiempo_s,
                s_100=s_100, objetivo=objetivo, rcw=dict(RCW_DEFECTO, **(rcw or {})), mejora=mejora,
                hilos=numba.get_num_threads(), float32=cfg.D_FLOAT32, semillas_ronda=
                semillas_por_ronda(mejora["semillas_ronda"]), max_semillas=max_semillas)
    comprobar_instancias(instancias, cargar=not liberar)
    out = _Salida(salida, nombre, conf, reanudar)
    if verbose:
        print(f"[{nombre}] {numba.get_num_threads()} hilos | D {'float32' if cfg.D_FLOAT32 else 'float64'} | "
              f"presupuesto {tiempo_s} s / {s_100} s por 100 clientes | objetivo {objetivo} | "
              f"{conf['semillas_ronda']} semillas por ronda", flush=True)
    calentar_metodos(metodos, rcw, mejora)
    filas, trazas = [], []
    for ni in instancias:
        if all((ni, m, rep) in out.hechas for rep in range(replicas) for m in metodos if rep == 0 or not es_determinista(m)):
            continue                               # terminada en una sesión anterior (--reanudar): ni se carga
        if liberar:
            _INST.clear()
            import gc
            gc.collect()
        I = instancia(ni)
        n = len(I["demand"]) - 1
        T = limite_tiempo(n, tiempo_s, s_100)
        bks = float(I["bks"]) if I.get("bks") is not None else np.nan
        _preparar_pyvrp(I, metodos, mejora)
        for rep in range(replicas):                # réplica por fuera: la deriva de la máquina se reparte
            for m in metodos:
                if rep > 0 and es_determinista(m):
                    continue
                if (ni, m, rep) in out.hechas:
                    continue
                r = resolver(m, I, rep, tiempo=T, objetivo=objetivo,
                             rcw=rcw_para(I, rcw) if m.startswith("RCW") else rcw, mejora=mejora,
                             max_semillas=max_semillas)
                (cc, sc), (cr, sr) = r["min_coste"], r["min_rutas"]
                inf = r.get("info", {})
                f = {"Instancia": ni, "n": n, "BKS": bks, "Método": m, "rep": rep,
                     "Coste (mín. coste)": cc, "Rutas (mín. coste)": len(sc), "Gap (mín. coste)": _gap(cc, bks),
                     "Coste (mín. rutas)": cr, "Rutas (mín. rutas)": len(sr), "Gap (mín. rutas)": _gap(cr, bks),
                     "Tiempo (s)": r["tiempo"], "Límite (s)": T, "Tiempo constructor (s)": r["tiempo_constructor"],
                     "Gap constructor": _gap(inf.get("coste_constructor", np.nan), bks),
                     "Arranques RCW": (inf.get("constructor") or {}).get("arranques", np.nan),
                     "Rondas EP": inf.get("rondas", np.nan),
                     "Iteraciones ILS": (inf.get("ils") or {}).get("iteraciones", np.nan)}
                tz = [{"Instancia": ni, "n": n, "Método": m, "rep": rep, "t (s)": x["t"],
                       "Gap (mín. coste)": _gap(x["coste"], bks), "Gap (mín. rutas)": _gap(x["coste_min_rutas"], bks),
                       "Rutas (mín. rutas)": x["min_rutas"]} for x in r["traza"]]
                filas.append(f)
                trazas += tz
                out.anadir("ejecuciones.csv", [f])
                out.anadir("trazas.csv", tz)
                if inf.get("costes"):              # PyVRP y FILO2: coste de cada proceso, no sólo el mejor
                    out.anadir("procesos.csv", [{"Instancia": ni, "Método": m, "rep": rep, "semilla": s, "Coste": x,
                                                 "Rutas": k, "Gap": _gap(x, bks)} for s, x, k in inf["costes"]])
                if verbose:
                    extra = "" if np.isnan(f["Arranques RCW"]) else f" | RCW {int(f['Arranques RCW'])} arr."
                    if not np.isnan(f["Iteraciones ILS"]):
                        extra += f" | ILS {int(f['Iteraciones ILS'])} it."
                    print(f"  {ni:<13} {m:<26} rep {rep} | mín. coste {f['Gap (mín. coste)']:6.2f}% ({len(sc)} r) | "
                          f"mín. rutas {f['Gap (mín. rutas)']:6.2f}% ({len(sr)} r) | {r['tiempo']:7.2f} s"
                          f"{'' if T is None else f' (límite {T:.1f})'}{extra}", flush=True)
    if reanudar:
        df = pd.concat([out.leer("ejecuciones.csv"), pd.DataFrame(filas)])
        dt = pd.concat([out.leer("trazas.csv"), pd.DataFrame(trazas)])
    else:
        df, dt = pd.DataFrame(filas), pd.DataFrame(trazas)
    df = df.drop_duplicates(subset=["Instancia", "Método", "rep"], keep="last").reset_index(drop=True)
    if len(dt):
        dt = dt.drop_duplicates().reset_index(drop=True)
    if out.dir and len(df):
        tabla_comparativa(df, objetivo).to_csv(out.ruta("resumen.csv"), index=False)
    if len(dt):
        sel = [analizar_metodo(m)["nombre"] for m in (graficar or metodos)]
        fig = curvas_evolucion(dt, sel, list(dict.fromkeys(dt["Instancia"])), puntos, escala, estadistico,
                               "rutas" if objetivo == "rutas" else "coste",
                               eje="s" if tiempo_s is not None else "s/100")
        if out.dir:
            fig.savefig(out.ruta(os.path.join("figuras", f"{nombre.split('__')[0]}_evolucion.png")), dpi=150)
    return df, dt


def _preparar_pyvrp(I, metodos, mejora):
    """Pools de PyVRP creados y la instancia precargada antes de medir (rivales y arranque en caliente)."""
    versiones = set()
    for m in metodos:
        a = analizar_metodo(m)
        if a["nombre"] == "FILO2":
            continue
        if a["rival"]:
            versiones.add(mejora["version_hgs"] if a["nombre"] == "PyVRP-HGS" else None)
        elif a["mejora"] == "PyVRP-ILS":
            versiones.add(None)
    if versiones:
        from .pyvrp_puente import preparar
        for v in versiones:
            preparar(I, v, mejora["procesos_pyvrp"])


def tabla_comparativa(df, objetivo="coste"):
    """Instancia × método: gap medio, mejor y desviación de la solución del objetivo; rutas y tiempos."""
    filas = []
    for (inst, m), g in df.groupby(["Instancia", "Método"], sort=False):
        sfx = " (mín. rutas)" if objetivo == "rutas" else " (mín. coste)"
        filas.append({"Instancia": inst, "Método": m, "Réplicas": len(g),
                      "Gap medio (%)": g["Gap" + sfx].mean(), "Gap mejor (%)": g["Gap" + sfx].min(),
                      "Desv. (%)": g["Gap" + sfx].std() if len(g) > 1 else np.nan,
                      "Rutas": g["Rutas" + sfx].mean(), "Coste mejor": g["Coste" + sfx].min(),
                      "Tiempo medio (s)": g["Tiempo (s)"].mean(),
                      "Constructor (s)": g["Tiempo constructor (s)"].mean(),
                      "Gap constructor (%)": g["Gap constructor"].mean(),
                      "Iter. ILS": g["Iteraciones ILS"].mean()})
    return pd.DataFrame(filas)


def comparar_pares(df, a, b, col="Gap (mín. coste)"):
    """Diferencia media de gap (a − b) por instancia (réplicas emparejadas por rep) y nº de victorias.
    Con scipy, p-valor de Wilcoxon sobre todas las parejas."""
    filas, dif = [], []
    for inst, g in df.groupby("Instancia", sort=False):
        x = g[g["Método"] == a].set_index("rep")[col]
        y = g[g["Método"] == b].set_index("rep")[col]
        if len(y) == 1 and len(x) > 1:             # b determinista: se compara con su único valor
            y = pd.Series(y.iloc[0], index=x.index)
        k = x.index.intersection(y.index)
        if not len(k):
            continue
        d = (x[k] - y[k]).to_numpy()
        dif += list(d)
        filas.append({"Instancia": inst, f"{a} − {b} (puntos)": d.mean(), f"gana {a}": int((d < -1e-9).sum()),
                      f"gana {b}": int((d > 1e-9).sum()), "empates": int((abs(d) <= 1e-9).sum())})
    t = pd.DataFrame(filas)
    p = np.nan
    try:
        from scipy.stats import wilcoxon
        if len(dif) >= 6 and np.any(np.abs(dif) > 1e-9):
            p = float(wilcoxon(dif).pvalue)
    except ImportError:
        pass
    return t, p


# ----------------------------------------------------------------------------- gráficos
PALETA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
          "#00a3b4", "#7a5c2e", "#b5179e", "#5f6b7a"]
MARCAS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
_INK2, _GRID, _SURF = "#52514e", "#e4e3df", "#fcfcfb"


def _estilo():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": _INK2, "xtick.color": _INK2, "ytick.color": _INK2,
                         "figure.facecolor": _SURF, "axes.facecolor": _SURF})
    return plt


def curvas_evolucion(df_trazas, metodos, instancias, puntos=10, escala="log", estadistico="media",
                     objetivo="coste", eje="s/100", t_max=None):
    """Gap (media o mejor de las réplicas) frente al tiempo a partir de las trazas anytime: en cada instante,
    la mejor solución encontrada hasta entonces. Sólo instantes en los que todas las réplicas tienen
    solución. Los métodos deterministas sin evolución salen como línea discontinua. Devuelve la figura."""
    import matplotlib.ticker
    plt = _estilo()
    col = "Gap (mín. coste)" if objetivo == "coste" else "Gap (mín. rutas)"
    fig, axs = plt.subplots(1, len(instancias), figsize=(3.2 * len(instancias), 3.2), constrained_layout=True,
                            squeeze=False)
    for ax, inst in zip(axs[0], instancias):
        g = df_trazas[df_trazas["Instancia"] == inst]
        if g.empty:
            continue
        esc = (g["n"].iloc[0] / 100) if eje == "s/100" else 1.0
        T = (t_max if t_max is not None else g["t (s)"].max()) / esc
        rejilla = (np.geomspace(T / 50, T, puntos) if escala == "log" else np.linspace(T / puntos, T, puntos))
        for k, m in enumerate(metodos):
            h = g[g["Método"] == m]
            if h.empty:
                continue
            color, marca = PALETA[k % len(PALETA)], MARCAS[k % len(MARCAS)]
            reps = [x.sort_values("t (s)") for _, x in h.groupby("rep")]
            if es_determinista(m):
                ax.axhline(np.nanmin(reps[0][col]), color=color, lw=1.2, ls=(0, (4, 3)), label=m)
                continue
            ys = []
            for x in rejilla:
                v = [r[r["t (s)"] / esc <= x * (1 + 1e-9)][col].min() for r in reps]
                v = [np.nan if pd.isna(a) else a for a in v]
                ys.append(np.nan if any(np.isnan(v)) else (np.mean(v) if estadistico == "media" else np.min(v)))
            ax.plot(rejilla, ys, color=color, marker=marca, lw=2, ms=5, markeredgecolor=_SURF, markeredgewidth=1,
                    drawstyle="steps-post", label=m, ls="--" if m.startswith("PyVRP") else "-")
        if escala == "log":
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.3g}"))
        ax.grid(True, color=_GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(inst, loc="left", fontsize=9)
        ax.set_xlabel("segundos por 100 clientes" if eje == "s/100" else "segundos")
    axs[0][0].set_ylabel(f"gap a la BKS, {'mínimo coste' if objetivo == 'coste' else 'mínimas rutas'} (%)")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=max(1, min(len(l), 4, int(1.6 * len(instancias)))),
               frameon=False)
    return fig


def grafico_constructores(df):
    """Por instancia: gap medio (barras) y tiempo mediano (puntos, eje log a la derecha) de cada constructor."""
    plt = _estilo()
    insts = list(dict.fromkeys(df["Instancia"]))
    cons = list(dict.fromkeys(df["Constructor"]))
    fig, axs = plt.subplots(1, len(insts), figsize=(max(3.2, 0.45 * len(cons) + 1.2) * len(insts), 3.4),
                            constrained_layout=True, squeeze=False)
    for ax, inst in zip(axs[0], insts):
        g = df[df["Instancia"] == inst].groupby("Constructor", sort=False)
        gap = g["Gap (mín. coste)"].mean().reindex(cons)
        tm = g["Tiempo (s)"].median().reindex(cons)
        x = np.arange(len(cons))
        ax.bar(x, gap.values, color=[PALETA[k % len(PALETA)] for k in range(len(cons))], width=0.7)
        ax.set_xticks(x, cons, rotation=60, ha="right", fontsize=7)
        ax.set_title(inst, loc="left", fontsize=9)
        ax.grid(True, axis="y", color=_GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax2 = ax.twinx()
        ax2.plot(x, tm.values, "o", color=_INK2, ms=4)
        ax2.set_yscale("log")
        for sp in ("top",):
            ax.spines[sp].set_visible(False)
            ax2.spines[sp].set_visible(False)
    axs[0][0].set_ylabel("gap medio a la BKS (%)")
    ax2.set_ylabel("tiempo mediano (s, puntos)")
    return fig
