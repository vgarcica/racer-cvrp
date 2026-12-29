# -*- coding: utf-8 -*-
"""Ejecuta un experimento definido en un JSON de configs/ (o varios, en orden).

    python scripts/experimento.py configs/constructores_X.json
    python scripts/experimento.py configs/pyvrp_X_2.json --reanudar --hilos 16
    python scripts/experimento.py configs/*_X.json --prueba       # ejecución mínima para comprobar

Claves del JSON: "tipo" = "constructores" | "completo" | "rcw_arranques" | "verypy", "nombre", y los parámetros de
racer.banco.experimento_constructores / experimento_completo / experimento_rcw_arranques (instancias, constructores o metodos,
replicas, tiempo_s, s_100, objetivo, rcw, mejora, hilos, float32, procesos_pyvrp, graficar, ...) o, para "verypy", de
experiments/baselines_verypy.py. "hilos_fijos": n obliga a usar n hilos aunque se pase --hilos (medidas con un solo hilo).
Resultados en <salida>/<nombre>/ (CSV, resumen, meta.json, figuras/*.png).
"""
import argparse
import glob
import json
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "src"))          # sin necesidad de pip install


def main():
    for flujo in (sys.stdout, sys.stderr):      # consola/redirección de Windows (cp1252): no romper por un carácter
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="ficheros JSON (admite comodines)")
    ap.add_argument("--salida", default=os.path.join(AQUI, "..", "results"), help="carpeta de resultados")
    ap.add_argument("--data-dir", default=None, help="carpeta de instancias (por defecto $RACER_DATA o ../instances)")
    ap.add_argument("--hilos", type=int, help="hilos numba (sustituye al del JSON; 0 = todos)")
    ap.add_argument("--float64", action="store_true", help="D en float64 (sustituye al del JSON)")
    ap.add_argument("--reanudar", action="store_true", help="continuar una campaña interrumpida")
    ap.add_argument("--prueba", action="store_true",
                    help="comprobación rápida: 1 instancia pequeña, 1 réplica, 0,2 s/100, sin PyVRP-HGS")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import racer as R
    from racer import banco
    R.configurar(data_dir=a.data_dir or os.environ.get("RACER_DATA", os.path.join(AQUI, "..", "instances")))
    ficheros = [f for patron in a.configs for f in sorted(glob.glob(patron))]
    if not ficheros:
        sys.exit(f"No hay configuraciones: {a.configs}")
    _no_suspender()
    for f in ficheros:
        with open(f, encoding="utf-8") as fh:
            c = json.load(fh)
        c = {k: v for k, v in c.items() if not k.startswith("_")}       # "_comentario", etc.
        tipo = c.pop("tipo")
        c.setdefault("nombre", os.path.splitext(os.path.basename(f))[0])
        fijos = c.pop("hilos_fijos", None)
        if a.hilos is not None:
            c["hilos"] = a.hilos
        if fijos is not None:                       # manda sobre --hilos: el panel del servidor siempre lo pasa
            if a.hilos not in (None, fijos):
                print(f"{c['nombre']}: se ignora --hilos {a.hilos}; este experimento se mide con {fijos}.", flush=True)
            c["hilos"] = fijos
        if a.float64:
            c["float32"] = False
        if a.prueba:
            c["nombre"] += "_prueba"
            c["instancias"] = ["X-n101-k25"]
            c["replicas"] = 1
            if tipo == "rcw_arranques":
                c["max_arranques"] = 64
            if tipo == "completo":
                c.update(s_100=0.2, tiempo_s=None)
                c["metodos"] = [m for m in c["metodos"] if m != "PyVRP-HGS"]
            if tipo == "verypy":
                c["limite"], c["limites"] = 30, {}
        print(f"\n=== {f} -> {c['nombre']} ({tipo})", flush=True)
        t0 = time.time()
        try:
            _ejecutar(banco, tipo, c, a, f)
        except KeyboardInterrupt:
            print(f"=== {c['nombre']}: interrumpido (Ctrl+C o suspensión). Relanzar con --reanudar.", flush=True)
            raise
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"=== {c['nombre']}: ERROR; se sigue con la siguiente configuración (relanzar con --reanudar).",
                  flush=True)
            continue
        print(f"=== {c['nombre']}: {time.time() - t0:.0f} s -> {os.path.join(a.salida, c['nombre'])}", flush=True)
    try:
        from racer import pyvrp_puente
        pyvrp_puente.cerrar()
    except Exception:
        pass


def _no_suspender():
    """Windows: pide al sistema que no suspenda por inactividad mientras dure este proceso (la pantalla sí se apaga).
    No evita la suspensión al cerrar la tapa, al pulsar el botón o al agotarse la batería."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        f = ctypes.windll.kernel32.SetThreadExecutionState
        f.argtypes, f.restype = [ctypes.c_uint32], ctypes.c_uint32
        ok = f(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("Suspensión por inactividad: " + ("bloqueada mientras dure la campaña." if ok else
              "NO se ha podido bloquear; revisa la configuración de energía."), flush=True)
    except Exception as e:
        print(f"Suspensión por inactividad: no se ha podido bloquear ({e}).", flush=True)


def _ejecutar(banco, tipo, c, a, f):
    if tipo == "constructores":
        df, res = banco.experimento_constructores(salida=a.salida, reanudar=a.reanudar, **c)
        print(banco.pivote(df, "Gap (mín. coste)").round(2).to_string())
        print(banco.pivote(df, "Tiempo (s)", media=False).round(3).to_string())
    elif tipo == "rcw_arranques":
        dc, dr = banco.experimento_rcw_arranques(salida=a.salida, **{k: v for k, v in c.items()})
        print(dc.groupby(["Instancia", "RCW", "Arranques"])["Gap mejor (%)"].mean().unstack().round(2).to_string())
    elif tipo == "completo":
        df, dt = banco.experimento_completo(salida=a.salida, reanudar=a.reanudar, **c)
        print(banco.pivote(df, "Gap (mín. coste)", "Método").round(2).to_string())
    elif tipo == "verypy":
        sys.path.insert(0, os.path.join(AQUI, "..", "experiments"))
        from baselines_verypy import experimento_verypy
        res = experimento_verypy(salida=a.salida, reanudar=a.reanudar, **c)
        print(res.round(2).to_string())
    else:
        raise ValueError(f"{f}: tipo desconocido {tipo!r}")


if __name__ == "__main__":
    main()
