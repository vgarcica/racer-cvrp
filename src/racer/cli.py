# -*- coding: utf-8 -*-
"""Línea de órdenes: racer {info,fetch,solve}. Los experimentos van por scripts/experimento.py."""
import argparse
import json
import sys


def main(argv=None):
    from . import __version__
    ap = argparse.ArgumentParser(prog="racer", description=f"RACER + EP + VND + ILS para el CVRP (v{__version__})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="versiones, hardware y configuración")
    p = sub.add_parser("fetch", help="descargar/comprobar instancias (X y XXL del espejo de PyVRP)")
    p.add_argument("instancias", nargs="+")
    p = sub.add_parser("solve", help="resolver una instancia con un método constructor[+mejora]")
    p.add_argument("instancia")
    p.add_argument("--metodo", default="RACER+EP-ILS-RVNDi",
                   help="p. ej. RACER, RCWg200, RACER+EP-ILS-RVNDi, CW+ILS-VNDi, PyVRP-ILS")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--tiempo", type=float, help="presupuesto total en segundos (construcción incluida)")
    g.add_argument("--s100", type=float, help="presupuesto en segundos por cada 100 clientes")
    p.add_argument("--objetivo", choices=("coste", "rutas", "ambos"), default="coste")
    p.add_argument("--rep", type=int, default=0, help="réplica (semillas)")
    p.add_argument("--rcw", type=json.loads, default=None, help='parámetros del RCW en JSON, p. ej. \'{"max_arranques": 32}\'')
    p.add_argument("--sol", help="guardar la solución de mínimo coste en formato CVRPLIB .sol")
    for q in sub.choices.values():
        q.add_argument("--data-dir", help="carpeta de instancias (por defecto $RACER_DATA o ./instances)")
        q.add_argument("--hilos", type=int, help="hilos numba (por defecto todos)")
        q.add_argument("--float64", action="store_true", help="D siempre en float64 (por defecto float32 si es exacto)")
    a = ap.parse_args(argv)
    from .config import configurar
    configurar(hilos=a.hilos, float32=False if a.float64 else None, data_dir=a.data_dir)
    if a.cmd == "info":
        from .banco import entorno
        print(json.dumps(entorno(), indent=2, ensure_ascii=False, default=str))
    elif a.cmd == "fetch":
        from .instances import get_instance
        for nm in a.instancias:
            I = get_instance(nm)
            print(f"{nm}: n={len(I['demand']) - 1}, Q={I['capacity']}, BKS={I['bks']}, D {I['D'].dtype}")
    else:
        from .instances import get_instance
        from .resolver import resolver
        from .banco import calentar_metodos, limite_tiempo
        I = get_instance(a.instancia)
        n = len(I["demand"]) - 1
        T = limite_tiempo(n, a.tiempo, a.s100)
        calentar_metodos([a.metodo], a.rcw)
        r = resolver(a.metodo, I, a.rep, tiempo=T, objetivo=a.objetivo, rcw=a.rcw)
        b = I.get("bks")
        for clave, txt in (("min_coste", "mínimo coste"), ("min_rutas", "mínimas rutas")):
            c, s = r[clave]
            gap = f" | gap {100 * (c / b - 1):.2f}%" if b else ""
            print(f"{I['name']} | {a.metodo} | {txt}: coste {c:,.0f} | {len(s)} rutas{gap} | {r['tiempo']:.2f} s "
                  f"(constructor {r['tiempo_constructor']:.2f} s)")
        if a.sol:
            c, s = r["min_coste"]
            with open(a.sol, "w") as fh:
                for k, rt in enumerate(s, 1):
                    fh.write(f"Route #{k}: {' '.join(str(v) for v in rt[1:-1])}\n")
                fh.write(f"Cost {c:.0f}\n")


if __name__ == "__main__":
    sys.exit(main())
