# -*- coding: utf-8 -*-
"""Deja las carpetas de resultados con el nombre corto del experimento.

    python scripts/ordenar_resultados.py [results] [--hacer]

El panel del servidor guarda cada campaña como «<nombre>__<fecha>__<máquina>». La fecha y la máquina ya están en
meta.json y maquina.json, así que aquí la carpeta pasa a llamarse «<nombre>», y sus figuras también. Quita además los
ficheros internos del panel (.lab_*). Si ya hay una carpeta con ese nombre no la toca: usa «<nombre>_r2», «_r3»... y avisa.
Sin --hacer sólo enseña lo que haría."""
import argparse
import os

PROPIOS_DEL_PANEL = (".lab_config.json", ".lab_exit_code", ".lab_pid")


def corto(nombre):
    return nombre.split("__")[0]


def limpiar(carpeta, hacer=True):
    """Acorta los nombres de las figuras y borra los ficheros internos del panel. Devuelve lo que ha cambiado."""
    cambios = []
    figs = os.path.join(carpeta, "figuras")
    for f in sorted(os.listdir(figs)) if os.path.isdir(figs) else []:
        if "__" in f:
            base, ext = os.path.splitext(f)
            nuevo = corto(f) + ("_evolucion" if base.endswith("_evolucion") else "") + ext
            cambios.append(f"figuras/{f} -> figuras/{nuevo}")
            if hacer:
                os.replace(os.path.join(figs, f), os.path.join(figs, nuevo))
    for f in PROPIOS_DEL_PANEL:
        p = os.path.join(carpeta, f)
        if os.path.exists(p):
            cambios.append(f"fuera {f}")
            if hacer:
                os.remove(p)
    return cambios


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("resultados", nargs="?", default="results")
    ap.add_argument("--hacer", action="store_true", help="aplicar los cambios")
    a = ap.parse_args()
    ocupados = set(os.listdir(a.resultados))
    n = 0
    for d in sorted(ocupados):
        ruta = os.path.join(a.resultados, d)
        if not os.path.isdir(ruta) or "__" not in d:
            continue
        nuevo, k = corto(d), 1
        while nuevo in ocupados:
            k += 1
            nuevo = f"{corto(d)}_r{k}"
        ocupados.add(nuevo)
        print(f"{d}\n  -> {nuevo}" + ("   (OJO: ya había una carpeta con el nombre corto)" if k > 1 else ""))
        for c in limpiar(ruta, a.hacer):
            print("     " + c)
        if a.hacer:
            os.rename(ruta, os.path.join(a.resultados, nuevo))
        n += 1
    print(f"{n} carpetas" + ("" if a.hacer or not n else ". Para aplicarlo: python scripts/ordenar_resultados.py --hacer"))


if __name__ == "__main__":
    main()
