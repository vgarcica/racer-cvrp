"""Genera notebooks/RACER_banco.ipynb (el notebook importa el paquete de ../src: mismo código que los scripts).

    python notebooks/build_notebook.py
"""
import os
import nbformat

AQUI = os.path.dirname(os.path.abspath(__file__))
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

intro = """# RACER · EP · VND · ILS — banco de pruebas del CVRP

Notebook interactivo del paquete **`racer`** (carpeta `../src`). Usa **el mismo código** que los scripts de consola (`scripts/experimento.py` + `configs/*.json`): los resultados son comparables y se guardan igual en `../results/<experimento>/` (CSV, resumen, `meta.json` y `figuras/*.png`).

**Fases**
1. **Construcción**: CW, RCW (CW paramétrico + selección sesgada, multiarranque en hilos), RAC (absorción de rutas exhaustiva), RAC-control (mismo código sin pereza), **RACER** (absorción con re-evaluación selectiva, idéntica a RAC), variantes granulares (`gK`) y regret (`[r2]`, `[Rr2]`), y referencias CI, SWEEP-CI, REGRET2 y el constructor de PyVRP.
2. **Mejora**: VND (12 operadores, SWAP\\*), EP (bolsa de expulsión: reduce rutas) con VND/VNDi por nivel, fase 2 (rondas completas, enfocada o **ILS‑1**: ruina SISR + recreación + VNDi con recocido, cadenas en paralelo).
3. **Rivales**: PyVRP‑ILS (versión instalada, ≥ 0.13) y PyVRP‑HGS (0.12.2), y arranque en caliente de PyVRP‑ILS desde nuestros constructores.

**Celdas**: 1 configuración global · 2 experimento de **constructores** · 3 experimento **completo** (construcción + mejora, con curvas de evolución) · 4 **comparación por pares** · 5 cargar y dibujar resultados de una campaña de consola · 6 **comprobación con el artículo 1** (el código actual reproduce los resultados deterministas guardados). Hay que ejecutar la 1; las demás son independientes.

**Artículo**: la granularidad elegida es **K = 50** (`RACERg50`); hasta 1000 clientes se usa `RACER` con el recorrido completo. Qué experimento de `configs/` da cada tabla está en el README; las tablas se recalculan con `python scripts/tablas_articulo1.py`."""

cfg = """# ------------------------------------------------------------------ CONFIGURACIÓN GLOBAL
import os, sys
RAIZ = os.path.abspath("..")                    # carpeta del paquete (contiene src/, configs/, results/)
sys.path.insert(0, os.path.join(RAIZ, "src"))   # sin pip install (o: pip install -e ..)

HILOS = 0                   # hilos numba: 0 = todos los procesadores lógicos; o un número (1 = monohilo)
FLOAT32 = True              # True: D en float32 cuando es exacto (distancias enteras < 2**24): mitad de memoria,
                            # mismos resultados; False: siempre float64. Afecta a las instancias leídas después.
DATA_DIR = os.path.join(RAIZ, "instances")      # .vrp/.sol de X, XL y XXL (incluidas); sintéticas S-*: se generan
SALIDA = os.path.join(RAIZ, "results")          # resultados: SALIDA/<experimento>/...
# -----------------------------------------------------------------------------------------------------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import racer as R
from racer import banco
conf = R.configurar(hilos=HILOS, float32=FLOAT32, data_dir=DATA_DIR)
print(f"racer {R.__version__} | {conf['hilos']} hilos numba (máx. {conf['hilos_max']}) | "
      f"D {'float32' if conf['float32'] else 'float64'} | instancias en {conf['data_dir']}")"""

md_cons = """## 1. Experimento de constructores (sólo la fase constructiva)

| Nombre | Qué es |
|---|---|
| `CW` | Clarke & Wright (versión paralela, fusiones en numba). Determinista. |
| `RCW`, `RCWg200` | **RCW**: arranque 0 = CW; el resto, ahorros paramétricos s = d0i + d0j − λ·dij + μ·\\|d0i − d0j\\| + ν·(qi+qj)/q̄ (Altinel & Öncan 2005) con (λ, μ, ν) al azar y selección sesgada de la lista (Juan et al. 2010). Arranques en oleadas de tantos como hilos, hasta `max_arranques` y/o el límite de tiempo (`t_s`, `t_s100`, `fraccion` del presupuesto total o `t_como` = el tiempo de otro constructor en esa instancia). `gK`: lista de ahorros con los pares de los K vecinos (imprescindible en n ≥ 3000). |
| `RAC`, `RACg30` | Absorción de rutas **exhaustiva** (referencia): en cada iteración evalúa todas las rutas. |
| `RAC-control` | El código de RACER recalculando todos los candidatos (sin pereza): mide la ganancia de la re-evaluación selectiva. |
| `RACER`, `RACERg50` | **RACER**: misma trayectoria que RAC, re-evaluando sólo los candidatos afectados. `gK` = reinserción granular (K vecinos; el artículo usa K = 50). Devuelve la solución de mínimo coste de la trayectoria y la final (mínimas rutas). |
| `RACER[r2]`, `RACER[Rr2]` | RACER con inserción regret‑2, o Rregret‑2 (tramos al azar regret‑2 / más barata: aleatorio). Combinables con `gK`. |
| `CI`, `SWEEP-CI`, `REGRET2` | Inserción más barata secuencial, sweep + CI y regret‑2 entre rutas (referencias monohilo; muy por detrás). |
| `PyVRP-init` | Constructor de PyVRP ≥ 0.13 (aleatoria + búsqueda local exhaustiva), en un proceso. |

Los aleatorios (`RCW*`, `[Rr2]`, `PyVRP-init`) se repiten `CONS_REPLICAS` veces; los deterministas, `CONS_REPLICAS_DET` (para medir tiempos)."""

cfg_cons = """# ------------------------------------------------------------------ CONFIGURACIÓN: CONSTRUCTORES
CONS_INSTANCIAS = ["X-n101-k25", "X-n148-k46", "X-n200-k36", "X-n401-k29", "X-n1001-k43"]
# CONS_INSTANCIAS += ["Leuven1", "Leuven2", "Antwerp1"]          # XXL: RCW sólo granular (RCWg200)
CONSTRUCTORES = ["CW", "RCW", "RCWg200", "RACER", "RACERg50", "RACER[r2]"]
# Todos: "CW", "RCW", "RCWg100", "RCWg200", "RAC", "RACg30", "RAC-control", "RACER", "RACERg30", "RACERg100",
#        "RACERg50", "RACER[r2]", "RACER[Rr2]", "RACERg50[Rr2]", "CI", "SWEEP-CI", "REGRET2", "PyVRP-init"   (gK: cualquier K)
CONS_REPLICAS = 5           # réplicas de los constructores aleatorios
CONS_REPLICAS_DET = 3       # repeticiones de los deterministas (tiempo mediano)
CONS_RCW = dict(            # RCW: manda el primer límite que se alcance
    max_arranques=64,       # máximo explícito de arranques (None = sin máximo)
    t_s=None,               # segundos por instancia
    t_s100=None,            # segundos por cada 100 clientes
    t_como=None,            # p. ej. "RACERg50": el mismo tiempo que ese constructor en cada instancia (artículo)
    beta=0.3,               # selección sesgada (mayor = más voraz; 0 = orden estricto)
    lam=(0.1, 2.0), mu=(0.0, 1.0), nu=(0.0, 1.0),   # rangos de los parámetros de ahorro
    semilla=12345)
CONS_GUARDAR = "nb_constructores"               # carpeta en SALIDA; None = no guardar
# -----------------------------------------------------------------------------------------------------

df_cons, res_cons = banco.experimento_constructores(
    CONS_INSTANCIAS, CONSTRUCTORES, replicas=CONS_REPLICAS, replicas_deterministas=CONS_REPLICAS_DET,
    rcw=CONS_RCW, nombre=CONS_GUARDAR or "nb_constructores", salida=SALIDA if CONS_GUARDAR else None)
for titulo, col in (("Gap medio (%) — mínimo coste", "Gap (mín. coste)"), ("Rutas — mínimo coste", "Rutas (mín. coste)"),
                    ("Mínimas rutas", "Rutas (mín. rutas)"), ("Tiempo (s)", "Tiempo (s)")):
    print(titulo)
    display(banco.pivote(df_cons, col, media=col.startswith("Gap")).round(3 if col == "Tiempo (s)" else 2))
plt.show()"""

md_comp = """## 2. Experimento completo: construcción + mejora (presupuesto total, la construcción cuenta)

Nombre del método: **`<constructor>+<mejora>`** (o un rival).

| Mejora | Qué hace |
|---|---|
| *(ninguna)* | Sólo el constructor (p. ej. `RACER`). |
| `VND`, `RVND` | Una VND (modo `best_of_two`) / con orden aleatorio, sobre las soluciones del constructor. |
| `EP-VND`, `EP-VNDi`, `EP-RVNDi` | Ronda 0 de la EP (cadenas EP desde la solución de menos rutas + VND por nivel + bifurcación) y, con presupuesto, rondas completas en todos los niveles. `VND` completa / `VNDi` incremental / `RVNDi` incremental con orden aleatorio. |
| `EP2-VND`, `EP2-VNDi`, `EP2-RVNDi` | Ronda 0 + fase 2 **enfocada** (niveles objetivo, EP a nivel fijo). |
| `EP-ILS-VNDi`, `EP-ILS-RVNDi` | Ronda 0 de la EP (como mucho `ep_fraccion_ils` del tiempo restante) + **ILS‑1** el resto: ruina SISR, recreación voraz con *blinks*, VNDi en las rutas tocadas, recocido; una cadena por hilo con su VND en serie. |
| `ILS-VNDi`, `ILS-RVNDi` | VND + ILS‑1 directamente, **sin EP** (aísla el efecto del constructor). |
| `PyVRP-ILS` | Arranque en caliente de PyVRP‑ILS (≥ 0.13) desde la solución construida (`PROCESOS_PYVRP` semillas, se queda la mejor). |
| sufijo `-gran` | VND con filtro granular de pares de rutas (k = 20) para cualquier n (por defecto sólo n ≥ 2000). |

Rivales: **`PyVRP-ILS`** (instalado) y **`PyVRP-HGS`** (0.12.2, se instala aparte la primera vez), con sus propios constructores. Los nombres antiguos (`RRE-EP-ILS-RVNDi`, `RREg30-EP2-VNDi`, `RRE lazy + VND`…) se traducen solos.

`METODOS` = lo que se calcula; `GRAFICAR` = qué métodos salen en las curvas de evolución (None = todos)."""

cfg_comp = """# ------------------------------------------------------------------ CONFIGURACIÓN: CONSTRUCCIÓN + MEJORA
INSTANCIAS = ["X-n148-k46", "X-n401-k29", "X-n1001-k43"]
# INSTANCIAS += ["Leuven1", "Leuven2", "Antwerp1"]               # XXL: RCWg200 y RACERg50 (como en el artículo)
METODOS = ["CW+EP-ILS-RVNDi", "RCW+EP-ILS-RVNDi", "RACER+EP-ILS-RVNDi", "RACER+ILS-RVNDi", "PyVRP-ILS"]
# Ejemplos: "RACER", "RACER+VND", "RACERg50+EP2-VNDi", "RACER[Rr2]+EP-ILS-RVNDi", "RCWg200+ILS-RVNDi",
#           "RACERg50+EP-ILS-RVNDi", "CW+ILS-VNDi", "RACERg50+PyVRP-ILS", "RCW+PyVRP-ILS", "PyVRP-HGS"
GRAFICAR = None             # p. ej. ["RACER+EP-ILS-RVNDi", "PyVRP-ILS"]; None = todos los de METODOS
REPLICAS = 3
TIEMPO_S = None             # presupuesto total en segundos por instancia; None = usar S_100
S_100 = 2.0                 # presupuesto en segundos por cada 100 clientes (manda el más estricto)
OBJETIVO = "coste"          # "coste" (el de PyVRP) | "rutas" | "ambos"
RCW = dict(max_arranques=64, fraccion=0.05, t_s=None, t_s100=None, t_como=None)  # RCW dentro del método
MEJORA = dict(
    semillas_ronda="auto",  # semillas de la EP por ronda ("auto" = nº de hilos, mín. 8)
    ep_fraccion_ils=0.3,    # fracción máxima del tiempo restante para la ronda 0 de la EP antes del ILS
    margen_tercera=0.005,   # EP2/ILS: nivel adicional si su coste está a < 0,5 % del mínimo
    ils_kw=dict(),          # parámetros del ILS-1: cadenas, cbar, lmax, blink, t0_rel, tf_rel, granular_k, k_rec, sync
)
PROCESOS_PYVRP = None       # procesos (semillas) de PyVRP; None = nº de procesadores lógicos
GRAF_PUNTOS, GRAF_ESCALA, GRAF_ESTADISTICO = 10, "log", "media"   # curvas: instantes, "log"|"lineal", "media"|"mejor"
GUARDAR = "nb_completo"                         # carpeta en SALIDA; None = no guardar
# -----------------------------------------------------------------------------------------------------

df_ejec, df_trazas = banco.experimento_completo(
    INSTANCIAS, METODOS, replicas=REPLICAS, tiempo_s=TIEMPO_S, s_100=S_100, objetivo=OBJETIVO, rcw=RCW,
    mejora=MEJORA, procesos_pyvrp=PROCESOS_PYVRP, graficar=GRAFICAR, puntos=GRAF_PUNTOS, escala=GRAF_ESCALA,
    estadistico=GRAF_ESTADISTICO, nombre=GUARDAR or "nb_completo", salida=SALIDA if GUARDAR else None)
display(banco.tabla_comparativa(df_ejec, OBJETIVO).round(3))
print("Gap medio (%) — " + ("mínimas rutas" if OBJETIVO == "rutas" else "mínimo coste"))
display(banco.pivote(df_ejec, "Gap (mín. rutas)" if OBJETIVO == "rutas" else "Gap (mín. coste)", "Método").round(2))
plt.show()"""

md_pares = """## 3. Comparación por pares

Diferencia media de gap entre dos métodos por instancia (réplicas emparejadas por número de réplica: mismas semillas de la mejora), victorias y p‑valor de Wilcoxon sobre todas las parejas (si `scipy` está instalado). Negativo = gana el primero."""

cfg_pares = """PARES = [("RACER+EP-ILS-RVNDi", "CW+EP-ILS-RVNDi"), ("RACER+EP-ILS-RVNDi", "RCW+EP-ILS-RVNDi"),
         ("RACER+ILS-RVNDi", "RACER+EP-ILS-RVNDi")]
DF = df_ejec                # o el DataFrame cargado en la celda 4
for a, b in PARES:
    if {a, b} <= set(DF["Método"]):
        tab, p = banco.comparar_pares(DF, a, b)
        print(f"{a}  vs  {b}  |  Wilcoxon p = {p:.3g}")
        display(tab.round(3))"""

md_carga = """## 4. Resultados de una campaña de consola

`python scripts/experimento.py configs/pyvrp_XL_1.json` guarda en `results/pyvrp_XL_1/`. Aquí se cargan sus CSV para ver tablas y redibujar las curvas con otra selección de métodos."""

cfg_carga = """CAMPAÑA = "pyvrp_XL_1"      # carpeta dentro de SALIDA (nombres de configs/)
GRAFICAR_C = None           # métodos a dibujar (None = todos)
OBJETIVO_C = "coste"
# -----------------------------------------------------------------------------------------------------
d = os.path.join(SALIDA, CAMPAÑA)
df_c = pd.read_csv(os.path.join(d, "ejecuciones.csv"))
col = "Método" if "Método" in df_c else "Constructor"
print(open(os.path.join(d, "meta.json"), encoding="utf-8").read()[:1500])
display(banco.pivote(df_c, "Gap (mín. coste)", col).round(2))
if col == "Método" and os.path.exists(os.path.join(d, "trazas.csv")):
    dt_c = pd.read_csv(os.path.join(d, "trazas.csv"))
    fig = banco.curvas_evolucion(dt_c, GRAFICAR_C or list(dict.fromkeys(df_c["Método"])),
                                 list(dict.fromkeys(dt_c["Instancia"])), objetivo=OBJETIVO_C)
    plt.show()
    DF = df_c"""

md_comp1 = """## 6. Comprobación con el artículo 1

Vuelve a ejecutar los constructores **deterministas** (CW, RAC-control, RACER, RACERg50) con el código actual y compara coste, rutas y número de simulaciones de candidatos con los CSV guardados en `results/` (los mismos que producen las tablas del artículo). Los tiempos y los resultados con mejora (EP + ILS, PyVRP) dependen de la máquina y no se comparan.

| Conjunto | Qué compara |
|---|---|
| `X` | X: CW y RACER (`constructores_X`), RAC-control y RACER con evaluaciones (`rac_racer_X_1h`) |
| `SINT` | sintéticas de `complejidad_1h` con n ≤ 2000: CW, RAC-control, RACER y RACERg50 |
| `XL` | 13 XL: coste de la construcción de CW y RACERg50 en `pyvrp_XL_1` |
| `XXL` | Leuven1 y Leuven2: coste de la construcción de RACERg50 en `pyvrp_XXL` |

Lo mismo desde la consola: `python scripts/comprobar_articulo1.py` (unos minutos con 16 hilos)."""

cfg_comp1 = """CONJUNTOS = ["X", "SINT", "XL", "XXL"]
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
from comprobar_articulo1 import comprobar
df_comp = comprobar(CONJUNTOS, hilos=HILOS, verbose=False)
display(df_comp.groupby("Conjunto")["Igual"].agg(iguales="sum", comprobados="count"))
if not df_comp["Igual"].all():
    display(df_comp[~df_comp["Igual"]])
else:
    print("Todos los resultados deterministas coinciden con los del artículo.")"""

nb = nbformat.v4.new_notebook()
nb.cells = [md(intro), code(cfg), md(md_cons), code(cfg_cons), md(md_comp), code(cfg_comp), md(md_pares),
            code(cfg_pares), md(md_carga), code(cfg_carga), md(md_comp1), code(cfg_comp1)]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, os.path.join(AQUI, "RACER_banco.ipynb"))
print("-> notebooks/RACER_banco.ipynb")
