# -*- coding: utf-8 -*-
"""Configuración global. Se cambia en tiempo de ejecución con racer.config.configurar(...) o
directamente (racer.config.GRANULAR_DESDE = 1000); las funciones la leen en cada llamada."""
import os

INF = 1e300

# Carpeta de instancias (.vrp/.sol). Variable de entorno RACER_DATA o "instances/".
DATA_DIR = os.environ.get("RACER_DATA", "instances")

# Escala (instancias grandes)
D_FLOAT32 = True        # matriz D en float32 si es exacto (distancias enteras < 2**24): mitad de
                        # memoria y mismos resultados; si no es exacto, float64
DENSE_MAX_N = 10 ** 9   # n > DENSE_MAX_N con EUC_2D/CEIL_2D: sin matriz D (sólo RACER); configurar(sin_matriz_desde=8000)
DENSE_MAX_RAM_FRAC = 0   # > 0: también sin matriz si D ocupara más de esta fracción de la RAM libre
GRANULAR_DESDE = 2000   # n >= GRANULAR_DESDE: VND con filtro granular de pares de rutas, fase 2 de
                        # RRE-VNDi con reinserción granular y expulsión del EP restringida a vecinos.
                        # El RRE lazy NO usa granular.
VND_GRANULAR_K = 20     # vecinos para el filtro de pares de rutas de la VND
VNDI_GRANULAR_K = 30    # vecinos para la reinserción granular de la fase 2 de RRE-VNDi
ILS_GRANULAR_DESDE = 400   # ILS-1: VND interna con filtro granular (VND_GRANULAR_K) si n >= este valor
ILS_KREC_DESDE = 1000      # ILS-1: reinserción mirando sólo las rutas de 30 vecinos si n >= este valor

# VND por defecto en los métodos compuestos: "original" | "swapstar_first" | "best_of_two"
VND_MODO = "best_of_two"

# Parámetros por defecto de racer.ep.rre_ep_vnd (v0.4). Ronda 0 = v0.1 (exacta con vnd_inc=False).
EP_DEFAULTS = dict(
    secuencia="RRE-EP-VND",
    semillas=8,              # nº de semillas (o tupla explícita); con presupuesto: por ronda
    bifurcar=True,           # bifurcación sucesiva desde la mejor solución con VND de cada nivel
    vnd_inc=True,            # VND incremental (VNDi) tras bifurcación / nivel fijo (False = VND completa)
    kmax=3,                  # máx. clientes expulsados por inserción
    max_iter=20000,          # iteraciones de la bolsa por intento de eliminar una ruta
    n_perturb=20,            # movimientos aleatorios tras cada inserción
    k_vecinos=10,            # vecinos para la perturbación
    intentos_por_ruta=3,     # rutas ligeras que se prueban a eliminar en cada nivel
    k_expulsion=30,          # vecinos para filtrar la expulsión si n >= GRANULAR_DESDE
)


def configurar(hilos=None, float32=None, data_dir=None, sin_matriz_desde=None):
    """hilos: hilos numba (None = no cambiar; 0 = todos); float32: True = D en float32 cuando es exacto
    (distancias enteras < 2**24), False = siempre float64 (afecta a las instancias que se lean DESPUÉS);
    data_dir: carpeta de instancias; sin_matriz_desde: umbral n (DENSE_MAX_N) por encima del cual
    read_vrp omite la matriz densa D en EUC_2D/CEIL_2D (0 = siempre sin matriz). Devuelve la configuración vigente."""
    global D_FLOAT32, DATA_DIR, DENSE_MAX_N
    import numba
    if hilos is not None:
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS if hilos == 0 else int(hilos))
    if float32 is not None:
        D_FLOAT32 = bool(float32)
    if data_dir is not None:
        DATA_DIR = str(data_dir)
        os.makedirs(DATA_DIR, exist_ok=True)
    if sin_matriz_desde is not None:
        DENSE_MAX_N = int(sin_matriz_desde)
    return dict(hilos=numba.get_num_threads(), hilos_max=numba.config.NUMBA_NUM_THREADS,
                float32=D_FLOAT32, dense_max_n=DENSE_MAX_N, data_dir=os.path.abspath(DATA_DIR))
