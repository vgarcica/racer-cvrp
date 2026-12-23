# -*- coding: utf-8 -*-
"""racer: RAC / RACER (Route Absorption Construction [with Efficient Re-evaluation]) + EP + VND/VNDi + ILS
para el CVRP, con CW / RCW y otros constructores de referencia, y un banco de experimentos frente a PyVRP.

Puntos de entrada
-----------------
construir(nombre, I, rep)            constructores con nombre: CW, RCW[gK], RAC[gK], RAC-control,
                                     RACER[gK][[r2]|[Rr2]], CI, SWEEP-CI, REGRET2, PyVRP-init
resolver(nombre, I, rep, tiempo)     constructor[+mejora]: RACER+EP-ILS-RVNDi, RCWg200+ILS-RVNDi, ...
experimento_constructores / experimento_completo   (racer.banco) -> CSV, resúmenes y figuras
racer(D, dem, Q, ...) = reduce_routes_lazy;  rac(D, dem, Q, ...) = reduce_routes
rre_ep_vnd                           orquestador EP + VND + fase 2 (todos / enfocada / ils)
"""
from . import config
from .config import configurar
from .instances import get_instance, read_vrp, read_sol, routes_cost, check_solution
from .cw import clarke_wright, randomized_clarke_wright
from .otros import cheapest_insertion, sweep_cheapest_insertion, regret2_insertion
from .rac import reduce_routes
from .lazy import reduce_routes_lazy, reduce_routes_rregret
from .vnd import vnd_fast, OP_NAMES, VND_MODES
from .vndi import rre_vndi
from .methods import rre_lazy_vnd, rre_portafolio, vnd
from .ep import rre_ep_vnd, ep_reducir_rutas, lista_semillas, SECUENCIAS_EP
from .ils import ils
from .constructores import construir, analizar as analizar_constructor, RCW_DEFECTO
from .resolver import resolver, analizar_metodo, normalizar, MEJORAS, MEJORA_DEFECTO

racer = reduce_routes_lazy          # RACER: lazy exacto (misma trayectoria que RAC)
rac = reduce_routes                 # RAC: referencia exhaustiva
racer_vnd = rre_lazy_vnd            # RACER + VND
racer_ep_vnd = rre_ep_vnd           # orquestador (nombre nuevo)

__version__ = "0.9.0"
__all__ = ["config", "configurar", "get_instance", "read_vrp", "read_sol", "routes_cost", "check_solution",
           "clarke_wright", "randomized_clarke_wright", "cheapest_insertion", "sweep_cheapest_insertion",
           "regret2_insertion", "reduce_routes", "reduce_routes_lazy", "reduce_routes_rregret", "racer", "rac",
           "racer_vnd", "racer_ep_vnd", "vnd_fast", "OP_NAMES", "VND_MODES", "rre_vndi", "rre_lazy_vnd",
           "rre_portafolio", "vnd", "rre_ep_vnd", "ep_reducir_rutas", "lista_semillas", "SECUENCIAS_EP", "ils",
           "construir", "analizar_constructor", "RCW_DEFECTO", "resolver", "analizar_metodo", "normalizar",
           "MEJORAS", "MEJORA_DEFECTO", "__version__"]
