# -*- coding: utf-8 -*-
"""Bolsa de expulsión (ejection pool, Nagata & Bräysy 2009) adaptada a CVRP y solver RRE-EP-VND."""
import math
import numba
import numpy as np
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from numba import njit
from . import config as cfg
from .utils import _as_D, _knn_por_bloques
from .instances import routes_cost
from .vnd import vnd_fast
from .lazy import reduce_routes_lazy, reduce_routes_rregret
from .methods import _mejores, rre_lazy_vnd, vnd
from .vndi import VNDIncremental
from .ils import ils

warnings.filterwarnings("ignore", message=".*object mode won't allow parallel.*")   # objmode del plazo

# ============================================================================
# Bolsa de expulsión (Nagata & Bräysy, 2009) para reducir rutas tras el RRE
#   Secuencia por defecto RRE-EP-VND: RRE lazy -> EP -> VND (alternativas en SECUENCIAS_EP)
# ============================================================================


# --------------------------------------------------------------- operaciones básicas
@njit(cache=True, nogil=True)
def _ep_quitar(rt, ln, ld, route_of, dem, r, k):
    v = rt[r, k]
    for t in range(k, ln[r] - 1):
        rt[r, t] = rt[r, t + 1]
    ln[r] -= 1
    ld[r] -= dem[v]
    route_of[v] = -1
    return v


@njit(cache=True, nogil=True)
def _ep_poner(rt, ln, ld, route_of, dem, r, pos, v):
    for t in range(ln[r], pos, -1):
        rt[r, t] = rt[r, t - 1]
    rt[r, pos] = v
    ln[r] += 1
    ld[r] += dem[v]
    route_of[v] = r


@njit(cache=True, nogil=True)
def _ep_mejor_hueco(rt, ln, r, v, D, saltar1, saltar2, saltar3):
    """Mejor hueco de v en la ruta r ignorando hasta 3 posiciones (clientes expulsados).
    Devuelve (coste, posición de inserción en la ruta YA SIN los expulsados)."""
    best = 1e300
    bpos = -1
    p = 0
    k_out = 0                       # posición en la ruta reducida
    for t in range(ln[r] + 1):
        if t < ln[r] and (t == saltar1 or t == saltar2 or t == saltar3):
            continue
        q = rt[r, t] if t < ln[r] else 0
        c = D[p, v] + D[v, q] - D[p, q]
        if c < best:
            best = c
            bpos = k_out
        p = q
        k_out += 1
    return best, bpos


@njit(cache=True, nogil=True)
def _ep_insercion_factible(rt, ln, ld, alive, v, D, dem, Q):
    """Inserción factible más barata de v en cualquier ruta viva: (coste, ruta, pos)."""
    best = 1e300
    br = -1
    bp = -1
    for r in range(rt.shape[0]):
        if not alive[r] or ld[r] + dem[v] > Q:
            continue
        c, pos = _ep_mejor_hueco(rt, ln, r, v, D, -1, -1, -1)
        if c < best:
            best = c
            br = r
            bp = pos
    return best, br, bp


@njit(cache=True, nogil=True)
def _ep_coste_quitar(rt, ln, r, a, b, c, D):
    """Ahorro (negativo) de quitar las posiciones a<b<c (las que sean >=0) de la ruta r."""
    tot = 0.0
    prev = 0
    for t in range(ln[r] + 1):
        if t < ln[r] and (t == a or t == b or t == c):
            continue
        q = rt[r, t] if t < ln[r] else 0
        tot += D[prev, q]
        prev = q
    orig = 0.0
    prev = 0
    for t in range(ln[r] + 1):
        q = rt[r, t] if t < ln[r] else 0
        orig += D[prev, q]
        prev = q
    return tot - orig


@njit(cache=True, nogil=True)
def _ep_expulsion(rt, ln, ld, alive, v, D, dem, Q, pen, kmax, cand):
    """Mejor expulsión para meter v: ruta r y hasta kmax clientes E de r con
    ld[r] - dem(E) + dem[v] <= Q, minimizando (suma de penalizaciones de E, coste)."""
    bP = 1 << 60
    bC = 1e300
    br = -1
    ba = bb = bc = -1
    bpos = -1
    for r in range(rt.shape[0]):
        if not alive[r] or not cand[r]:
            continue
        L = ln[r]
        exceso = ld[r] + dem[v] - Q
        if exceso <= 0:
            continue                         # cabría sin expulsar (no ocurre si se llama tras fallar)
        for a in range(L):
            pa = pen[rt[r, a]]
            if pa > bP:
                continue
            da = dem[rt[r, a]]
            if da >= exceso:
                cq = _ep_coste_quitar(rt, ln, r, a, -1, -1, D)
                ci, pos = _ep_mejor_hueco(rt, ln, r, v, D, a, -1, -1)
                if pa < bP or (pa == bP and cq + ci < bC):
                    bP = pa; bC = cq + ci; br = r; ba = a; bb = -1; bc = -1; bpos = pos
                continue
            if kmax < 2:
                continue
            for b in range(a + 1, L):
                pb = pa + pen[rt[r, b]]
                if pb > bP:
                    continue
                db = da + dem[rt[r, b]]
                if db >= exceso:
                    cq = _ep_coste_quitar(rt, ln, r, a, b, -1, D)
                    ci, pos = _ep_mejor_hueco(rt, ln, r, v, D, a, b, -1)
                    if pb < bP or (pb == bP and cq + ci < bC):
                        bP = pb; bC = cq + ci; br = r; ba = a; bb = b; bc = -1; bpos = pos
                    continue
                if kmax < 3:
                    continue
                for c in range(b + 1, L):
                    pc = pb + pen[rt[r, c]]
                    if pc > bP:
                        continue
                    if db + dem[rt[r, c]] >= exceso:
                        cq = _ep_coste_quitar(rt, ln, r, a, b, c, D)
                        ci, pos = _ep_mejor_hueco(rt, ln, r, v, D, a, b, c)
                        if pc < bP or (pc == bP and cq + ci < bC):
                            bP = pc; bC = cq + ci; br = r; ba = a; bb = b; bc = c; bpos = pos
    return br, ba, bb, bc, bpos


@njit(cache=True, nogil=True)
def _ep_perturbar(rt, ln, ld, route_of, alive, D, dem, Q, nn, n_mov):
    """n_mov movimientos aleatorios factibles entre vecinos (relocate o swap)."""
    n = D.shape[0]
    hechos = 0
    for _ in range(4 * n_mov):
        if hechos >= n_mov:
            break
        a = np.random.randint(1, n)
        ra = route_of[a]
        if ra < 0:
            continue
        b = nn[a, np.random.randint(0, nn.shape[1])]
        if b == 0:
            continue
        rb = route_of[b]
        if rb < 0 or rb == ra:
            continue
        ka = 0
        while rt[ra, ka] != a:
            ka += 1
        kb = 0
        while rt[rb, kb] != b:
            kb += 1
        if np.random.random() < 0.5:
            if ld[rb] + dem[a] <= Q and ln[ra] > 1:          # relocate a junto a b
                _ep_quitar(rt, ln, ld, route_of, dem, ra, ka)
                _ep_poner(rt, ln, ld, route_of, dem, rb, kb + (1 if np.random.random() < 0.5 else 0), a)
                hechos += 1
        else:
            if ld[ra] - dem[a] + dem[b] <= Q and ld[rb] - dem[b] + dem[a] <= Q:   # swap
                rt[ra, ka] = b; rt[rb, kb] = a
                ld[ra] += dem[b] - dem[a]; ld[rb] += dem[a] - dem[b]
                route_of[a] = rb; route_of[b] = ra
                hechos += 1
    return hechos


@njit(cache=True, nogil=True)
def _ep_intento(rt, ln, ld, route_of, alive, r_quitar, D, dem, Q, pen, nn, kmax,
                max_iter, n_perturb, semilla, nn_e, k_e, plazo):
    """Intenta eliminar la ruta r_quitar. Modifica el estado; devuelve (éxito, iteraciones).
    plazo: instante límite (time.perf_counter) o inf; se comprueba cada 512 iteraciones."""
    np.random.seed(semilla)
    n = D.shape[0]
    bolsa = np.empty(n, np.int64)
    top = 0
    for t in range(ln[r_quitar] - 1, -1, -1):        # LIFO: se saca primero el primer cliente
        v = rt[r_quitar, t]
        bolsa[top] = v; top += 1
        route_of[v] = -1
    ln[r_quitar] = 0
    ld[r_quitar] = 0
    alive[r_quitar] = False
    cand = np.ones(rt.shape[0], np.bool_)
    it = 0
    while top > 0 and it < max_iter:
        it += 1
        if plazo < np.inf and (it & 511) == 0:
            with numba.objmode(ahora="float64"):
                ahora = time.perf_counter()
            if ahora > plazo:
                break
        top -= 1
        v = bolsa[top]
        c, r, pos = _ep_insercion_factible(rt, ln, ld, alive, v, D, dem, Q)
        if r >= 0:
            _ep_poner(rt, ln, ld, route_of, dem, r, pos, v)
            continue
        pen[v] += 1
        if k_e > 0:                                  # instancias grandes: sólo rutas vecinas de v
            cand[:] = False
            for q in range(k_e):
                rq = route_of[nn_e[v, q]]
                if rq >= 0:
                    cand[rq] = True
        r, a, b, cc, pos = _ep_expulsion(rt, ln, ld, alive, v, D, dem, Q, pen, kmax, cand)
        if r < 0:                                    # no hay expulsión posible: devolver a la bolsa
            bolsa[top] = v; top += 1
            _ep_perturbar(rt, ln, ld, route_of, alive, D, dem, Q, nn, n_perturb)
            continue
        for k in (cc, b, a):                         # quitar de mayor a menor posición
            if k >= 0:
                e = _ep_quitar(rt, ln, ld, route_of, dem, r, k)
                bolsa[top] = e; top += 1
        _ep_poner(rt, ln, ld, route_of, dem, r, pos, v)
        _ep_perturbar(rt, ln, ld, route_of, alive, D, dem, Q, nn, n_perturb)
        for rr in range(rt.shape[0]):                # rutas vaciadas por la perturbación
            if alive[rr] and ln[rr] == 0:
                alive[rr] = False
    return top == 0, it


def _ep_a_arrays(routes, n, dem):
    rl = [[int(v) for v in r if v != 0] for r in routes]
    rl = [r for r in rl if r]
    R = len(rl)
    rt = np.zeros((R, n), np.int64)
    ln = np.zeros(R, np.int64)
    ld = np.zeros(R, np.int64)
    route_of = np.full(n, -1, np.int64)
    for k, r in enumerate(rl):
        rt[k, :len(r)] = r
        ln[k] = len(r)
        ld[k] = int(dem[r].sum())
        route_of[r] = k
    return rt, ln, ld, route_of, np.ones(R, np.bool_)


def _ep_a_rutas(rt, ln, alive):
    return [[0] + [int(v) for v in rt[r, :ln[r]]] + [0] for r in range(rt.shape[0]) if alive[r] and ln[r] > 0]


def _semilla(*claves):
    """Semilla de 32 bits independiente para cada combinación de claves enteras (SeedSequence):
    evita que semillas consecutivas compartan flujos aleatorios (p. ej. semilla s, intento 1 y
    semilla s+1, intento 0)."""
    return int(np.random.SeedSequence([int(k) for k in claves]).generate_state(1)[0] >> 1)


def _ep_vecinos(D, k_vecinos=10, k_expulsion=30):
    """k-NN para la perturbación y, si n >= cfg.GRANULAR_DESDE, para filtrar la expulsión."""
    nn = _knn_por_bloques(D, k_vecinos, excluir_deposito=True)
    if D.shape[0] >= cfg.GRANULAR_DESDE:
        nn_e = _knn_por_bloques(D, k_expulsion, excluir_deposito=True)
        return nn, nn_e, nn_e.shape[1]
    return nn, np.zeros((1, 1), np.int64), 0


def ep_reducir_rutas(routes, D, dem, Q, kmax=3, max_iter=20000, n_perturb=20, k_vecinos=10,
                     intentos_por_ruta=3, vnd_entre=False, semilla=1, limite_s=None,
                     k_expulsion=30, _vecinos=None, max_eliminar=None, plazo=None):
    """Bolsa de expulsión: elimina rutas una a una mientras lo consigue (hasta la cota
    inferior ceil(sum d / Q)). En cada nivel prueba las `intentos_por_ruta` rutas de menor carga.
    vnd_entre=True aplica vnd(mode="original") tras cada ruta eliminada.
    Si n >= cfg.GRANULAR_DESDE, la expulsión sólo mira las rutas de los k_expulsion vecinos de v.
    Devuelve (rutas finales, info) con info['niveles'] = solución tras cada ruta eliminada."""
    D = _as_D(D)
    dem = np.ascontiguousarray(dem, dtype=np.int64)
    n = D.shape[0]
    lb = int(math.ceil(dem[1:].sum() / Q))
    if len(routes) <= lb:                           # ya en la cota inferior: nada que hacer
        return [list(r) for r in routes], dict(rutas_eliminadas=0, iteraciones=0, intentos=0,
                                               cota_inferior=lb, tiempo=0.0, niveles=[])
    nn, nn_e, k_e = _vecinos if _vecinos is not None else _ep_vecinos(D, k_vecinos, k_expulsion)
    pen = np.ones(n, np.int64)
    niveles = []
    actual = [list(r) for r in routes]
    t0 = time.perf_counter()
    plazo = min(np.inf if plazo is None else float(plazo),         # instante absoluto
                np.inf if limite_s is None else t0 + float(limite_s))
    eliminadas, its, intentos = 0, 0, 0
    while len(actual) > lb and (max_eliminar is None or eliminadas < max_eliminar):
        if time.perf_counter() > plazo:
            break
        rt, ln, ld, route_of, alive = _ep_a_arrays(actual, n, dem)
        orden = np.argsort(ld, kind="stable")[:intentos_por_ruta]
        exito = False
        for r in orden:
            rt2, ln2, ld2, ro2, al2 = rt.copy(), ln.copy(), ld.copy(), route_of.copy(), alive.copy()
            ok, it = _ep_intento(rt2, ln2, ld2, ro2, al2, int(r), D, dem, int(Q), pen, nn, int(kmax),
                                 int(max_iter), int(n_perturb), _semilla(semilla, intentos), nn_e, k_e,
                                 plazo)
            intentos += 1
            its += it
            if ok:
                actual = _ep_a_rutas(rt2, ln2, al2)
                exito = True
                break
        if not exito:
            break
        eliminadas += 1
        if vnd_entre:
            actual, _, _ = vnd(actual, D, dem, Q, mode="original")
        niveles.append([list(r) for r in actual])
    return actual, dict(rutas_eliminadas=eliminadas, iteraciones=its, intentos=intentos,
                        cota_inferior=lb, tiempo=time.perf_counter() - t0, niveles=niveles)


SECUENCIAS_EP = ("RRE-EP-VND", "RRE-VND-EP-VND", "RRE-VND-EPv-VND")


def _ep_semillas(base, D, dem, Q, semillas, hilos, ep_kw):
    """EP desde `base` con cada semilla. Las semillas son independientes y los núcleos numba
    liberan el GIL (nogil), así que se reparten en hilos: mismo resultado que en secuencia."""
    f = lambda sem: ep_reducir_rutas(base, D, dem, Q, semilla=int(sem), **ep_kw)[1]
    if hilos <= 1 or len(semillas) <= 1 or ep_kw.get("vnd_entre"):   # VND dentro: en secuencia
        return [f(sem) for sem in semillas]
    with ThreadPoolExecutor(min(hilos, len(semillas))) as ex:
        return list(ex.map(f, semillas))


def lista_semillas(semillas, semilla_base=0):
    """int k -> k semillas derivadas de semilla_base (las k primeras de k' > k son las mismas);
    secuencia -> tal cual."""
    if isinstance(semillas, (int, np.integer)):
        return tuple(_semilla(semilla_base, j) for j in range(int(semillas)))
    return tuple(int(x) for x in semillas)


def _partir_y_ep(sol, D, dem, Q, semillas, hilos, ep_kw):
    """EP a nivel fijo: para cada semilla, parte en dos una ruta al azar (R -> R+1 rutas) y la EP
    vuelve a eliminar una ruta (R+1 -> R). Diversifica soluciones que ya no admiten reducción."""
    def f(sem):
        rng = np.random.default_rng(int(sem))
        rutas = [list(r) for r in sol]
        cand = [k for k, r in enumerate(rutas) if len(r) >= 4]          # >= 2 clientes
        if not cand:
            return {"niveles": [], "iteraciones": 0}
        k = int(rng.choice(cand))
        cl = rutas[k][1:-1]
        p = int(rng.integers(1, len(cl)))
        rutas[k:k + 1] = [[0] + cl[:p] + [0], [0] + cl[p:] + [0]]
        return ep_reducir_rutas(rutas, D, dem, Q, semilla=int(sem), **dict(ep_kw, max_eliminar=1))[1]
    if hilos <= 1 or len(semillas) <= 1:
        return [f(sem) for sem in semillas]
    with ThreadPoolExecutor(min(hilos, len(semillas))) as ex:
        return list(ex.map(f, semillas))


_ORD_ORIG = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 6, 7)                 # = orden por defecto de vnd_fast
_ORD_SS = (7, 0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 6)                   # swapstar_first


def _vi_estado(sol, D, dem, Q, granular_k):
    """Estado VNDi (caché completa) de una solución que ya es óptimo local de la VND.
    Devuelve None si la VNDi aún encuentra movimientos (no era óptimo local)."""
    V = VNDIncremental(sol, D, dem, Q, order=_ORD_ORIG, granular_k=granular_k)
    it, _ = V.run()
    return V if it == 0 else None


def _vi_copia(V):
    W = object.__new__(VNDIncremental)
    W.__dict__.update(V.__dict__)
    for k in ("rt", "ln", "ld", "route_of", "alive", "st_in", "st_pr", "k_i", "k_v", "nmov", "dirty",
              "counts"):
        setattr(W, k, getattr(V, k).copy())
    return W


def _vi_hijo(V, hijo, orden):
    """VND incremental del hijo partiendo de la caché del padre V (óptimo local): las rutas que no
    cambian conservan su caché; las nuevas ocupan los huecos de las cambiadas (marcadas sucias) y
    los huecos sobrantes se eliminan. Sólo se re-evalúan rutas y pares tocados."""
    W = _vi_copia(V)
    W.order = np.array(orden, dtype=np.int64)
    padre = {}
    for r in range(W.R):
        if W.alive[r] and W.ln[r] > 0:
            padre[tuple(int(v) for v in W.rt[r, :W.ln[r]])] = r
    libres, nuevas = [], []
    usados = set()
    for ruta in hijo:
        t = tuple(int(v) for v in ruta if v != 0)
        r = padre.get(t)
        if r is not None and r not in usados:
            usados.add(r)
        elif t:
            nuevas.append(t)
    libres = [r for r in padre.values() if r not in usados]
    if len(nuevas) > len(libres):
        return None                                # más rutas que el padre: no aplicable
    cambiadas = []
    for t, r in zip(nuevas, libres):
        W.rt[r, :] = 0
        W.rt[r, :len(t)] = t
        W.ln[r] = len(t)
        cambiadas.append(r)
    for r in libres[len(nuevas):]:
        W.ln[r] = 0
        W.kill(r)
    W.mark(cambiadas)
    W.run()
    return W


def _fase_ils(mejor, D, dem, Q, lb, objetivo, margen, modo, hilos, tiempo, semilla_base, t_ini, kw, traza, usadas):
    """Fase ILS-1 tras la ronda 0, según el objetivo:
      coste -> todas las cadenas desde el nivel de mínimo coste (y el 2º nivel si está a < margen);
      rutas -> todas desde el de mínimas rutas, aceptando lexicográficamente (rutas, coste);
      ambos -> la mitad de las cadenas con cada objetivo, a la vez.
    Actualiza `mejor` (rutas -> (coste, solución)) y añade puntos a la traza."""
    cad = kw.get("cadenas") or hilos
    rv = kw.get("rvnd", modo == "rvnd")
    base_kw = {k: v for k, v in kw.items() if k not in ("cadenas", "rvnd")}
    orden = sorted(mejor, key=lambda R: mejor[R][0])
    r_rutas = min(mejor)
    ini_coste = [mejor[orden[0]][1]]
    if len(orden) > 1 and orden[1] != r_rutas and mejor[orden[1]][0] <= mejor[orden[0]][0] * (1 + margen):
        ini_coste.append(mejor[orden[1]][1])
    tareas = []
    if objetivo in ("coste", "ambos"):
        tareas.append(("coste", ini_coste, False))
    if objetivo == "rutas" or (objetivo == "ambos" and r_rutas != orden[0]):
        tareas.append(("rutas", [mejor[r_rutas][1]], True))
    reparto = [max(1, cad // len(tareas))] * len(tareas)
    reparto[0] += cad - sum(reparto)
    trazas = [[] for _ in tareas]
    t0 = time.perf_counter()

    def lanzar(j):
        nombre, ini, lex = tareas[j]
        return ils(ini, D, dem, Q, tiempo, cadenas=reparto[j], semilla=_semilla(semilla_base, 314159, j),
                   rvnd=rv, lexico_rutas=lex, traza=trazas[j], t_ref=t_ini, **base_kw)

    if len(tareas) == 1:
        res = [lanzar(0)]
    else:
        with ThreadPoolExecutor(len(tareas)) as ex:
            res = list(ex.map(lanzar, range(len(tareas))))
    for (_, _, _), (sol, c, inf) in zip(tareas, res):
        for cc, ss in inf["por_cadena"] + [(c, sol)]:
            if cc < mejor.get(len(ss), (np.inf,))[0] - 1e-9:
                mejor[len(ss)] = (float(cc), ss)
    # traza combinada: mejor coste y mínimas rutas (lexicográfico) a lo largo del tiempo
    ev = sorted((p["t"], p["coste"], p["rutas"]) for tr in trazas for p in tr)
    mc = traza[-1]["coste"] if traza else np.inf
    mr = (traza[-1]["min_rutas"], traza[-1]["coste_min_rutas"]) if traza else (np.inf, np.inf)
    rc = traza[-1]["rutas"] if traza else 0
    for t, c, r in ev:
        if c < mc:
            mc, rc = c, r
        if (r, c) < mr:
            mr = (r, c)
        traza.append(dict(semillas=usadas, t=t, coste=mc, rutas=rc, coste_min_rutas=mr[1], min_rutas=mr[0]))
    return dict(tiempo=time.perf_counter() - t0, tareas=[t[0] for t in tareas], cadenas=reparto,
                iteraciones=int(sum(r[2]["iteraciones"] for r in res)), epocas=[r[2]["epocas"] for r in res])


def rre_ep_vnd(D, dem, Q, secuencia=None, insertion_policy="original", vnd_modo=None,
               semillas=None, semilla_base=0, bifurcar=None, hilos=None, vnd_en="todas",
               tiempo=None, max_semillas=None, fase2="enfocada", nivel_fijo=True, margen_fijo=0.02,
               margen_tercera=0.005, cadenas_base=False, vnd_inc=None, granular_k="auto", objetivo="ambos", rre_granular_k=None,
               regret_k=2, p_regret=0.5, ils_kw=None, ep_fraccion_ils=0.3, inicial=None, ronda0=True,
               **ep_kw):
    """RRE lazy + bolsa de expulsión (EP) + VND, con bifurcación sucesiva por niveles de rutas.

    secuencia: "RRE-EP-VND" (defecto) RRE lazy -> EP -> VND
               "RRE-VND-EP-VND"       RRE lazy -> VND -> EP -> VND
               "RRE-VND-EPv-VND"      como el anterior, con VND (original) tras cada ruta eliminada
    Ronda 0 (= método v0.1; con tiempo=None es lo único que se ejecuta):
      0) nivel inicial: las dos soluciones del RRE con VND (= RRE lazy + VND);
      1) EP desde la solución de mínimas rutas del RRE con cada semilla (en hilos) hasta la cota
         inferior ceil(sum d / Q) o hasta fallar; VND a cada nivel de rutas;
      2) bifurcar=True: de arriba abajo, desde la mejor solución con VND de cada nivel R, otra EP
         de una ruta (todas las semillas) + VND -> candidatas para R-1.
    Fase 2 (sólo si hay límite: tiempo = segundos incluido el RRE y/o max_semillas = semillas
    totales; manda el primero que se alcance). Rondas con semillas nuevas (`semillas` por ronda):
      fase2="enfocada" (defecto): sólo se trabaja sobre los niveles objetivo de cada ronda: el de
          mínimo coste, el de mínimas rutas y, si su coste está a menos de margen_tercera del mínimo,
          el segundo mejor nivel. Si cadenas_base, primero cadenas EP nuevas desde el RRE (diversidad).
          En cada objetivo R (de más a menos rutas): bifurcación desde el nivel superior (R+1 -> R),
          si existe, y, si nivel_fijo, EP a nivel fijo (partir una ruta al azar R -> R+1 y que la EP
          vuelva a R).
          objetivo (sólo afecta a la fase 2 enfocada; la ronda 0 es siempre la misma):
            "ambos" (defecto) -> objetivos = mínimo coste + mínimas rutas (+ 2º nivel si < margen_tercera);
            "coste"           -> sólo el nivel de mínimo coste (+ el 2º más barato si < margen_tercera);
            "rutas"           -> sólo el nivel de mínimas rutas; si está por encima de la cota
                                 inferior, además se intenta bajar una ruta más (R -> R-1).
      fase2="todos": repite la ronda 0 completa (EP desde el RRE + bifurcación en todos los
          niveles) y, si nivel_fijo, EP a nivel fijo en los niveles a menos de margen_fijo del
          mejor coste y en el de mínimas rutas.
    El tiempo se comprueba antes de cada tanda de semillas (puede excederse en una tanda).
    vnd_modo: "best_of_two" (defecto, VND_MODO) | "original" | "swapstar_first" | "rvnd" (RVND: un
              orden de operadores aleatorio en cada llamada a la VND, completa o incremental).
    granular_k: "auto" (filtro granular de pares de rutas sólo si n >= GRANULAR_DESDE) | k (siempre,
                con k vecinos) | None (nunca). Se aplica a la VND completa y a la VNDi.
    rre_granular_k: None (RRE lazy exacto, defecto) | k: RRE lazy granular (reinserción sólo en las rutas de
                los k vecinos más cercanos); acelera mucho el constructivo en instancias grandes.
    vnd_inc: (por defecto True, EP_DEFAULTS) VND incremental (VNDi) para las soluciones que salen de una bifurcación o de la
             EP a nivel fijo: se parte de la caché del padre (mejor solución del nivel, óptimo
             local) y sólo se re-evalúan las rutas que la EP ha cambiado. Con best_of_two se
             ejecutan los dos órdenes. Las cadenas desde el RRE usan siempre vnd_fast.
    fase2="ils": tras la ronda 0, ILS-1 (racer.ils) con el tiempo restante y cadenas en paralelo, según
        el objetivo (coste: desde el nivel de mínimo coste; rutas: desde el de mínimas rutas, lexicográfico;
        ambos: la mitad de las cadenas con cada uno). Necesita `tiempo`. ils_kw: parámetros de ils()
        (cadenas, cbar, lmax, blink, t0_rel, tf_rel, granular_k, k_rec, epoca, sync, rvnd).
        ep_fraccion_ils: fracción máxima del tiempo para la ronda 0 (EP + bifurcación) antes del ILS
        (por defecto 0,3; en instancias en las que el RRE ya alcanza la cota, la ronda 0 dura muy poco).
    inicial: lista de soluciones de partida de un constructor externo (CW, RCW, RAC, RACER...): sustituye
        al RACER interno; la EP parte de la de menos rutas y el nivel inicial es su VND.
    ronda0: False = sin ronda 0 de EP (p. ej. constructor + VND + ILS directamente).
    Con límite de tiempo, la VND de las soluciones de la EP se omite cuando el plazo vigente se ha agotado
    (evita que una EP con muchos niveles, p. ej. desde CW en n grande, se pase del presupuesto).
    insertion_policy: "original" | "regret" (regret-k, k = regret_k) | "rregret" (por tramos al azar con
        probabilidad p_regret de usar regret-k; depende de semilla_base).
    vnd_en: "todas" = VND a cada solución que produce la EP; "mejor" = sólo a la de menor coste
            (antes de VND) de cada nivel y tanda; "ninguna" = sin VND (ablación).
    semillas: int (nº de semillas derivadas de semilla_base) o secuencia explícita.
    Parámetros no indicados: racer.config.EP_DEFAULTS.
    Devuelve (rutas de mínimas rutas, coste, info) con info['best_cost_solution'],
    info['niveles'] = {rutas: mejor coste}, tiempos por fase e historia de mejoras."""
    t_ini = time.perf_counter()
    par = dict(cfg.EP_DEFAULTS)
    d_sec, d_sem, d_bif = par.pop("secuencia"), par.pop("semillas"), par.pop("bifurcar")
    d_vi = par.pop("vnd_inc", False)
    vnd_inc = d_vi if vnd_inc is None else vnd_inc
    secuencia = secuencia or d_sec
    semillas = lista_semillas(d_sem if semillas is None else semillas, semilla_base)
    bifurcar = d_bif if bifurcar is None else bifurcar
    par.update(ep_kw)
    ep_kw = par
    if secuencia not in SECUENCIAS_EP:
        raise ValueError(f"secuencia debe ser una de {SECUENCIAS_EP}")
    if objetivo not in ("ambos", "coste", "rutas"):
        raise ValueError('objetivo debe ser "ambos", "coste" o "rutas"')
    if fase2 not in ("enfocada", "todos", "ils"):
        raise ValueError('fase2 debe ser "enfocada", "todos" o "ils"')
    if insertion_policy not in ("original", "regret", "rregret"):
        raise ValueError('insertion_policy debe ser "original", "regret" o "rregret"')
    if vnd_en not in ("todas", "mejor", "ninguna"):
        raise ValueError('vnd_en debe ser "todas", "mejor" o "ninguna"')
    modo = vnd_modo or cfg.VND_MODO
    if modo not in ("best_of_two", "original", "swapstar_first", "rvnd"):
        raise ValueError('vnd_modo debe ser "best_of_two", "original", "swapstar_first" o "rvnd"')
    hilos = hilos or numba.get_num_threads()
    D = _as_D(D)
    # límite vigente: con fase2="ils" la ronda 0 sólo puede usar ep_fraccion_ils del tiempo
    lim = [tiempo if (tiempo is None or fase2 != "ils") else tiempo * float(ep_fraccion_ils)]
    queda = (lambda: True) if tiempo is None else (lambda: time.perf_counter() - t_ini < lim[0])
    con_vnd = vnd_en != "ninguna"
    if granular_k == "auto":
        gk = cfg.VND_GRANULAR_K if D.shape[0] >= cfg.GRANULAR_DESDE else None
    else:
        gk = None if granular_k is None else int(granular_k)
    rng_vnd = np.random.default_rng(_semilla(semilla_base, 31337))     # órdenes RVND (hilo principal)

    def _vnd_completa(sol):
        if modo == "rvnd":
            return vnd_fast(sol, D, dem, Q, order=tuple(int(o) for o in rng_vnd.permutation(12)),
                            mode="original", granular_k=gk)
        return vnd_fast(sol, D, dem, Q, mode=modo, granular_k=gk)

    tiempos = {"constructor": 0.0, "ep": 0.0, "vnd": 0.0}
    t = time.perf_counter()
    if inicial is not None:                        # constructor externo (CW, RCW, RAC, RACER, ...)
        cand = [(float(routes_cost(x, D)), [list(r) for r in x]) for x in inicial]
        base = min(cand, key=lambda t_: (len(t_[1]), t_[0]))[1]
    elif secuencia == "RRE-EP-VND":
        if insertion_policy == "rregret":
            s, c, i = reduce_routes_rregret(D, dem, Q, regret_k=regret_k, p_regret=p_regret,
                                            semilla=_semilla(semilla_base, 271828), granular_k=rre_granular_k)
        else:
            s, c, i = reduce_routes_lazy(D, dem, Q, insertion_policy=insertion_policy, track_best_cost=True,
                                         granular_k=rre_granular_k, regret_k=regret_k)
    else:
        s, c, i = rre_lazy_vnd(D, dem, Q, insertion_policy=insertion_policy, granular_k=rre_granular_k,
                               vnd_modo="original" if modo == "rvnd" else modo, regret_k=regret_k,
                               p_regret=p_regret, semilla=_semilla(semilla_base, 271828))
    if inicial is None:
        cand, base = [(float(c), s), tuple(i["best_cost_solution"])], s
    tiempos["constructor"] = time.perf_counter() - t
    ep_kw.setdefault("vnd_entre", secuencia == "RRE-VND-EPv-VND")
    t = time.perf_counter()
    if secuencia == "RRE-EP-VND" and con_vnd:      # nivel inicial = RRE lazy + VND
        cand = [tuple(reversed(_vnd_completa(x)[:2])) for _, x in cand]
    mejor = {}                                     # rutas -> (coste, solución) tras VND
    for c_, s_ in cand:
        if c_ < mejor.get(len(s_), (np.inf,))[0]:
            mejor[len(s_)] = (float(c_), s_)
    tiempos["vnd"] += time.perf_counter() - t
    historia = [("RRE+VND" if con_vnd else "RRE", {r: v[0] for r, v in mejor.items()})]

    ordenes_fijos = {"original": [_ORD_ORIG], "swapstar_first": [_ORD_SS],
                     "best_of_two": [_ORD_ORIG, _ORD_SS]}.get(modo)

    def ordenes():
        return ordenes_fijos if ordenes_fijos is not None else [tuple(int(o) for o in rng_vnd.permutation(12))]

    estado = {}                                    # rutas -> estado VNDi de mejor[rutas] (o None)

    def _vnd_niveles(infos, padre=None):
        """VND a las soluciones de la EP. padre = nº de rutas de la solución de partida (para VNDi)."""
        t = time.perf_counter()
        sols = [sl for inf in infos for sl in inf["niveles"]]
        if vnd_en != "todas":
            por_nivel = {}
            for sl in sols:
                cs = float(routes_cost(sl, D))
                if cs < por_nivel.get(len(sl), (np.inf,))[0]:
                    por_nivel[len(sl)] = (cs, sl)
            sols = [v[1] for v in por_nivel.values()]
        Vp = None
        if vnd_inc and con_vnd and padre is not None and padre in mejor:
            if padre not in estado:
                estado[padre] = _vi_estado(mejor[padre][1], D, dem, Q, gk)
            Vp = estado[padre]
        mejoras = {}
        for sl in sols:
            W = None
            if Vp is not None and queda():
                for orden in ordenes():
                    Wo = _vi_hijo(Vp, sl, orden)
                    if Wo is None:
                        W = None
                        break
                    co = Wo.cost()
                    if W is None or co < W[0] - 1e-9:
                        W = (co, Wo)
            if W is not None:
                c_v, Wb = W
                s_v = Wb.routes()
                info_ep["vndi"] += 1
            elif con_vnd and queda():              # sin tiempo: se guarda la solución sin VND
                s_v, c_v, _ = _vnd_completa(sl)
                Wb = None
            else:
                s_v, c_v, Wb = [list(r) for r in sl], float(routes_cost(sl, D)), None
            if c_v < mejor.get(len(s_v), (np.inf,))[0] - 1e-9:
                mejor[len(s_v)] = (float(c_v), s_v)
                mejoras[len(s_v)] = float(c_v)
                if Wb is not None:                 # el estado final de la VNDi es óptimo local:
                    Wb.dirty[:] = False            # sirve de caché del nuevo mejor del nivel
                    estado[len(s_v)] = Wb
                else:
                    estado.pop(len(s_v), None)
        tiempos["vnd"] += time.perf_counter() - t
        return mejoras

    def _ep(desde, sems, kw, partir=False):
        t = time.perf_counter()
        info_ep["tandas"] += 1
        if tiempo is not None:                     # plazo absoluto común a todas las semillas
            kw = dict(kw, plazo=t_ini + lim[0])
        infos = (_partir_y_ep if partir else _ep_semillas)(desde, D, dem, Q, sems, hilos, kw)
        tiempos["ep"] += time.perf_counter() - t
        info_ep["iteraciones"] += sum(inf["iteraciones"] for inf in infos)
        return infos

    def _ronda(sems, etiqueta=""):
        if len(base) > lb and queda():
            infos = _ep(base, sems, ep_kw)
            info_ep["rutas_eliminadas"] = max([info_ep["rutas_eliminadas"]] +
                                              [inf["rutas_eliminadas"] for inf in infos])
            historia.append((f"EP{etiqueta}", _vnd_niveles(infos)))
        if bifurcar:
            for R in range(max(mejor), lb, -1):
                if R not in mejor or not queda():
                    continue
                sem_b = [_semilla(x, R, 7919) for x in sems]
                infos = _ep(mejor[R][1], sem_b, dict(ep_kw, max_eliminar=1))
                info_ep["bifurcaciones"] += 1
                historia.append((f"bif {R}{etiqueta}", _vnd_niveles(infos, padre=R)))

    info_ep = {"rutas_eliminadas": 0, "iteraciones": 0, "bifurcaciones": 0, "rondas": 0,
               "nivel_fijo": 0, "tandas": 0, "vndi": 0}
    lb = int(math.ceil(np.asarray(dem)[1:].sum() / Q))
    if len(base) > lb or ((tiempo is not None or max_semillas is not None) and nivel_fijo):
        ep_kw["_vecinos"] = _ep_vecinos(D, ep_kw.get("k_vecinos", 10), ep_kw.get("k_expulsion", 30))
    if max_semillas is not None:                   # la ronda 0 no puede pasarse del límite
        semillas = semillas[:max(1, int(max_semillas))]
    traza = []
    usadas = 0

    def _anotar():
        cmin = min(mejor.items(), key=lambda kv: (kv[1][0], kv[0]))
        rmin = min(mejor)
        traza.append(dict(semillas=usadas, t=time.perf_counter() - t_ini, coste=cmin[1][0], rutas=cmin[0],
                          coste_min_rutas=mejor[rmin][0], min_rutas=rmin))
    _anotar()                                      # punto inicial: RRE lazy + VND
    if ronda0:
        _ronda(semillas)                           # ronda 0 = v0.1
    info_ep["rondas"] = 1
    usadas = len(semillas)
    _anotar()
    hay_limite = tiempo is not None or max_semillas is not None

    def _fijo(R, j):
        sem_f = [_semilla(x, R, j, 15485863) for x in semillas]
        infos = _ep(mejor[R][1], sem_f, ep_kw, partir=True)
        info_ep["nivel_fijo"] += 1
        historia.append((f"fijo {R} r{j}", _vnd_niveles(infos, padre=R)))

    def _baja(R, j):                               # bifurcación R -> R-1 desde la mejor de R
        sem_b = [_semilla(x, R, j, 7919) for x in semillas]
        infos = _ep(mejor[R][1], sem_b, dict(ep_kw, max_eliminar=1))
        info_ep["bifurcaciones"] += 1
        historia.append((f"bif {R} r{j}", _vnd_niveles(infos, padre=R)))

    j = 1
    info_ils = None
    if fase2 == "ils":
        lim[0] = tiempo
        if tiempo is not None and queda():
            info_ils = _fase_ils(mejor, D, dem, Q, lb, objetivo, margen_tercera, modo, hilos,
                                 tiempo - (time.perf_counter() - t_ini), semilla_base, t_ini, ils_kw or {},
                                 traza, usadas)
            tiempos["ils"] = info_ils["tiempo"]
        hay_limite = False                         # el ILS sustituye a las rondas de la fase 2
    while hay_limite and queda() and (max_semillas is None or usadas + len(semillas) <= max_semillas):
        tandas0 = info_ep["tandas"]
        if fase2 == "todos":
            _ronda([_semilla(x, j, 104729) for x in semillas], f" r{j}")
            if nivel_fijo:
                cmin = min(v[0] for v in mejor.values())
                for R in sorted({R for R, v in mejor.items() if v[0] <= cmin * (1 + margen_fijo)}
                                | {min(mejor)}):
                    if queda():
                        _fijo(R, j)
        else:                                      # enfocada en los niveles prometedores
            if cadenas_base and len(base) > lb and queda():   # diversidad: cadenas EP nuevas desde el RRE
                infos = _ep(base, [_semilla(x, j, 104729) for x in semillas], ep_kw)
                historia.append((f"EP r{j}", _vnd_niveles(infos)))
            r_rutas = min(mejor)
            orden = sorted(mejor, key=lambda R: mejor[R][0])
            if objetivo == "rutas":
                objetivos = {r_rutas}
            else:
                objetivos = {orden[0], r_rutas} if objetivo == "ambos" else {orden[0]}
                resto = [R for R in orden if R not in objetivos]
                if resto and mejor[resto[0]][0] <= mejor[orden[0]][0] * (1 + margen_tercera):
                    objetivos.add(resto[0])
            info_ep.setdefault("objetivos", []).append(sorted(objetivos))
            if objetivo == "rutas" and r_rutas > lb and queda():   # intentar bajar una ruta más
                _baja(r_rutas, j)
            for R in sorted(objetivos, reverse=True):
                if R + 1 in mejor and queda():     # alimentar R desde el nivel superior (R+1 -> R)
                    _baja(R + 1, j)
                if nivel_fijo and queda():
                    _fijo(R, j)
        usadas += len(semillas)
        info_ep["rondas"] += 1
        j += 1
        _anotar()
        if info_ep["tandas"] == tandas0:           # nada más que hacer (p. ej. en la cota y sin
            break                                  # nivel fijo): no gastar el presupuesto en vacío
    info_ep["semillas_usadas"] = usadas
    mr, mc = _mejores([(c_, s_, "") for c_, s_ in mejor.values()])  # mínimas rutas / mínimo coste
    cf, sf, cb, sb = mr[0], mr[1], mc[0], mc[1]
    info = dict(best_cost_solution=(cb, sb), vnd=f"{secuencia} ({modo if con_vnd else 'sin VND'})",
                rutas_antes_ep=len(base), cota_inferior=lb,
                niveles={r: v[0] for r, v in sorted(mejor.items())}, semillas=len(semillas),
                tiempos=tiempos, historia=historia, traza=traza, ils=info_ils, **{f"ep_{k}": v for k, v in info_ep.items()})
    return sf, float(cf), info
