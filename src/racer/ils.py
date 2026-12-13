# -*- coding: utf-8 -*-
"""ILS-1: ruin & recreate tipo SISR + VND incremental en las rutas tocadas + recocido simulado ligado al
tiempo, con varias cadenas en paralelo (hilos; la VND interna en serie) y sincronización periódica."""
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from numba import njit

from . import config as cfg
from .config import INF
from .utils import _as_D, _knn_por_bloques
from .instances import routes_cost
from .vnd import _vf_route_cost
from .vndi import _vi_core, _vi_kill

_ORDEN = np.array((0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 6, 7), dtype=np.int64)   # orden de vnd_fast / VNDi
_SERIE = 1 << 62                                                           # par_min_pairs: VND en serie


def _ancho(dem, Q):
    """Máximo nº de clientes que caben en una ruta (+2): ancho de la matriz de rutas."""
    d = np.sort(np.asarray(dem[1:], dtype=np.float64))
    k = int(np.searchsorted(np.cumsum(d), float(Q) + 1e-9, side="right"))
    return max(3, min(len(d), k) + 2)


class _Cadena:
    """Estado de una cadena: rutas en arrays (con huecos para rutas nuevas) + caché de la VNDi + mejor."""

    def __init__(self, rutas, D, dem_f, Q, W, extra, use_nn, nn_v, k_v):
        n = D.shape[0]
        rl = [[int(v) for v in r if v != 0] for r in rutas]
        rl = [r for r in rl if r]
        R = len(rl)
        Rt = R + extra
        self.rt = np.zeros((Rt, W), np.int64)
        self.ln = np.zeros(Rt, np.int64)
        self.ld = np.zeros(Rt)
        self.route_of = np.full(n, -1, np.int64)
        self.alive = np.zeros(Rt, np.bool_)
        for k, r in enumerate(rl):
            self.rt[k, :len(r)] = r
            self.ln[k] = len(r)
            self.ld[k] = dem_f[r].sum()
            self.route_of[r] = k
            self.alive[k] = True
        self.st_in = np.full((12, Rt), -1, np.int8)
        self.st_pr = np.full((7, Rt, Rt), -1, np.int8)
        self.k_i = np.zeros((7, Rt, Rt), np.int32)
        self.k_v = np.zeros((Rt, Rt))
        self.nmov = np.zeros(12, np.int64)
        self.dirty = np.ones((12, Rt), np.bool_)
        self.counts = np.zeros(12, np.int64)
        # VND completa inicial (construye la caché; si la solución no era óptimo local, la mejora)
        _vi_core(self.rt, self.ln, self.ld, self.route_of, self.alive, self.st_in, self.st_pr, self.k_i,
                 self.k_v, self.nmov, self.dirty, D, dem_f, float(Q), 0, 1000000, _ORDEN, 3, _SERIE,
                 self.counts, use_nn, nn_v, k_v)
        self.coste = float(sum(_vf_route_cost(self.rt, self.ln, r, D, 0) for r in range(Rt) if self.alive[r]))
        self.mejor_rt, self.mejor_ln, self.mejor_alive = self.rt.copy(), self.ln.copy(), self.alive.copy()
        self.mejor_coste = self.coste
        self.iter = 0
        self.sin_mejora = 0

    def rutas(self, mejor=True):
        rt, ln, al = (self.mejor_rt, self.mejor_ln, self.mejor_alive) if mejor else (self.rt, self.ln, self.alive)
        return [[0] + [int(v) for v in rt[r, :ln[r]]] + [0] for r in range(rt.shape[0]) if al[r] and ln[r] > 0]


# ----------------------------------------------------------------------------- núcleo (numba)
@njit(cache=True)
def _coste_total(rt, ln, alive, D):
    c = 0.0
    nr = 0
    for r in range(rt.shape[0]):
        if alive[r] and ln[r] > 0:
            c += _vf_route_cost(rt, ln, r, D, 0)
            nr += 1
    return c, nr


@njit(cache=True)
def _quitar_cuerda(rt, ln, ld, route_of, r, ini, L, dem, rem, nrem):
    for k in range(ini, ini + L):
        v = rt[r, k]
        rem[nrem] = v
        nrem += 1
        route_of[v] = -1
        ld[r] -= dem[v]
    for k in range(ini + L, ln[r]):
        rt[r, k - L] = rt[r, k]
    ln[r] -= L
    return nrem


@njit(cache=True)
def _mejor_hueco(rt, ln, ld, alive, r, v, D, dem, Q, blink, mejor, br, bp):
    if not alive[r] or ln[r] == 0 or ld[r] + dem[v] > Q + 1e-9:
        return mejor, br, bp
    L = ln[r]
    for pos in range(L + 1):
        if blink > 0.0 and np.random.random() < blink:
            continue
        p = 0 if pos == 0 else rt[r, pos - 1]
        q = 0 if pos == L else rt[r, pos]
        d = D[p, v] + D[v, q] - D[p, q]
        if d < mejor:
            mejor, br, bp = d, r, pos
    return mejor, br, bp


@njit(cache=True, nogil=True)
def _ils_cadena(rt, ln, ld, route_of, alive, st_in, st_pr, k_i, k_v, nmov, dirty, counts,
                mrt, mln, malive, D, dem, Q, nn_r, nn_rec, k_rec, use_nn, nn_v, k_nn_v,
                coste, mejor_coste, T0, Tf, t_ini, t_fin, plazo, max_iter, cbar, Lmax, blink, rvnd,
                semilla, max_rutas, lexico_rutas):
    """Iteraciones ILS hasta plazo (time.perf_counter) o max_iter. Modifica el estado y la mejor.
    Devuelve (iteraciones, coste actual, mejor coste, aceptadas, mejoras del mejor)."""
    np.random.seed(semilla)
    n = D.shape[0]
    Rt = rt.shape[0]
    W = rt.shape[1]
    # copias para deshacer
    s_rt = np.empty_like(rt)
    s_ln = np.empty_like(ln)
    s_ld = np.empty_like(ld)
    s_alive = np.empty_like(alive)
    s_ro = np.empty_like(route_of)
    rem = np.empty(n, np.int64)
    claves = np.empty(n)
    arruinada = np.zeros(Rt, np.bool_)
    marca = np.zeros(Rt, np.int64)
    tocada = np.zeros(Rt, np.bool_)
    orden = _ORDEN.copy()
    it = 0
    acept = 0
    mejoras = 0
    ahora = 0.0
    with numba.objmode(ahora="float64"):
        ahora = time.perf_counter()
    nr_mejor = 0
    for r in range(Rt):
        if malive[r] and mln[r] > 0:
            nr_mejor += 1
    while it < max_iter:
        if (it & 7) == 0:
            with numba.objmode(ahora="float64"):
                ahora = time.perf_counter()
            if ahora >= plazo:
                break
        it += 1
        fr = (ahora - t_ini) / max(1e-9, t_fin - t_ini)
        fr = min(1.0, max(0.0, fr))
        T = T0 * (Tf / T0) ** fr
        s_rt[:, :] = rt
        s_ln[:] = ln
        s_ld[:] = ld
        s_alive[:] = alive
        s_ro[:] = route_of
        tocada[:] = False
        nuevo = coste
        nr = 0
        nr_antes = nal_ini(ln, alive)
        # ---------------- destrucción SISR: cuerdas en rutas vecinas de un cliente semilla
        nal = 0
        for r in range(Rt):
            if alive[r] and ln[r] > 0:
                nal += 1
        Lbar = (n - 1) / max(1, nal)
        lsmax = min(Lmax, Lbar)
        ksmax = 4.0 * cbar / (1.0 + lsmax) - 1.0
        ks = int(np.random.random() * ksmax) + 1
        arruinada[:] = False
        nrem = 0
        c0 = 1 + np.random.randint(n - 1)
        nar = 0
        for j in range(-1, nn_r.shape[1]):
            c = c0 if j < 0 else nn_r[c0, j]
            r = route_of[c]
            if r < 0 or arruinada[r]:
                continue
            lmt = min(float(ln[r]), lsmax)
            L = int(np.random.random() * lmt) + 1
            p = 0
            while rt[r, p] != c:
                p += 1
            lo = max(0, p - L + 1)
            hi = min(p, ln[r] - L)
            ini = lo + np.random.randint(hi - lo + 1)
            nrem = _quitar_cuerda(rt, ln, ld, route_of, r, ini, L, dem, rem, nrem)
            arruinada[r] = True
            tocada[r] = True
            nar += 1
            if nar >= ks:
                break
        # ---------------- reconstrucción: inserción más barata con «parpadeos», orden sorteado
        u = np.random.random() * 11.0
        for k in range(nrem):
            v = rem[k]
            if u < 4.0:
                claves[k] = np.random.random()
            elif u < 8.0:
                claves[k] = -dem[v]
            elif u < 10.0:
                claves[k] = -D[0, v]
            else:
                claves[k] = D[0, v]
        idx = np.argsort(claves[:nrem])
        fallo = False
        for kk in range(nrem):
            v = rem[idx[kk]]
            mejor = INF
            br = -1
            bp = -1
            if k_rec > 0:
                for q in range(k_rec):
                    rr = route_of[nn_rec[v, q]]
                    if rr >= 0 and marca[rr] != it:
                        marca[rr] = it
                        mejor, br, bp = _mejor_hueco(rt, ln, ld, alive, rr, v, D, dem, Q, blink, mejor, br, bp)
            if br < 0:
                for rr in range(Rt):
                    mejor, br, bp = _mejor_hueco(rt, ln, ld, alive, rr, v, D, dem, Q, blink, mejor, br, bp)
            if br < 0:                                # ruta nueva (si el objetivo lo permite)
                nal = 0
                for r in range(Rt):
                    if alive[r] and ln[r] > 0:
                        nal += 1
                hueco = -1
                for r in range(Rt):
                    if (not alive[r]) or ln[r] == 0:
                        hueco = r
                        break
                if hueco < 0 or nal >= max_rutas:
                    fallo = True
                    break
                alive[hueco] = True
                rt[hueco, 0] = v
                ln[hueco] = 1
                ld[hueco] = dem[v]
                route_of[v] = hueco
                tocada[hueco] = True
                continue
            for t in range(ln[br], bp, -1):
                rt[br, t] = rt[br, t - 1]
            rt[br, bp] = v
            ln[br] += 1
            ld[br] += dem[v]
            route_of[v] = br
            tocada[br] = True
        if not fallo:
            for r in range(Rt):
                if tocada[r]:
                    if ln[r] == 0 and alive[r]:
                        _vi_kill(r, Rt, st_in, st_pr, nmov, dirty, alive)
                    elif alive[r]:
                        for o in range(12):
                            dirty[o, r] = True
            if rvnd:
                for a in range(11, 0, -1):            # RVND: orden de operadores aleatorio
                    b = np.random.randint(a + 1)
                    tmp = orden[a]
                    orden[a] = orden[b]
                    orden[b] = tmp
            _vi_core(rt, ln, ld, route_of, alive, st_in, st_pr, k_i, k_v, nmov, dirty, D, dem, Q, 0,
                     1000000, orden, 3, _SERIE, counts, use_nn, nn_v, k_nn_v)
            nuevo, nr = _coste_total(rt, ln, alive, D)
            umbral = coste - T * math.log(np.random.random() + 1e-300)
            if lexico_rutas:                           # (nº de rutas, coste) lexicográfico
                acepta = nr < nr_antes or (nr == nr_antes and nuevo < umbral)
            else:
                acepta = nr <= max_rutas and nuevo < umbral
        else:
            acepta = False
        if acepta:
            acept += 1
            coste = nuevo
            mejor_q = (nr < nr_mejor) if lexico_rutas else False
            if mejor_q or (nuevo < mejor_coste - 1e-9 and (not lexico_rutas or nr <= nr_mejor)):
                mejor_coste = nuevo
                nr_mejor = nr
                mrt[:, :] = rt
                mln[:] = ln
                malive[:] = alive
                mejoras += 1
        else:                                          # deshacer: restaurar las rutas cambiadas
            for r in range(Rt):
                cambio = (alive[r] != s_alive[r]) or (ln[r] != s_ln[r])
                if not cambio and alive[r]:
                    for t in range(ln[r]):
                        if rt[r, t] != s_rt[r, t]:
                            cambio = True
                            break
                if not cambio:
                    continue
                if alive[r] and not s_alive[r]:        # ruta nueva: se elimina
                    ln[r] = 0
                    _vi_kill(r, Rt, st_in, st_pr, nmov, dirty, alive)
                    continue
                rt[r, :] = s_rt[r, :]
                ln[r] = s_ln[r]
                ld[r] = s_ld[r]
                if s_alive[r]:
                    alive[r] = True
                    for o in range(12):
                        dirty[o, r] = True
            route_of[:] = s_ro
    return it, coste, mejor_coste, acept, mejoras


@njit(cache=True)
def nal_ini(s_ln, s_alive):
    c = 0
    for r in range(s_ln.shape[0]):
        if s_alive[r] and s_ln[r] > 0:
            c += 1
    return c


# ----------------------------------------------------------------------------- envoltorio Python
def ils(iniciales, D, dem, Q, tiempo, cadenas=None, semilla=0, cbar=10.0, lmax=10.0, blink=0.01,
        t0_rel=0.5, tf_rel=0.005, rvnd=False, granular_k="auto", k_rec="auto", epoca=None, sync=2,
        lexico_rutas=False, max_rutas=None, extra_rutas=None, traza=None, t_ref=None):
    """ILS-1 con `cadenas` en paralelo (por defecto, los hilos numba), durante `tiempo` segundos.

    iniciales: lista de soluciones de partida (rutas [0,...,0]); se reparten entre las cadenas.
    Recocido: T(t) = T0·(Tf/T0)^(t/tiempo), con T0 = t0_rel·arista media y Tf = tf_rel·arista media.
    SISR: cbar clientes quitados de media, cuerdas de hasta lmax; blink = prob. de saltar un hueco.
    rvnd: orden de operadores aleatorio en cada VND. granular_k: filtro granular de la VND ("auto" =
    VND_GRANULAR_K si n >= ILS_GRANULAR_DESDE). k_rec: reinserción mirando sólo las rutas de los k vecinos
    ("auto" = 30 si n >= ILS_KREC_DESDE, si no todas las rutas).
    Cada `epoca` segundos se sincroniza: cada `sync` épocas, la mitad peor de las cadenas reinicia
    desde la mejor solución global. lexico_rutas: acepta y guarda según (nº de rutas, coste).
    Devuelve (mejor solución, coste, info) con info['por_cadena'] = [(coste, rutas)] y traza."""
    t_start = time.perf_counter()
    D = _as_D(D)
    n = D.shape[0]
    dem_f = np.ascontiguousarray(dem, dtype=np.float64)
    cadenas = cadenas or numba.get_num_threads()
    if granular_k == "auto":
        gk = cfg.VND_GRANULAR_K if n >= cfg.ILS_GRANULAR_DESDE else None
    else:
        gk = None if granular_k is None else int(granular_k)
    use_nn = gk is not None
    nn_v = _knn_por_bloques(D, gk, excluir_deposito=True) if use_nn else np.zeros((1, 1), np.int64)
    kv = nn_v.shape[1] if use_nn else 0
    nn_r = _knn_por_bloques(D, min(n - 2, 60), excluir_deposito=True)
    if k_rec == "auto":
        k_rec = 30 if n >= cfg.ILS_KREC_DESDE else 0
    k_rec = min(int(k_rec), nn_r.shape[1])
    W = _ancho(dem, Q)
    R0 = max(len(s) for s in iniciales)
    extra = extra_rutas if extra_rutas is not None else max(3, R0 // 10)
    ch = [_Cadena(iniciales[k % len(iniciales)], D, dem_f, Q, W, extra, use_nn, nn_v, kv)
          for k in range(cadenas)]
    max_r = [max_rutas if max_rutas is not None else c.rt.shape[0] for c in ch]
    if lexico_rutas:
        max_r = [int(c.alive.sum()) for c in ch]
    ae = np.mean([c.coste for c in ch]) / max(1, n - 1 + R0)          # arista media
    T0, Tf = t0_rel * ae, tf_rel * ae
    t_ini = time.perf_counter()
    t_fin = t_start + tiempo
    epoca = epoca or max(0.2, min(2.0, (t_fin - t_ini) / 20))
    traza = traza if traza is not None else []
    t_ref = t_start if t_ref is None else t_ref
    nep = 0

    def correr(k, plazo):
        c = ch[k]
        r = _ils_cadena(c.rt, c.ln, c.ld, c.route_of, c.alive, c.st_in, c.st_pr, c.k_i, c.k_v, c.nmov, c.dirty,
                        c.counts, c.mejor_rt, c.mejor_ln, c.mejor_alive, D, dem_f, float(Q), nn_r, nn_r, k_rec,
                        use_nn, nn_v, kv, c.coste, c.mejor_coste, T0, Tf, t_ini, t_fin, plazo, 1 << 40,
                        float(cbar), float(lmax), float(blink), bool(rvnd),
                        int(np.random.SeedSequence([semilla, k, nep]).generate_state(1)[0] >> 1),
                        int(max_r[k]), bool(lexico_rutas))
        it, c.coste, mc, _, mej = r
        c.iter += it
        c.sin_mejora = 0 if mc < c.mejor_coste - 1e-9 else c.sin_mejora + 1
        c.mejor_coste = mc
        return it

    clave = (lambda c: (int((c.mejor_alive & (c.mejor_ln > 0)).sum()), c.mejor_coste)) if lexico_rutas else \
        (lambda c: (0, c.mejor_coste))
    with ThreadPoolExecutor(cadenas) as ex:
        while time.perf_counter() < t_fin - 1e-3:
            plazo = min(t_fin, time.perf_counter() + epoca)
            list(ex.map(lambda k: correr(k, plazo), range(cadenas)))
            nep += 1
            mejor = min(ch, key=clave)
            traza.append(dict(t=time.perf_counter() - t_ref, coste=mejor.mejor_coste,
                              rutas=int((mejor.mejor_alive & (mejor.mejor_ln > 0)).sum()),
                              iter=int(sum(c.iter for c in ch))))
            if sync and nep % sync == 0 and cadenas > 1 and time.perf_counter() < t_fin - epoca / 2:
                orden = sorted(range(cadenas), key=lambda k: clave(ch[k]))
                sol = mejor.rutas()
                for k in orden[(cadenas + 1) // 2:]:
                    nueva = _Cadena(sol, D, dem_f, Q, W, extra, use_nn, nn_v, kv)
                    nueva.iter = ch[k].iter
                    ch[k] = nueva
                    if lexico_rutas:
                        max_r[k] = int(nueva.alive.sum())
    mejor = min(ch, key=clave)
    sol = mejor.rutas()
    coste = float(routes_cost(sol, D))
    info = dict(por_cadena=[(float(routes_cost(c.rutas(), D)), c.rutas()) for c in ch], traza=traza,
                iteraciones=int(sum(c.iter for c in ch)), cadenas=cadenas, epocas=nep, T0=T0, Tf=Tf,
                tiempo=time.perf_counter() - t_start)
    return sol, coste, info
