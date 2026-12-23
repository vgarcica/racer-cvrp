# -*- coding: utf-8 -*-
"""Estado de rutas en listas enlazadas y mejor inserción (núcleo común de RAC y RACER).

D se lee en float64 aunque esté guardada en float32. _best_position_full lee la fila D[v]
(D simétrica, ver _exigir_simetrica): mismo resultado, menos fallos de caché."""
import numpy as np
from numba import njit
from .config import INF
from .utils import _dist_nb, _knn_coords

@njit(cache=True)
def _best_position_full(v, dv, order, R, skip, first, succ, load, Q, D):
    """Escaneo completo, mismo orden que el original: rutas en orden de lista,
    posiciones de principio a fin; desempate = primera encontrada (estricto <)."""
    best = INF
    br = -1
    bp = -1
    for k in range(R):
        r = order[k]
        if r == skip:
            continue
        if load[r] + dv > Q:
            continue
        p = 0
        s = first[r]
        Dv = D[v]          # D simétrica: D[p, v] == D[v, p]; la fila v es contigua y queda en caché
        while True:
            c = np.float64(Dv[p]) + np.float64(Dv[s]) - np.float64(D[p, s])
            if c < best:
                best = c
                br = r
                bp = p
            if s == 0:
                break
            p = s
            s = succ[s]
    return (best, br, bp)


@njit(cache=True)
def _best_position_granular(v, dv, skip, first, last, succ, pred, route_of, alive, load, Q, D, nn, k_nn, order, R):
    """Vecindario granular: sólo arcos adyacentes a los k vecinos más cercanos de v
    (y arcos del depósito si el depósito está entre ellos). Si no hay hueco factible,
    vuelve al escaneo completo."""
    c, r, p, fb = _best_position_granular_fb(v, dv, skip, first, last, succ, pred, route_of, alive, load, Q, D,
                                             nn, k_nn, order, R)
    return (c, r, p)


@njit(cache=True)
def _best_position_granular_fb(v, dv, skip, first, last, succ, pred, route_of, alive, load, Q, D, nn, k_nn, order, R):
    """Como _best_position_granular y además fb = True si no hubo hueco granular factible y se usó el
    escaneo completo de respaldo (lo necesita la regla de invalidación I3 de RACER)."""
    best = INF
    br = -1
    bp = -1
    for t in range(k_nn):
        u = nn[v, t]
        if u == 0:
            for kk in range(R):
                r = order[kk]
                if r == skip or load[r] + dv > Q:
                    continue
                s = first[r]
                c = np.float64(D[0, v]) + np.float64(D[v, s]) - np.float64(D[0, s])
                if c < best:
                    best = c
                    br = r
                    bp = 0
                p = last[r]
                c = np.float64(D[p, v]) + np.float64(D[v, 0]) - np.float64(D[p, 0])
                if c < best:
                    best = c
                    br = r
                    bp = p
            continue
        r = route_of[u]
        if r == skip or r < 0 or (not alive[r]) or (load[r] + dv > Q):
            continue
        p = pred[u]
        c = np.float64(D[p, v]) + np.float64(D[v, u]) - np.float64(D[p, u])
        if c < best:
            best = c
            br = r
            bp = p
        s = succ[u]
        c = np.float64(D[u, v]) + np.float64(D[v, s]) - np.float64(D[u, s])
        if c < best:
            best = c
            br = r
            bp = u
    if br < 0:
        c, r, p = _best_position_full(v, dv, order, R, skip, first, succ, load, Q, D)
        return (c, r, p, True)
    return (best, br, bp, False)


@njit(cache=True)
def _insert(v, r, p, first, last, succ, pred, route_of, load, size, dem):
    s = first[r] if p == 0 else succ[p]
    pred[v] = p
    succ[v] = s
    if p == 0:
        first[r] = v
    else:
        succ[p] = v
    if s == 0:
        last[r] = v
    else:
        pred[s] = v
    route_of[v] = r
    load[r] += dem[v]
    size[r] += 1


@njit(cache=True)
def _unlink(v, first, last, succ, pred, route_of, load, size, dem):
    r = route_of[v]
    p = pred[v]
    s = succ[v]
    if p == 0:
        first[r] = s
    else:
        succ[p] = s
    if s == 0:
        last[r] = p
    else:
        pred[s] = p
    load[r] -= dem[v]
    size[r] -= 1


@njit(cache=True)
def _best_position_full_d(v, dv, order, R, skip, first, succ, load, Q, D, xy, d_mode):
    """Escaneo completo con soporte dual (d_mode=0: D[v] en caché; d_mode>0: coordenadas al vuelo)."""
    best = INF
    br = -1
    bp = -1
    if d_mode == 0:
        Dv = D[v]
        for k in range(R):
            r = order[k]
            if r == skip or load[r] + dv > Q:
                continue
            p = 0
            s = first[r]
            d_vp = np.float64(Dv[0])
            while True:
                d_vs = np.float64(Dv[s])
                c = d_vp + d_vs - np.float64(D[p, s])
                if c < best:
                    best = c
                    br = r
                    bp = p
                if s == 0:
                    break
                p = s
                d_vp = d_vs
                s = succ[s]
        return (best, br, bp)
    for k in range(R):
        r = order[k]
        if r == skip or load[r] + dv > Q:
            continue
        p = 0
        s = first[r]
        while True:
            c = _dist_nb(p, v, D, xy, d_mode) + _dist_nb(v, s, D, xy, d_mode) - _dist_nb(p, s, D, xy, d_mode)
            if c < best:
                best = c
                br = r
                bp = p
            if s == 0:
                break
            p = s
            s = succ[s]
    return (best, br, bp)


@njit(cache=True)
def _best_position_granular_fb_d(v, dv, skip, first, last, succ, pred, route_of, alive, load, Q,
                                 D, xy, d_mode, nn, k_nn, order, R):
    """Como _best_position_granular_fb pero soportando D densa (d_mode=0) o coordenadas (d_mode>0)."""
    if d_mode == 0:
        return _best_position_granular_fb(v, dv, skip, first, last, succ, pred, route_of, alive, load, Q,
                                          D, nn, k_nn, order, R)
    best = INF
    br = -1
    bp = -1
    for t in range(k_nn):
        u = nn[v, t]
        if u == 0:
            d0v = _dist_nb(0, v, D, xy, d_mode)
            for kk in range(R):
                r = order[kk]
                if r == skip or load[r] + dv > Q:
                    continue
                s = first[r]
                c = d0v + _dist_nb(v, s, D, xy, d_mode) - _dist_nb(0, s, D, xy, d_mode)
                if c < best:
                    best = c
                    br = r
                    bp = 0
                p = last[r]
                c = _dist_nb(p, v, D, xy, d_mode) + d0v - _dist_nb(p, 0, D, xy, d_mode)
                if c < best:
                    best = c
                    br = r
                    bp = p
            continue
        r = route_of[u]
        if r == skip or r < 0 or (not alive[r]) or (load[r] + dv > Q):
            continue
        duv = _dist_nb(v, u, D, xy, d_mode)
        p = pred[u]
        c = _dist_nb(p, v, D, xy, d_mode) + duv - _dist_nb(p, u, D, xy, d_mode)
        if c < best:
            best = c
            br = r
            bp = p
        s = succ[u]
        c = duv + _dist_nb(v, s, D, xy, d_mode) - _dist_nb(u, s, D, xy, d_mode)
        if c < best:
            best = c
            br = r
            bp = u
    if br < 0:
        c, r, p = _best_position_full_d(v, dv, order, R, skip, first, succ, load, Q, D, xy, d_mode)
        return (c, r, p, True)
    return (best, br, bp, False)


@njit(cache=True)
def _route_cost_d(r, first, succ, D, xy, d_mode):
    if d_mode == 0:
        return _route_cost(r, first, succ, D)
    c = 0.0
    p = 0
    s = first[r]
    while s != 0:
        c += _dist_nb(p, s, D, xy, d_mode)
        p = s
        s = succ[s]
    return c + _dist_nb(p, 0, D, xy, d_mode)


@njit(cache=True)
def _route_cost(r, first, succ, D):
    c = 0.0
    p = 0
    s = first[r]
    while s != 0:
        c += np.float64(D[p, s])
        p = s
        s = succ[s]
    return c + np.float64(D[p, 0])


_SIMETRICA = {}


def _exigir_simetrica(D):
    """_best_position_full lee D[v, p] en lugar de D[p, v]: exige D simétrica (comprobado una vez)."""
    D = np.asarray(D)
    clave = (D.__array_interface__['data'][0], D.shape, D.dtype.str)
    if clave not in _SIMETRICA:
        _SIMETRICA[clave] = bool(np.array_equal(D, D.T))
    if not _SIMETRICA[clave]:
        raise ValueError("RACER/RAC asumen una matriz de distancias simétrica (CVRP simétrico).")


def _state_from_routes(routes, n, dem):
    R = len(routes)
    first = np.zeros(R, np.int64); last = np.zeros(R, np.int64)
    load = np.zeros(R, np.int64); size = np.zeros(R, np.int64)
    succ = np.zeros(n, np.int64); pred = np.zeros(n, np.int64)
    route_of = np.full(n, -1, np.int64)
    for r, rt in enumerate(routes):
        cust = [v for v in rt if v != 0]
        for k, v in enumerate(cust):
            pred[v] = cust[k - 1] if k > 0 else 0
            succ[v] = cust[k + 1] if k + 1 < len(cust) else 0
            route_of[v] = r
        first[r] = cust[0] if cust else 0
        last[r] = cust[-1] if cust else 0
        load[r] = int(sum(dem[v] for v in cust))
        size[r] = len(cust)
    return first, last, succ, pred, route_of, load, size


def _routes_list(order, first, succ):
    out = []
    for r in order:
        rt = [0]
        s = first[r]
        while s != 0:
            rt.append(int(s)); s = succ[s]
        rt.append(0)
        out.append(rt)
    return out


def knn_matrix(D, k, coords=None, ewt="EUC_2D"):
    """Top-k exacto por (distancia, ID), sin cache y con temporales por fila.
    Usa cKDTree O(n log n) si D es None o si hay coordenadas EUC_2D/CEIL_2D con n >= 512."""
    ew = str(ewt or "").upper()
    if D is None:
        return _knn_coords(coords, k, ewt=ewt, excluir_deposito=False)
    n = D.shape[0]
    if coords is not None and ew in ("EUC_2D", "CEIL_2D") and n >= 512:
        return _knn_coords(coords, k, ewt=ew, excluir_deposito=False)
    k = min(int(k), n - 1)
    if k < 1:
        raise ValueError("k debe ser positivo y debe existir al menos un vecino")
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        row = np.asarray(D[i], dtype=np.float64).copy()
        row[i] = np.inf
        if k == n - 1:
            selected = np.flatnonzero(np.arange(n) != i)
        else:
            cutoff = np.partition(row, k - 1)[k - 1]
            lower = np.flatnonzero(row < cutoff)
            tied = np.flatnonzero(row == cutoff)
            selected = np.concatenate((lower, tied[:k - lower.size]))
        order = np.lexsort((selected, row[selected]))
        out[i] = selected[order]
    return out
