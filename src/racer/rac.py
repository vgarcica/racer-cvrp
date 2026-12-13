# -*- coding: utf-8 -*-
"""RAC (Route Absorption Construction): referencia exhaustiva. En cada iteración se evalúan TODAS las
rutas candidatas (eliminar la ruta y reinsertar sus clientes por inserción más barata secuencial en las
demás) y se acepta la de menor Δ de coste. RACER (lazy.py) produce exactamente la misma trayectoria
re-evaluando sólo los candidatos afectados."""
import random
import time
import numpy as np
from numba import njit, prange
from .config import INF
from .instances import check_solution
from .linked import (_best_position_full, _best_position_granular, _insert, _unlink, _route_cost,
                     _state_from_routes, _routes_list, knn_matrix, _exigir_simetrica)


@njit(cache=True)
def _eval_candidate(ri, seq, m, order, R, first, last, succ, pred, route_of, alive,
                    load, size, dem, Q, D, nn, k_nn, granular, ins_buf):
    """Elimina la ruta ri e inserta sus m clientes (en el orden seq) en el resto.
    Modifica el estado; devuelve (ok, delta, n_insertados). El llamador deshace."""
    delta = -_route_cost(ri, first, succ, D)
    for t in range(m):
        v = seq[t]
        dv = dem[v]
        if granular:
            c, r, p = _best_position_granular(v, dv, ri, first, last, succ, pred, route_of,
                                              alive, load, Q, D, nn, k_nn, order, R)
        else:
            c, r, p = _best_position_full(v, dv, order, R, ri, first, succ, load, Q, D)
        if r < 0:
            return False, INF, t
        _insert(v, r, p, first, last, succ, pred, route_of, load, size, dem)
        ins_buf[t] = v
        delta += c
    return True, delta, m


@njit(parallel=True, cache=True)
def eval_candidates(cand, seq_flat, seq_ptr, order, R, first, last, succ, pred,
                    route_of, alive, load, size, dem, Q, D, nn, k_nn, granular, n_chunks):
    """Evalúa en paralelo la eliminación de cada ruta de `cand`.
    Cada bloque trabaja sobre su propia copia del estado y deshace tras cada candidato."""
    nc = cand.shape[0]
    out_ok = np.zeros(nc, dtype=np.bool_)
    out_delta = np.full(nc, INF)
    chunk = (nc + n_chunks - 1) // n_chunks
    for b in prange(n_chunks):
        lo = b * chunk
        hi = min(nc, lo + chunk)
        if lo >= hi:
            continue
        f_ = first.copy(); l_ = last.copy(); su = succ.copy(); pr = pred.copy()
        ro = route_of.copy(); ld = load.copy(); sz = size.copy()
        ins_buf = np.empty(seq_flat.shape[0] + 1, dtype=np.int64)
        sv_s = np.empty(seq_flat.shape[0] + 1, dtype=np.int64)
        sv_p = np.empty(seq_flat.shape[0] + 1, dtype=np.int64)
        for c in range(lo, hi):
            ri = cand[c]
            a = seq_ptr[c]
            m = seq_ptr[c + 1] - a
            seq = seq_flat[a:a + m]
            # guardar enlaces de los nodos de ri (se sobreescriben al insertarlos)
            for t in range(m):
                sv_s[t] = su[seq[t]]
                sv_p[t] = pr[seq[t]]
            ok, d, k = _eval_candidate(ri, seq, m, order, R, f_, l_, su, pr, ro, alive,
                                       ld, sz, dem, Q, D, nn, k_nn, granular, ins_buf)
            out_ok[c] = ok
            out_delta[c] = d
            # deshacer en orden inverso
            for t in range(k - 1, -1, -1):
                _unlink(ins_buf[t], f_, l_, su, pr, ro, ld, sz, dem)
            for t in range(m):
                su[seq[t]] = sv_s[t]
                pr[seq[t]] = sv_p[t]
                ro[seq[t]] = ri
    return out_ok, out_delta


@njit(cache=True)
def apply_candidate(ri, seq, order, R, first, last, succ, pred, route_of, alive,
                    load, size, dem, Q, D, nn, k_nn, granular):
    m = seq.shape[0]
    ins_buf = np.empty(m + 1, dtype=np.int64)
    ok, d, k = _eval_candidate(ri, seq, m, order, R, first, last, succ, pred, route_of,
                               alive, load, size, dem, Q, D, nn, k_nn, granular, ins_buf)
    alive[ri] = False
    first[ri] = 0; last[ri] = 0; load[ri] = 0; size[ri] = 0
    return ok, d


def reduce_routes(D, demand, Q, routes=None, seed=None, best_of=None,
                  granular_k=None, fallback_full=True, shuffle=None,
                  n_chunks=None, track_best_cost=False, verbose=False):
    """Heurística constructiva por eliminación de rutas (versión corregida).

    Cada iteración: para cada ruta candidata, se elimina y se reinsertan sus clientes
    por inserción más barata secuencial en el resto de rutas; se acepta la
    eliminación de menor coste total. Termina cuando ninguna ruta puede eliminarse.

    Parámetros principales
    - best_of: None (todas), int, o callable(n_nodes, n_routes, it) -> int|None (como el original).
    - seed: semilla local (random.Random): NO toca el estado global.
    - shuffle: barajar el orden de reinserción. Por defecto = (seed is not None), igual que el original.
    - granular_k: None = escaneo completo (equivalente al original). Entero k = vecindario granular.
    - fallback_full: si la muestra best_of no produce ninguna eliminación factible,
      evalúa el resto antes de parar (el original paraba prematuramente).
    - track_best_cost: devuelve además la solución de menor coste vista en la trayectoria.
    """
    D = np.asarray(D)
    if D.dtype not in (np.dtype("float32"), np.dtype("float64")):
        D = D.astype(np.float64)
    D = np.ascontiguousarray(D)
    _exigir_simetrica(D)
    dem = np.ascontiguousarray(demand, dtype=np.int64)
    n = D.shape[0]
    if routes is None:
        routes = [[0, j, 0] for j in range(1, n)]
    ok, errs = check_solution(routes, dem, Q)
    if not ok:
        raise ValueError(f'Solución inicial no factible: {errs}')
    rng = random.Random(seed)
    if shuffle is None:
        shuffle = seed is not None
    first, last, succ, pred, route_of, load, size = _state_from_routes(routes, n, dem)
    Rtot = len(routes)
    alive = np.ones(Rtot, dtype=np.bool_)
    order_list = list(range(Rtot))
    granular = granular_k is not None
    nn = knn_matrix(D, granular_k) if granular else np.zeros((1, 1), np.int64)
    k_nn = nn.shape[1] if granular else 0
    if n_chunks is None:
        import numba
        n_chunks = numba.get_num_threads() * 4
    cost = sum(_route_cost(r, first, succ, D) for r in range(Rtot))
    initial_nodes = int(sum(size))
    trajectory = [(Rtot, cost)]
    best_snapshot = (cost, _routes_list(order_list, first, succ)) if track_best_cost else None
    it = 0
    t0 = time.time()
    while True:
        R = len(order_list)
        if R <= 1:
            break
        bf = best_of(initial_nodes, R, it) if callable(best_of) else best_of
        bf = max(1, min(bf, R)) if isinstance(bf, int) and not isinstance(bf, bool) else None
        pos_idx = list(range(R))
        if bf is not None and bf < R:
            pos_idx = rng.sample(pos_idx, bf)
        order = np.array(order_list, dtype=np.int64)

        def build(pidx):
            cand = np.array([order_list[i] for i in pidx], dtype=np.int64)
            seqs, ptr = [], [0]
            for r in cand:
                s = []
                x = first[r]
                while x != 0:
                    s.append(int(x)); x = succ[x]
                if shuffle and len(s) > 1:
                    rng.shuffle(s)
                seqs.extend(s); ptr.append(len(seqs))
            return cand, np.array(seqs, dtype=np.int64), np.array(ptr, dtype=np.int64)

        cand, seq_flat, seq_ptr = build(pos_idx)
        okv, dv = eval_candidates(cand, seq_flat, seq_ptr, order, R, first, last, succ, pred,
                                  route_of, alive, load, size, dem, Q, D, nn, k_nn,
                                  granular, n_chunks)
        if not okv.any() and fallback_full and len(pos_idx) < R:
            rest = [i for i in range(R) if i not in set(pos_idx)]
            cand, seq_flat, seq_ptr = build(rest)
            okv, dv = eval_candidates(cand, seq_flat, seq_ptr, order, R, first, last, succ, pred,
                                      route_of, alive, load, size, dem, Q, D, nn, k_nn,
                                      granular, n_chunks)
        if not okv.any():
            break
        dv = np.where(okv, dv, np.inf)
        c = int(np.argmin(dv))             # primer mínimo, como min() del original
        ri = int(cand[c])
        seq = seq_flat[seq_ptr[c]:seq_ptr[c + 1]].copy()
        ok_apply, d = apply_candidate(ri, seq, order, R, first, last, succ, pred, route_of,
                                      alive, load, size, dem, Q, D, nn, k_nn, granular)
        assert ok_apply
        cost += d
        order_list.remove(ri)
        trajectory.append((len(order_list), cost))
        if track_best_cost and cost < best_snapshot[0] - 1e-9:
            best_snapshot = (cost, _routes_list(order_list, first, succ))
        if verbose:
            print(f'[it {it}] rutas={len(order_list)} coste={cost:.0f} '
                  f'(candidatos={len(cand)}, {time.time() - t0:.2f}s)')
        it += 1
    sol = _routes_list(order_list, first, succ)
    info = dict(trajectory=trajectory, iterations=it, time=time.time() - t0)
    if track_best_cost:
        info['best_cost_solution'] = best_snapshot
    return sol, float(cost), info
