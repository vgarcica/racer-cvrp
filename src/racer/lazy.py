# -*- coding: utf-8 -*-
"""RACER (Route Absorption Construction with Efficient Re-evaluation): RAC con re-evaluación selectiva
(lazy) de los candidatos. Modo exacto = misma trayectoria que RAC; recompute_all=True = RAC-control
(recalcula todos los candidatos con el mismo código). Políticas de reinserción: más barata
("original"), regret-k ("regret") y Rregret-k (reduce_routes_rregret: tramos al azar).

Rendimiento: bloques paralelos con copias privadas del estado que se sincronizan de forma incremental
(sólo la ruta eliminada y las rutas modificadas)."""
import time
import numpy as np
from numba import njit, prange
from .config import INF
from .instances import check_solution, routes_cost
from .utils import _dist_args, _dist_nb
from .linked import (_best_position_full_d, _best_position_granular_fb_d, _insert, _unlink, _route_cost_d,
                     _state_from_routes, _routes_list, knn_matrix, _exigir_simetrica)


@njit(cache=True)
def _build_rev_knn(nn, n, k_nn):
    """Grafo inverso CSR de vecinos: rev_idx[rev_off[u]:rev_off[u+1]] contiene todos los clientes x >= 1
    que tienen a u entre sus k_nn vecinos (u = 0 da los clientes con el depósito como vecino)."""
    deg = np.zeros(n, dtype=np.int64)
    for x in range(1, n):
        for t in range(k_nn):
            deg[nn[x, t]] += 1
    rev_off = np.zeros(n + 1, dtype=np.int64)
    for u in range(n):
        rev_off[u + 1] = rev_off[u] + deg[u]
    rev_idx = np.empty(rev_off[n], dtype=np.int64)
    cur = rev_off[:n].copy()
    for x in range(1, n):
        for t in range(k_nn):
            u = nn[x, t]
            rev_idx[cur[u]] = x
            cur[u] += 1
    return rev_off, rev_idx


@njit(cache=True)
def _pl_detach(x, pl_cur, pl_head, pl_prev, pl_next):
    rc = pl_cur[x]
    if rc >= 0:
        p = pl_prev[x]
        s = pl_next[x]
        if p >= 0:
            pl_next[p] = s
        else:
            pl_head[rc] = s
        if s >= 0:
            pl_prev[s] = p
        pl_cur[x] = -1
        pl_prev[x] = -1
        pl_next[x] = -1


@njit(cache=True)
def _pl_attach(x, rc, pl_cur, pl_head, pl_prev, pl_next):
    if rc >= 0:
        h = pl_head[rc]
        pl_prev[x] = -1
        pl_next[x] = h
        if h >= 0:
            pl_prev[h] = x
        pl_head[rc] = x
        pl_cur[x] = rc


@njit(cache=True)
def _full_add(x, full_list, full_pos, n_full):
    if full_pos[x] < 0:
        full_pos[x] = n_full
        full_list[n_full] = x
        n_full += 1
    return n_full


@njit(cache=True)
def _full_rem(x, full_list, full_pos, n_full):
    p = full_pos[x]
    if p >= 0:
        n_full -= 1
        last_x = full_list[n_full]
        if p != n_full:
            full_list[p] = last_x
            full_pos[last_x] = p
        full_pos[x] = -1
    return n_full


@njit(cache=True)
def _invalidate_granular_fast(rb, S, nS, first, last, succ, pred, route_of, alive, load, dem, Q,
                              D, xy, d_mode, dirty, plan_route, plan_cost, used_full,
                              pl_head, pl_next, rev_off, rev_idx, full_list, n_full,
                              arc_p, arc_q, arc_r):
    """Invalidación exacta en modo granular (sin regret) en O(|S|·L·k_nn) usando grafo inverso CSR."""
    for s in range(nS):
        dirty[S[s]] = True
    # 1) Candidatos cuyo plan usaba rb o una ruta de S
    x = pl_head[rb]
    while x >= 0:
        rx = route_of[x]
        if rx >= 0 and alive[rx]:
            dirty[rx] = True
        x = pl_next[x]
    for s in range(nS):
        x = pl_head[S[s]]
        while x >= 0:
            rx = route_of[x]
            if rx >= 0 and alive[rx]:
                dirty[rx] = True
            x = pl_next[x]
    # 2) Huecos granulares nuevos en S (y regla I3) mediante rev_knn
    if d_mode == 0:
        for s in range(nS):
            rr = S[s]
            lr = load[rr]
            u = first[rr]
            while u != 0:
                pp = pred[u]
                qq = succ[u]
                d_pu = np.float64(D[pp, u])
                d_uq = np.float64(D[u, qq])
                for idx_r in range(rev_off[u], rev_off[u + 1]):
                    x = rev_idx[idx_r]
                    rx = route_of[x]
                    if rx < 0 or dirty[rx] or plan_route[x] < 0:
                        continue
                    if lr + dem[x] > Q:
                        continue
                    if used_full[x]:
                        dirty[rx] = True
                        continue
                    pc = plan_cost[x]
                    dxu = np.float64(D[x, u])
                    if (np.float64(D[pp, x]) + dxu - d_pu <= pc or
                            dxu + np.float64(D[x, qq]) - d_uq <= pc):
                        dirty[rx] = True
                u = qq
            q0 = first[rr]
            p0 = last[rr]
            d_0q = np.float64(D[0, q0])
            d_p0 = np.float64(D[p0, 0])
            for idx_r in range(rev_off[0], rev_off[1]):
                x = rev_idx[idx_r]
                rx = route_of[x]
                if rx < 0 or dirty[rx] or plan_route[x] < 0:
                    continue
                if lr + dem[x] > Q:
                    continue
                if used_full[x]:
                    dirty[rx] = True
                    continue
                pc = plan_cost[x]
                d0x = np.float64(D[0, x])
                if (d0x + np.float64(D[x, q0]) - d_0q <= pc or
                        np.float64(D[p0, x]) + d0x - d_p0 <= pc):
                    dirty[rx] = True
    else:
        for s in range(nS):
            rr = S[s]
            lr = load[rr]
            u = first[rr]
            while u != 0:
                pp = pred[u]
                qq = succ[u]
                d_pu = _dist_nb(pp, u, D, xy, d_mode)
                d_uq = _dist_nb(u, qq, D, xy, d_mode)
                for idx_r in range(rev_off[u], rev_off[u + 1]):
                    x = rev_idx[idx_r]
                    rx = route_of[x]
                    if rx < 0 or dirty[rx] or plan_route[x] < 0:
                        continue
                    if lr + dem[x] > Q:
                        continue
                    if used_full[x]:
                        dirty[rx] = True
                        continue
                    pc = plan_cost[x]
                    dxu = _dist_nb(x, u, D, xy, d_mode)
                    if (_dist_nb(pp, x, D, xy, d_mode) + dxu - d_pu <= pc or
                            dxu + _dist_nb(x, qq, D, xy, d_mode) - d_uq <= pc):
                        dirty[rx] = True
                u = qq
            # Arcos del depósito de rr para clientes con el depósito entre sus k_nn vecinos
            q0 = first[rr]
            p0 = last[rr]
            d_0q = _dist_nb(0, q0, D, xy, d_mode)
            d_p0 = _dist_nb(p0, 0, D, xy, d_mode)
            for idx_r in range(rev_off[0], rev_off[1]):
                x = rev_idx[idx_r]
                rx = route_of[x]
                if rx < 0 or dirty[rx] or plan_route[x] < 0:
                    continue
                if lr + dem[x] > Q:
                    continue
                if used_full[x]:
                    dirty[rx] = True
                    continue
                pc = plan_cost[x]
                d0x = _dist_nb(0, x, D, xy, d_mode)
                if (d0x + _dist_nb(x, q0, D, xy, d_mode) - d_0q <= pc or
                        _dist_nb(p0, x, D, xy, d_mode) + d0x - d_p0 <= pc):
                    dirty[rx] = True
    # 3) Clientes con respaldo completo (used_full=True, infrecuente): comprobar arcos de S
    if n_full > 0:
        na = 0
        for s in range(nS):
            r = S[s]
            p = 0
            q = first[r]
            while True:
                arc_p[na] = p
                arc_q[na] = q
                arc_r[na] = r
                na += 1
                if q == 0:
                    break
                p = q
                q = succ[q]
        for fi in range(n_full):
            x = full_list[fi]
            rx = route_of[x]
            if rx < 0 or dirty[rx] or plan_route[x] < 0:
                continue
            dv = dem[x]
            pc = plan_cost[x]
            for a in range(na):
                rr = arc_r[a]
                if load[rr] + dv > Q:
                    continue
                pp = arc_p[a]
                qq = arc_q[a]
                if _dist_nb(pp, x, D, xy, d_mode) + _dist_nb(x, qq, D, xy, d_mode) - _dist_nb(pp, qq, D, xy, d_mode) <= pc:
                    dirty[rx] = True
                    break


@njit(cache=True)
def _eval_rec(ri, seq, m, order, R, first, last, succ, pred, route_of, alive, load, size,
              dem, Q, D, xy, d_mode, nn, k_nn, granular, ins_buf, plan_route, plan_cost, used_full):
    """Como _eval_candidate pero guarda el 'plan' (ruta destino y coste de cada inserción).
    plan_route[v] = -2 marca el cliente donde falló y los siguientes. used_full[v] = True si v no tuvo
    hueco granular factible y se insertó con el escaneo completo de respaldo (regla I3)."""
    delta = -_route_cost_d(ri, first, succ, D, xy, d_mode)
    for t in range(m):
        v = seq[t]
        dv = dem[v]
        if granular:
            c, r, p, fb = _best_position_granular_fb_d(v, dv, ri, first, last, succ, pred, route_of,
                                                       alive, load, Q, D, xy, d_mode, nn, k_nn, order, R)
            used_full[v] = fb
        else:
            c, r, p = _best_position_full_d(v, dv, order, R, ri, first, succ, load, Q, D, xy, d_mode)
        if r < 0:
            for u in range(t, m):
                plan_route[seq[u]] = -2
            return False, INF, t
        plan_route[v] = r
        plan_cost[v] = c
        _insert(v, r, p, first, last, succ, pred, route_of, load, size, dem)
        ins_buf[t] = v
        delta += c
    return True, delta, m


@njit(cache=True)
def _route_val_full(u, t, first, succ, load, dem, Q, D, xy, d_mode):
    """Mejor hueco de u en la ruta t (escaneo completo; desempate: primer hueco
    desde el depósito, < estricto). (INF, -1) si no cabe por capacidad."""
    if load[t] + dem[u] > Q:
        return (INF, -1)
    best = INF
    bp = -1
    p = 0
    s = first[t]
    while True:
        c = _dist_nb(p, u, D, xy, d_mode) + _dist_nb(u, s, D, xy, d_mode) - _dist_nb(p, s, D, xy, d_mode)
        if c < best:
            best = c
            bp = p
        if s == 0:
            break
        p = s
        s = succ[s]
    return (best, bp)


@njit(cache=True)
def _route_val_gran(u, t, first, last, succ, pred, route_of, load, dem, Q, D, xy, d_mode, nn, k_nn):
    """Mejor hueco de u en la ruta t restringido a los huecos adyacentes a sus k vecinos
    (y a los arcos del depósito si el depósito es vecino). Orden de examen = orden de nn;
    desempate < estricto."""
    if load[t] + dem[u] > Q:
        return (INF, -1)
    best = INF
    bp = -1
    for q in range(k_nn):
        w = nn[u, q]
        if w == 0:
            d0u = _dist_nb(0, u, D, xy, d_mode)
            s = first[t]
            c = d0u + _dist_nb(u, s, D, xy, d_mode) - _dist_nb(0, s, D, xy, d_mode)
            if c < best:
                best = c
                bp = 0
            p = last[t]
            c = _dist_nb(p, u, D, xy, d_mode) + d0u - _dist_nb(p, 0, D, xy, d_mode)
            if c < best:
                best = c
                bp = p
        elif route_of[w] == t:
            duw = _dist_nb(u, w, D, xy, d_mode)
            p = pred[w]
            c = _dist_nb(p, u, D, xy, d_mode) + duw - _dist_nb(p, w, D, xy, d_mode)
            if c < best:
                best = c
                bp = p
            s = succ[w]
            c = duw + _dist_nb(u, s, D, xy, d_mode) - _dist_nb(w, s, D, xy, d_mode)
            if c < best:
                best = c
                bp = w
    return (best, bp)


@njit(cache=True)
def _row_init(i, u, ri, full, order, R, posord, first, last, succ, pred, route_of, load,
              dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, val, vpos):
    """Fila i (cliente u): mejor inserción en cada ruta destino (índice = posición en order)."""
    for j in range(R):
        val[i, j] = INF
        vpos[i, j] = -1
    if full or has_dnn[u]:
        for j in range(R):
            t = order[j]
            if t == ri:
                continue
            if full:
                c, p = _route_val_full(u, t, first, succ, load, dem, Q, D, xy, d_mode)
            else:
                c, p = _route_val_gran(u, t, first, last, succ, pred, route_of, load,
                                       dem, Q, D, xy, d_mode, nn, k_nn)
            val[i, j] = c
            vpos[i, j] = p
    else:
        # sólo las rutas que contienen algún vecino (las demás no tienen huecos granulares)
        for q in range(k_nn):
            w = nn[u, q]
            if w == 0:
                continue
            t = route_of[w]
            if t < 0 or t == ri:
                continue
            j = posord[t]
            c, p = _route_val_gran(u, t, first, last, succ, pred, route_of, load,
                                   dem, Q, D, xy, d_mode, nn, k_nn)
            val[i, j] = c
            vpos[i, j] = p


@njit(cache=True)
def _topk_row(i, R, K, val, tkv, tkr):
    """Top-k de la fila i ordenado por (coste, posición en order). Devuelve nº de rutas
    factibles (exacto si < K; si >= K basta con saber que es >= K)."""
    for a in range(K):
        tkv[i, a] = INF
        tkr[i, a] = -1
    nf = 0
    for j in range(R):
        v = val[i, j]
        if v >= INF:
            continue
        nf += 1
        if v < tkv[i, K - 1]:
            a = K - 1
            while a > 0 and tkv[i, a - 1] > v:
                tkv[i, a] = tkv[i, a - 1]
                tkr[i, a] = tkr[i, a - 1]
                a -= 1
            tkv[i, a] = v
            tkr[i, a] = j
    return nf


@njit(cache=True)
def _eval_regret(ri, seq, m, order, R, posord, first, last, succ, pred, route_of, load,
                 size, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, granular, K, ins_buf,
                 plan_route, ck_max, used_full, val, vpos, tkv, tkr, nfv, pend, fullm):
    """Elimina la ruta ri y reinserta sus m clientes con regret-K (modifica el estado;
    el llamador deshace). Registra, para la invalidación selectiva:
      plan_route[u] : ruta donde se insertó u (-3 si no llegó a insertarse)
      ck_max[u]     : máximo, sobre los pasos en que u estuvo pendiente, de c_K(u)
                      (INF si en algún paso tuvo < K rutas factibles)
      used_full[u]  : u tuvo que recurrir al escaneo completo (sólo modo granular)
    Selección en cada paso (lexicográfica, determinista):
      1) min(nf, K) ascendente (los que tienen < K rutas factibles primero; nf=1 el primero)
      2) regret = Σ_{j=2..min(nf,K)} (c_j - c_1) descendente
      3) c_1 ascendente
      4) índice en la secuencia del candidato ascendente
    El cliente elegido va a su mejor ruta (desempate: posición en order) y mejor hueco."""
    delta = -_route_cost_d(ri, first, succ, D, xy, d_mode)
    for i in range(m):
        u = seq[i]
        pend[i] = True
        plan_route[u] = -3
        used_full[u] = False
        fullm[i] = not granular
        _row_init(i, u, ri, fullm[i], order, R, posord, first, last, succ, pred, route_of,
                  load, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, val, vpos)
        nfv[i] = _topk_row(i, R, K, val, tkv, tkr)
        if nfv[i] == 0 and not fullm[i]:          # fallback granular -> completo
            fullm[i] = True
            used_full[u] = True
            _row_init(i, u, ri, True, order, R, posord, first, last, succ, pred, route_of,
                      load, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, val, vpos)
            nfv[i] = _topk_row(i, R, K, val, tkv, tkr)
        ck_max[u] = tkv[i, K - 1] if nfv[i] >= K else INF
    for step in range(m):
        bi = -1
        bne = 0
        breg = 0.0
        bc1 = 0.0
        for i in range(m):
            if not pend[i]:
                continue
            if nfv[i] == 0:                         # cliente sin ruta factible: falla
                return False, INF, step
            ne = nfv[i] if nfv[i] < K else K
            c1 = tkv[i, 0]
            reg = 0.0
            for a in range(1, ne):
                reg += tkv[i, a] - c1
            if bi < 0 or ne < bne or (ne == bne and (reg > breg or (reg == breg and c1 < bc1))):
                bi = i
                bne = ne
                breg = reg
                bc1 = c1
        u = seq[bi]
        j = tkr[bi, 0]
        t = order[j]
        c = tkv[bi, 0]
        p = vpos[bi, j]
        _insert(u, t, p, first, last, succ, pred, route_of, load, size, dem)
        ins_buf[step] = u
        plan_route[u] = t
        delta += c
        pend[bi] = False
        # actualizar alternativas: sólo cambia la ruta t
        for i in range(m):
            if not pend[i]:
                continue
            w = seq[i]
            if fullm[i]:
                v, pp = _route_val_full(w, t, first, succ, load, dem, Q, D, xy, d_mode)
            else:
                v, pp = _route_val_gran(w, t, first, last, succ, pred, route_of, load,
                                        dem, Q, D, xy, d_mode, nn, k_nn)
            val[i, j] = v
            vpos[i, j] = pp
            need = nfv[i] < K or v <= tkv[i, K - 1]
            if not need:
                for a in range(K):
                    if tkr[i, a] == j:
                        need = True
                        break
            if need:
                nfv[i] = _topk_row(i, R, K, val, tkv, tkr)
                if nfv[i] == 0 and not fullm[i]:
                    fullm[i] = True
                    used_full[w] = True
                    _row_init(i, w, ri, True, order, R, posord, first, last, succ, pred,
                              route_of, load, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, val, vpos)
                    nfv[i] = _topk_row(i, R, K, val, tkv, tkr)
            ck = tkv[i, K - 1] if nfv[i] >= K else INF
            if ck > ck_max[w]:
                ck_max[w] = ck
    return True, delta, m


@njit(cache=True)
def _eval_any(regret, ri, seq, m, order, R, posord, first, last, succ, pred, route_of,
              alive, load, size, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, granular, K, ins_buf,
              plan_route, plan_cost, ck_max, used_full, val, vpos, tkv, tkr, nfv, pend, fullm):
    if regret:
        return _eval_regret(ri, seq, m, order, R, posord, first, last, succ, pred, route_of,
                            load, size, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, granular, K, ins_buf,
                            plan_route, ck_max, used_full, val, vpos, tkv, tkr, nfv, pend,
                            fullm)
    return _eval_rec(ri, seq, m, order, R, first, last, succ, pred, route_of, alive, load,
                     size, dem, Q, D, xy, d_mode, nn, k_nn, granular, ins_buf, plan_route, plan_cost, used_full)


@njit(cache=True)
def _hueco_nuevo(x, dv, th, na, arc_p, arc_q, arc_l, arc_d, Q, D, xy, d_mode):
    """True si algún arco (arc_p, arc_q) de una ruta con carga arc_l admite a x con coste <= th.
    arc_d = longitud del arco. D es simétrica: con matriz sólo se lee la fila de x, contigua."""
    if d_mode == 0:
        Dx = D[x]
        for a in range(na):
            if arc_l[a] + dv > Q:
                continue
            if np.float64(Dx[arc_p[a]]) + np.float64(Dx[arc_q[a]]) - arc_d[a] <= th:
                return True
        return False
    for a in range(na):
        if arc_l[a] + dv > Q:
            continue
        if _dist_nb(arc_p[a], x, D, xy, d_mode) + _dist_nb(x, arc_q[a], D, xy, d_mode) - arc_d[a] <= th:
            return True
    return False


@njit(parallel=True, cache=True)
def _lazy_core(D, xy, d_mode, dem, Q, first, last, succ, pred, route_of, load, size, alive, order_in,
               nn, k_nn, rev_off, rev_idx, granular, exact_check, shuffle, seed, n_chunks, seq_threshold,
               track_best_cost, regret, K, has_dnn, recompute_all, stop_R):
    n = dem.shape[0]
    Rtot = first.shape[0]
    order = order_in.copy()
    R = order.shape[0]
    delta = np.full(Rtot, INF)
    okc = np.zeros(Rtot, dtype=np.bool_)
    plan_route = np.full(n, -1, dtype=np.int64)
    plan_cost = np.zeros(n)
    ck_max = np.zeros(n)
    used_full = np.zeros(n, dtype=np.bool_)
    cs_next = np.zeros(n, dtype=np.int64)
    cs_head = np.zeros(Rtot, dtype=np.int64)
    cs_len = np.zeros(Rtot, dtype=np.int64)
    posord = np.full(Rtot, -1, dtype=np.int64)
    dirty = np.zeros(Rtot, dtype=np.bool_)
    for k in range(R):
        dirty[order[k]] = True
    changed = np.zeros(Rtot, dtype=np.bool_)
    if shuffle:
        np.random.seed(seed)
    cost = 0.0
    for k in range(R):
        cost += _route_cost_d(order[k], first, succ, D, xy, d_mode)
    traj_R = np.zeros(Rtot + 1, dtype=np.int64)
    traj_c = np.zeros(Rtot + 1)
    traj_e = np.zeros(Rtot + 1, dtype=np.int64)
    traj_m = np.zeros(Rtot + 1, dtype=np.int64)
    traj_R[0] = R
    traj_c[0] = cost
    best_cost = cost
    best_order = np.empty(0, dtype=np.int64)
    best_first = np.empty(0, dtype=np.int64)
    best_succ = np.empty(0, dtype=np.int64)
    if track_best_cost:
        best_order = order[:R].copy()
        best_first = first.copy()
        best_succ = succ.copy()
    n_evals = 0
    n_mismatch = 0
    it = 0
    tmp = np.empty(n, dtype=np.int64)
    arc_p = np.empty(n + Rtot, dtype=np.int64)
    arc_q = np.empty(n + Rtot, dtype=np.int64)
    arc_r = np.empty(n + Rtot, dtype=np.int64)
    arc_l = np.empty(n + Rtot, dtype=np.int64)
    arc_d = np.empty(n + Rtot)
    oarc_d = np.empty(n + Rtot)
    oarc_p = np.empty(n + Rtot, dtype=np.int64)
    oarc_q = np.empty(n + Rtot, dtype=np.int64)
    oarc_l = np.empty(n + Rtot, dtype=np.int64)
    mark_old = np.zeros(Rtot, dtype=np.bool_)
    S = np.empty(n, dtype=np.int64)
    seqm = np.empty(n, dtype=np.int64)
    insm = np.empty(n, dtype=np.int64)
    svm_s = np.empty(n, dtype=np.int64)
    svm_p = np.empty(n, dtype=np.int64)
    KK = K if regret else 1
    dl = np.empty(Rtot, dtype=np.int64)
    # Invalidación granular exacta invertida O(|S|·L·k_nn) en vez de O(n·|S|·L)
    use_fast_inv = exact_check and granular and (not regret) and (not recompute_all)
    sz_pl = Rtot if use_fast_inv else 1
    sz_pn = n if use_fast_inv else 1
    pl_head = np.full(sz_pl, -1, dtype=np.int64)
    pl_cur = np.full(sz_pn, -1, dtype=np.int64)
    pl_prev = np.full(sz_pn, -1, dtype=np.int64)
    pl_next = np.full(sz_pn, -1, dtype=np.int64)
    full_list = np.empty(sz_pn, dtype=np.int64)
    full_pos = np.full(sz_pn, -1, dtype=np.int64)
    n_full = 0
    use_pool = seq_threshold < Rtot
    nb = max(1, min(n_chunks, Rtot)) if use_pool else 1
    nb_sync = nb if use_pool else 0
    pool_first = np.empty((nb, Rtot), dtype=np.int64)
    pool_last = np.empty((nb, Rtot), dtype=np.int64)
    pool_load = np.empty((nb, Rtot), dtype=np.int64)
    pool_size = np.empty((nb, Rtot), dtype=np.int64)
    pool_succ = np.empty((nb, n), dtype=np.int64)
    pool_pred = np.empty((nb, n), dtype=np.int64)
    pool_route = np.empty((nb, n), dtype=np.int64)
    pool_ins = np.empty((nb, n), dtype=np.int64)
    pool_seq = np.empty((nb, n), dtype=np.int64)
    pool_svs = np.empty((nb, n), dtype=np.int64)
    pool_svp = np.empty((nb, n), dtype=np.int64)
    for b in prange(nb_sync):               # copia completa una sola vez
        pool_first[b, :] = first
        pool_last[b, :] = last
        pool_succ[b, :] = succ
        pool_pred[b, :] = pred
        pool_route[b, :] = route_of
        pool_load[b, :] = load
        pool_size[b, :] = size
    while R > stop_R:
        for k in range(R):
            posord[order[k]] = k
        nd = 0
        maxm = 1
        for k in range(R):
            r = order[k]
            if dirty[r]:
                dl[nd] = r
                nd += 1
                m = 0
                x = first[r]
                while x != 0:
                    tmp[m] = x
                    m += 1
                    x = succ[x]
                if shuffle:
                    for i in range(m - 1, 0, -1):
                        j = np.random.randint(0, i + 1)
                        t_ = tmp[i]
                        tmp[i] = tmp[j]
                        tmp[j] = t_
                cs_len[r] = m
                cs_head[r] = tmp[0] if m > 0 else 0
                for i in range(m - 1):
                    cs_next[tmp[i]] = tmp[i + 1]
                if m > 0:
                    cs_next[tmp[m - 1]] = 0
                if m > maxm:
                    maxm = m
        RR = R if regret else 1
        mm = maxm if regret else 1
        if nd <= seq_threshold:
            val = np.empty((mm, RR))
            vpos = np.empty((mm, RR), dtype=np.int64)
            tkv = np.empty((mm, KK))
            tkr = np.empty((mm, KK), dtype=np.int64)
            nfv = np.empty(mm, dtype=np.int64)
            pend = np.empty(mm, dtype=np.bool_)
            fullm = np.empty(mm, dtype=np.bool_)
            for c in range(nd):
                ri = dl[c]
                m = cs_len[ri]
                x = cs_head[ri]
                for t in range(m):
                    seqm[t] = x
                    svm_s[t] = succ[x]
                    svm_p[t] = pred[x]
                    x = cs_next[x]
                ok, d, k2 = _eval_any(regret, ri, seqm, m, order, R, posord, first, last, succ, pred, route_of, alive, load, size, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, granular, KK, insm, plan_route, plan_cost, ck_max, used_full, val, vpos, tkv, tkr, nfv, pend, fullm)
                okc[ri] = ok
                delta[ri] = d
                for t in range(k2 - 1, -1, -1):
                    _unlink(insm[t], first, last, succ, pred, route_of, load, size, dem)
                for t in range(m):
                    succ[seqm[t]] = svm_s[t]
                    pred[seqm[t]] = svm_p[t]
                    route_of[seqm[t]] = ri
            nch = 0
        else:
            nch = min(n_chunks, nd)
        chunk = (nd + nch - 1) // nch if nch > 0 else 0
        for b in prange(nch):
            lo = b * chunk
            hi = min(nd, lo + chunk)
            if lo >= hi:
                continue
            f_ = pool_first[b]              # copias privadas: la evaluación deshace sus cambios y
            l_ = pool_last[b]               # tras cada eliminación sólo se sincroniza lo modificado
            su = pool_succ[b]
            pr = pool_pred[b]
            ro = pool_route[b]
            ld = pool_load[b]
            sz = pool_size[b]
            ins = pool_ins[b]
            seq = pool_seq[b]
            sv_s = pool_svs[b]
            sv_p = pool_svp[b]
            bval = np.empty((mm, RR))
            bvpos = np.empty((mm, RR), dtype=np.int64)
            btkv = np.empty((mm, KK))
            btkr = np.empty((mm, KK), dtype=np.int64)
            bnfv = np.empty(mm, dtype=np.int64)
            bpend = np.empty(mm, dtype=np.bool_)
            bfullm = np.empty(mm, dtype=np.bool_)
            for c in range(lo, hi):
                ri = dl[c]
                m = cs_len[ri]
                x = cs_head[ri]
                for t in range(m):
                    seq[t] = x
                    sv_s[t] = su[x]
                    sv_p[t] = pr[x]
                    x = cs_next[x]
                ok, d, k2 = _eval_any(regret, ri, seq, m, order, R, posord, f_, l_, su, pr, ro, alive, ld, sz, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, granular, KK, ins, plan_route, plan_cost, ck_max, used_full, bval, bvpos, btkv, btkr, bnfv, bpend, bfullm)
                okc[ri] = ok
                delta[ri] = d
                for t in range(k2 - 1, -1, -1):
                    _unlink(ins[t], f_, l_, su, pr, ro, ld, sz, dem)
                for t in range(m):
                    su[seq[t]] = sv_s[t]
                    pr[seq[t]] = sv_p[t]
                    ro[seq[t]] = ri
        n_evals += nd
        for t in range(nd):
            dirty[dl[t]] = False
        if use_fast_inv:
            for c in range(nd):
                ri = dl[c]
                x = cs_head[ri]
                for t in range(cs_len[ri]):
                    _pl_detach(x, pl_cur, pl_head, pl_prev, pl_next)
                    pr_ = plan_route[x]
                    if pr_ >= 0:
                        _pl_attach(x, pr_, pl_cur, pl_head, pl_prev, pl_next)
                        if used_full[x]:
                            n_full = _full_add(x, full_list, full_pos, n_full)
                        else:
                            n_full = _full_rem(x, full_list, full_pos, n_full)
                    else:
                        n_full = _full_rem(x, full_list, full_pos, n_full)
                    x = cs_next[x]
        rb = -1
        noa = 0
        apply_mismatch = False
        while True:
            best = INF
            rb = -1
            for k in range(R):
                r = order[k]
                if okc[r] and delta[r] < best:
                    best = delta[r]
                    rb = r
            if rb < 0:
                break
            m = cs_len[rb]
            seqb = np.empty(m, dtype=np.int64)
            sb_s = np.empty(m, dtype=np.int64)
            sb_p = np.empty(m, dtype=np.int64)
            x = cs_head[rb]
            for t in range(m):
                seqb[t] = x
                sb_s[t] = succ[x]
                sb_p[t] = pred[x]
                x = cs_next[x]
            noa = 0
            if regret and exact_check:
                for t in range(m + 1):
                    r = rb if t == m else plan_route[seqb[t]]
                    if r < 0 or mark_old[r]:
                        continue
                    mark_old[r] = True
                    p = 0
                    q = first[r]
                    while True:
                        oarc_p[noa] = p
                        oarc_q[noa] = q
                        oarc_l[noa] = load[r]
                        oarc_d[noa] = _dist_nb(p, q, D, xy, d_mode)
                        noa += 1
                        if q == 0:
                            break
                        p = q
                        q = succ[q]
                for t in range(m + 1):
                    r = rb if t == m else plan_route[seqb[t]]
                    if r >= 0:
                        mark_old[r] = False
            insb = np.empty(m + 1, dtype=np.int64)
            av = np.empty((m if regret else 1, RR))
            avp = np.empty((m if regret else 1, RR), dtype=np.int64)
            atv = np.empty((m if regret else 1, KK))
            atr = np.empty((m if regret else 1, KK), dtype=np.int64)
            anf = np.empty(m if regret else 1, dtype=np.int64)
            ape = np.empty(m if regret else 1, dtype=np.bool_)
            afm = np.empty(m if regret else 1, dtype=np.bool_)
            ok, d, k2 = _eval_any(regret, rb, seqb, m, order, R, posord, first, last, succ, pred, route_of, alive, load, size, dem, Q, D, xy, d_mode, nn, k_nn, has_dnn, granular, KK, insb, plan_route, plan_cost, ck_max, used_full, av, avp, atv, atr, anf, ape, afm)
            if ok:
                if abs(d - delta[rb]) > 1e-09:
                    n_mismatch += 1
                    apply_mismatch = True
                delta[rb] = d
                if use_fast_inv:
                    for t in range(m):
                        x = seqb[t]
                        _pl_detach(x, pl_cur, pl_head, pl_prev, pl_next)
                        n_full = _full_rem(x, full_list, full_pos, n_full)
                break
            n_mismatch += 1
            apply_mismatch = True
            for t in range(k2 - 1, -1, -1):
                _unlink(insb[t], first, last, succ, pred, route_of, load, size, dem)
            for t in range(m):
                succ[seqb[t]] = sb_s[t]
                pred[seqb[t]] = sb_p[t]
                route_of[seqb[t]] = rb
            if use_fast_inv:
                for t in range(m):
                    x = seqb[t]
                    _pl_detach(x, pl_cur, pl_head, pl_prev, pl_next)
                    pr_ = plan_route[x]
                    if pr_ >= 0:
                        _pl_attach(x, pr_, pl_cur, pl_head, pl_prev, pl_next)
                        if used_full[x]:
                            n_full = _full_add(x, full_list, full_pos, n_full)
                        else:
                            n_full = _full_rem(x, full_list, full_pos, n_full)
                    else:
                        n_full = _full_rem(x, full_list, full_pos, n_full)
            okc[rb] = False
            delta[rb] = INF
        if rb < 0:
            break
        m = cs_len[rb]
        alive[rb] = False
        first[rb] = 0
        last[rb] = 0
        load[rb] = 0
        size[rb] = 0
        okc[rb] = False
        cost += d
        nS = 0
        for t in range(m):
            r = route_of[seqb[t]]
            if not changed[r]:
                changed[r] = True
                S[nS] = r
                nS += 1
        for b in prange(nb_sync):           # sincronizar las copias: ruta eliminada y rutas S
            pool_first[b, rb] = 0
            pool_last[b, rb] = 0
            pool_load[b, rb] = 0
            pool_size[b, rb] = 0
            for s_ in range(nS):
                r_ = S[s_]
                pool_first[b, r_] = first[r_]
                pool_last[b, r_] = last[r_]
                pool_load[b, r_] = load[r_]
                pool_size[b, r_] = size[r_]
                x_ = first[r_]
                while x_ != 0:
                    pool_succ[b, x_] = succ[x_]
                    pool_pred[b, x_] = pred[x_]
                    pool_route[b, x_] = route_of[x_]
                    x_ = succ[x_]
        w = 0
        for k in range(R):
            if order[k] != rb:
                order[w] = order[k]
                w += 1
        R = w
        if track_best_cost and cost < best_cost - 1e-09:
            best_cost = cost
            best_order = order[:R].copy()
            best_first = first.copy()
            best_succ = succ.copy()
        all_dirty = recompute_all or (exact_check and apply_mismatch)
        did_fast = use_fast_inv and (not all_dirty)
        na = 0
        if did_fast:
            _invalidate_granular_fast(
                rb, S, nS, first, last, succ, pred, route_of, alive, load, dem, Q,
                D, xy, d_mode, dirty, plan_route, plan_cost, used_full,
                pl_head, pl_next, rev_off, rev_idx, full_list, n_full,
                arc_p, arc_q, arc_r,
            )
            R_slow = 0
        else:
            if exact_check and (not all_dirty):
                for s in range(nS):
                    r = S[s]
                    p = 0
                    q = first[r]
                    while True:
                        arc_p[na] = p
                        arc_q[na] = q
                        arc_l[na] = load[r]
                        arc_d[na] = _dist_nb(p, q, D, xy, d_mode)
                        na += 1
                        if q == 0:
                            break
                        p = q
                        q = succ[q]
            R_slow = R
        for k in prange(R_slow):
            r = order[k]
            if changed[r] or all_dirty:
                dirty[r] = True
                continue
            x = cs_head[r]
            mark = False
            for t in range(cs_len[r]):
                pr_ = plan_route[x]
                if not regret:
                    if pr_ == -2:
                        break
                    if pr_ == rb or changed[pr_]:
                        mark = True
                        break
                    if exact_check and granular and used_full[x]:
                        dvx = dem[x]
                        for t_ in range(k_nn):
                            u_ = nn[x, t_]
                            if u_ == 0:
                                for s_ in range(nS):
                                    if load[S[s_]] + dvx <= Q:
                                        mark = True
                                        break
                            else:
                                ru_ = route_of[u_]
                                if ru_ >= 0 and changed[ru_] and load[ru_] + dvx <= Q:
                                    mark = True
                            if mark:
                                break
                        if mark:
                            break
                    if exact_check:
                        dv = dem[x]
                        pc = plan_cost[x]
                        if _hueco_nuevo(x, dv, pc, na, arc_p, arc_q, arc_l, arc_d, Q, D, xy, d_mode):
                            mark = True
                            break
                else:
                    if pr_ >= 0 and (pr_ == rb or changed[pr_]):
                        mark = True
                        break
                    if exact_check:
                        if used_full[x]:
                            mark = True
                            break
                        dv = dem[x]
                        th = ck_max[x]
                        if _hueco_nuevo(x, dv, th, noa, oarc_p, oarc_q, oarc_l, oarc_d, Q, D, xy, d_mode):
                            mark = True
                            break
                        if _hueco_nuevo(x, dv, th, na, arc_p, arc_q, arc_l, arc_d, Q, D, xy, d_mode):
                            mark = True
                            break
                x = cs_next[x]
            if mark:
                dirty[r] = True
        for s in range(nS):
            changed[S[s]] = False
        it += 1
        traj_R[it] = R
        traj_c[it] = cost
        traj_e[it] = nd
        traj_m[it] = m
    return (order[:R].copy(), cost, it, n_evals, traj_R[:it + 1].copy(), traj_c[:it + 1].copy(), traj_e[:it + 1].copy(), traj_m[:it + 1].copy(), best_cost, best_order, best_first, best_succ, n_mismatch)


def reduce_routes_lazy(D, demand, Q, routes=None, exact=True, granular_k=None,
                       seed=None, shuffle=None, n_chunks=None, seq_threshold=None, verbose=False,
                       track_best_cost=False, insertion_policy="original", regret_k=2,
                       recompute_all=False, stop_at_routes=1, coords=None, ewt="EUC_2D"):
    """RRE con re-evaluación selectiva de Δ.

    insertion_policy="original": inserción secuencial más barata (comportamiento v4).
        exact=True : 'lazy-exacta'. Sólo se recalculan los candidatos cuyo plan usaba la
                     ruta eliminada o una ruta modificada, o para los que aparece un hueco
                     nuevo al menos igual de barato en las rutas modificadas. Resultado
                     IDÉNTICO a reduce_routes(..., best_of=None).
        exact=False: 'lazy-tocadas' (aproximada): se ignoran los huecos nuevos.
    insertion_policy="regret": reinserción regret-k (k = regret_k >= 1; 2 por defecto).
        exact=True : se reutiliza un candidato sólo si su evaluación fresca es idéntica
                     (ver sección 5c). Garantía: misma trayectoria que recompute_all=True.
        exact=False: aproximada; sólo invalida si su plan insertaba en la ruta eliminada o
                     en una ruta modificada. Omite: cambios de ranking/regret debidos a
                     rutas que sólo eran alternativas (top-k) y alternativas nuevas.
    recompute_all=True: referencia; recalcula todos los candidatos en cada iteración
        (con la misma política, desempates y secuencias).
    seed/shuffle: baraja el orden de reinserción (regret: sólo afecta al desempate final)
        cada vez que un candidato se (re)evalúa.
    stop_at_routes: detenerse al llegar a ese nº de rutas (1 = hasta que no se pueda eliminar
        ninguna; por defecto, comportamiento anterior). Lo usa rre_vndi.
    info['n_apply_mismatch']: nº de veces que el Δ en caché del candidato aplicado no
        coincidió con su re-evaluación fresca (0 en modo exacto; si no, error).
    """
    if insertion_policy not in ("original", "regret"):
        raise ValueError("insertion_policy debe ser 'original' o 'regret'")
    regret = insertion_policy == "regret"
    if regret and (int(regret_k) != regret_k or regret_k < 1):
        raise ValueError("regret_k debe ser un entero >= 1")
    D_arr, xy_arr, d_mode, n = _dist_args(D, coords=coords, ewt=ewt)
    if d_mode == 0:
        _exigir_simetrica(D_arr)
    dem = np.ascontiguousarray(demand, dtype=np.int64)
    if routes is None:
        routes = [[0, j, 0] for j in range(1, n)]
    ok, errs = check_solution(routes, dem, Q)
    if not ok:
        raise ValueError(f'Solución inicial no factible: {errs}')
    if shuffle is None:
        shuffle = seed is not None
    first, last, succ, pred, route_of, load, size = _state_from_routes(routes, n, dem)
    Rtot = len(routes)
    alive = np.ones(Rtot, dtype=np.bool_)
    granular = granular_k is not None
    nn = knn_matrix(D, granular_k, coords=coords, ewt=ewt) if granular else np.zeros((1, 1), np.int64)
    k_nn = nn.shape[1] if granular else 0
    has_dnn = (nn == 0).any(axis=1) if granular else np.zeros(n, dtype=np.bool_)
    if granular and exact and (not regret) and (not recompute_all):
        rev_off, rev_idx = _build_rev_knn(nn, n, k_nn)
    else:
        rev_off = np.zeros(2, dtype=np.int64)
        rev_idx = np.empty(0, dtype=np.int64)
    import numba
    nt = numba.get_num_threads()
    if n_chunks is None:
        n_chunks = nt * 4
    if seq_threshold is None:            # siempre con copias por bloque: con 1 hilo, evaluar sobre el estado
                                         # común es más lento (exhaustivo, 5-40 % en X), pese a ahorrar las copias
        seq_threshold = 0
    t0 = time.time()
    (
    order, cost, it, n_evals, tR, tc, te, tm,
    best_cost, best_order, best_first, best_succ, n_mismatch,
    ) = _lazy_core(
        D_arr, xy_arr, int(d_mode), dem, int(Q), first, last, succ, pred, route_of,
        load, size, alive,
        np.arange(Rtot, dtype=np.int64),
        nn, k_nn, rev_off, rev_idx, granular, exact, shuffle,
        0 if seed is None else int(seed),
        n_chunks, seq_threshold, track_best_cost,
        regret, int(regret_k) if regret else 1, np.ascontiguousarray(has_dnn), bool(recompute_all),
        max(1, int(stop_at_routes)),
    )
    if exact and n_mismatch:
        raise RuntimeError(f'lazy-exacta: {n_mismatch} discrepancias caché/fresco (no debería ocurrir)')
    sol = _routes_list(order, first, succ)
    info = dict(trajectory=list(zip(tR.tolist(), tc.tolist())), evals_per_iter=te, moved_per_iter=tm,
                iterations=int(it), n_evals=int(n_evals), time=time.time() - t0,
                insertion_policy=insertion_policy, regret_k=int(regret_k) if regret else None,
                n_apply_mismatch=int(n_mismatch))
    if track_best_cost:
        info["best_cost_solution"] = (
            float(best_cost),
            _routes_list(best_order, best_first, best_succ),
        )
    return sol, float(cost), info


def reduce_routes_rregret(D, demand, Q, regret_k=2, p_regret=0.5, tramos=6, semilla=0, granular_k=None,
                          track_best_cost=True, coords=None, ewt="EUC_2D"):
    """RRE lazy con política de reinserción aleatoria por tramos (Rregret-k).

    Los objetivos de nº de rutas de los tramos se sortean: cada tramo recorre entre un 30 % y un 70 %
    de lo que queda hasta la cota inferior ceil(sum d / Q); el último tramo (o el primero que no
    alcanza su objetivo) sigue hasta que no se pueda eliminar ninguna ruta. En cada
    tramo se usa regret-k con probabilidad p_regret y la inserción más barata en otro caso.
    Devuelve (rutas de mínimas rutas, coste, info) como reduce_routes_lazy, con
    info['best_cost_solution'] (mejor coste de toda la trayectoria) e info['politicas']."""
    rng = np.random.default_rng(int(semilla))
    _, _, _, n = _dist_args(D, coords=coords, ewt=ewt)
    dem = np.ascontiguousarray(demand, dtype=np.int64)
    rutas = [[0, j, 0] for j in range(1, n)]
    mejor = (float(routes_cost(rutas, D, coords=coords, ewt=ewt)), [list(r) for r in rutas])
    politicas, tray = [], []
    t0 = time.time()
    lb = max(1, int(np.ceil(dem.sum() / Q)))       # cota inferior de rutas: los tramos reparten R0 -> lb
    for k in range(int(tramos)):
        ultimo = k == int(tramos) - 1
        R = len(rutas)
        objetivo = 1 if ultimo else min(R - 1, lb + int(round((R - lb) * (1.0 - rng.uniform(0.3, 0.7)))))
        pol = "regret" if rng.random() < p_regret else "original"
        politicas.append((pol, R, objetivo))
        s, c, i = reduce_routes_lazy(D, dem, Q, routes=rutas, granular_k=granular_k, track_best_cost=True,
                                     insertion_policy=pol, regret_k=regret_k, stop_at_routes=objetivo,
                                     coords=coords, ewt=ewt)
        tray += i["trajectory"]
        cb, sb = i["best_cost_solution"]
        if cb < mejor[0] - 1e-9 or (abs(cb - mejor[0]) <= 1e-9 and len(sb) < len(mejor[1])):
            mejor = (float(cb), [list(r) for r in sb])
        rutas = [list(r) for r in s]
        if len(rutas) > objetivo:                      # el RRE no puede eliminar más rutas: fin
            break
    coste = float(routes_cost(rutas, D, coords=coords, ewt=ewt))
    if coste < mejor[0] - 1e-9:
        mejor = (coste, [list(r) for r in rutas])
    info = dict(trajectory=tray, insertion_policy="rregret", regret_k=int(regret_k), p_regret=p_regret,
                politicas=politicas, time=time.time() - t0)
    if track_best_cost:
        info["best_cost_solution"] = mejor
    return rutas, coste, info
