# -*- coding: utf-8 -*-
"""RRE-VNDi: RRE con VND incremental intercalada tras cada eliminación de ruta."""
import math
import numba
import numpy as np
import time
from numba import njit
from numba import prange
from . import config as cfg
from .config import INF
from .utils import _DUMMY_XY, _as_D, _knn_por_bloques
from .instances import routes_cost
from .linked import _unlink, knn_matrix
from .vnd import OP_NAMES, _DIRECTED, _IS_INTRA, _KEY_I, _PIDX, _ap_intra, _ap_pair, _eval_pairs_par, _eval_pairs_ser, _sc_intra, _sc_pair, _vf_load, _vf_to_arrays, _vf_total_cost, vnd_fast
from .lazy import _eval_any, reduce_routes_lazy

# ============================================================================
# RRE-VNDi: RRE con VND INCREMENTAL intercalada tras cada eliminación de ruta.
#   - VND incremental: misma búsqueda que vnd_fast(mode="original") pero con la caché
#     (estado de cada ruta / par por operador) PERSISTENTE entre llamadas; sólo se
#     recalculan las rutas marcadas como modificadas. Las rutas vacías se eliminan
#     (no se pueden reabrir: el objetivo del RRE es reducir rutas).
#   - Paso RRE: se evalúan TODAS las rutas vivas como candidatas (política original o
#     regret-k, mismos núcleos y desempates que reduce_routes_lazy) y se elimina la de
#     menor Δ; después VND incremental sobre las rutas tocadas.
# Requiere las celdas de vnd_fast (5a) y de RRE-lazy (5b/5c).
# ============================================================================


# ------------------------------------------------------------- VND incremental
@njit(cache=True)
def _vi_kill(r, R, st_in, st_pr, nmov, dirty, alive):
    """Elimina la ruta r (vacía o eliminada por el RRE) de la VND y de su caché."""
    alive[r] = False
    for op in range(12):
        dirty[op, r] = False
        if _IS_INTRA[op] == 1:
            if st_in[op, r] == 1:
                nmov[op] -= 1
            st_in[op, r] = 0
        else:
            po = _PIDX[op]
            for x in range(R):
                if st_pr[po, r, x] == 1:
                    nmov[op] -= 1
                st_pr[po, r, x] = 0
                if st_pr[po, x, r] == 1:
                    nmov[op] -= 1
                st_pr[po, x, r] = 0


@njit(cache=True)
def _vi_core(rt, ln, ld, route_of, alive, st_in, st_pr, k_i, k_v, nmov, dirty,
             D, dem, Q, base, max_iterations, order, max_seg, par_min_pairs, counts,
             use_nn, nn, k_nn):
    """VND (orden de operadores `order`, primera mejora salvo SWAP*) sobre las rutas vivas,
    reutilizando la caché. Devuelve (nº de movimientos, nº de rutas vaciadas)."""
    R = rt.shape[0]
    n = D.shape[0]
    B = min(R, 64)
    PB = max(2, 2 * R * B)
    pa = np.empty(PB, np.int64); pb = np.empty(PB, np.int64)
    of = np.empty(PB, np.bool_); oi = np.empty(PB, np.int64); ov = np.empty(PB)
    dl = np.empty(R, np.int64)
    isd = np.zeros(R, np.bool_)
    tmp = np.empty(2 * n + 4, np.int64)
    it = 0
    killed = 0
    while it < max_iterations:
        improved = False
        for oo in range(order.shape[0]):
            op = order[oo]
            if op < 0 or op > 11:
                continue
            nd = 0
            for r in range(R):
                if dirty[op, r]:
                    dirty[op, r] = False
                    if alive[r]:
                        dl[nd] = r
                        nd += 1
            if nd > 0:
                if _IS_INTRA[op] == 1:
                    for t in range(nd):
                        r = dl[t]
                        f, a, b, c = _sc_intra(op, rt, ln, r, D, base)
                        new = 1 if f else 0
                        if st_in[op, r] == 1:
                            nmov[op] -= 1
                        if new == 1:
                            nmov[op] += 1
                        st_in[op, r] = new
                else:
                    po = _PIDX[op]
                    for t in range(nd):
                        isd[dl[t]] = True
                    for t0 in range(0, nd, B):
                        np_ = 0
                        for t in range(t0, min(nd, t0 + B)):
                            a = dl[t]
                            for x in range(R):
                                if x == a or not alive[x] or (isd[x] and x < a):
                                    continue
                                if _DIRECTED[op] == 1:
                                    pa[np_] = a; pb[np_] = x; np_ += 1
                                    pa[np_] = x; pb[np_] = a; np_ += 1
                                elif a < x:
                                    pa[np_] = a; pb[np_] = x; np_ += 1
                                else:
                                    pa[np_] = x; pb[np_] = a; np_ += 1
                        if np_ >= par_min_pairs:
                            _eval_pairs_par(op, pa, pb, np_, rt, ln, ld, D, dem, Q, base, max_seg,
                                            of, oi, ov, use_nn, route_of, nn, k_nn)
                        else:
                            _eval_pairs_ser(op, pa, pb, np_, rt, ln, ld, D, dem, Q, base, max_seg,
                                            of, oi, ov, use_nn, route_of, nn, k_nn)
                        for k in range(np_):
                            r1 = pa[k]; r2 = pb[k]
                            new = 1 if of[k] else 0
                            if st_pr[po, r1, r2] == 1:
                                nmov[op] -= 1
                            if new == 1:
                                nmov[op] += 1
                                k_i[po, r1, r2] = oi[k]
                                if op == 7:
                                    k_v[r1, r2] = ov[k]
                            st_pr[po, r1, r2] = new
                    for t in range(nd):
                        isd[dl[t]] = False
            if nmov[op] == 0:
                continue
            # selección: misma clave que el bucle original (sólo rutas vivas tienen estado 1)
            ra = -1; rb = -1
            if _IS_INTRA[op] == 1:
                for r in range(R):
                    if st_in[op, r] == 1:
                        ra = r
                        break
                rb = ra
            elif op == 7:
                bv = 0.0; bi = 0
                po = _PIDX[7]
                for r1 in range(R):
                    for r2 in range(r1 + 1, R):
                        if st_pr[po, r1, r2] == 1:
                            v = k_v[r1, r2]; i = k_i[po, r1, r2]
                            if (ra < 0 or v < bv or (v == bv and (r1 < ra or (r1 == ra and (
                                    i < bi or (i == bi and r2 < rb)))))):
                                ra = r1; rb = r2; bv = v; bi = i
            elif _KEY_I[op] == 1:
                po = _PIDX[op]
                for r1 in range(R):
                    bi = 1 << 60
                    for r2 in range(R):
                        if st_pr[po, r1, r2] == 1 and k_i[po, r1, r2] < bi:
                            bi = k_i[po, r1, r2]; ra = r1; rb = r2
                    if ra >= 0:
                        break
            else:
                po = _PIDX[op]
                for r1 in range(R):
                    for r2 in range(r1 + 1, R):
                        if st_pr[po, r1, r2] == 1:
                            ra = r1; rb = r2
                            break
                    if ra >= 0:
                        break
            if _IS_INTRA[op] == 1:
                f, a, b, c = _sc_intra(op, rt, ln, ra, D, base)
                _ap_intra(op, rt, ln, ra, a, b, c)
            else:
                f, i, j, a, b, v = _sc_pair(op, rt, ln, ld, ra, rb, D, dem, Q, base, max_seg)
                _ap_pair(op, rt, ln, ra, rb, i, j, a, b, tmp)
            for r in (ra, rb):
                ld[r] = _vf_load(rt, ln, r, dem)
                for k in range(ln[r]):
                    route_of[rt[r, k]] = r
                for o2 in range(12):
                    dirty[o2, r] = True
            for r in (ra, rb):
                if alive[r] and ln[r] == 0:          # ruta vaciada por la VND: se elimina
                    _vi_kill(r, R, st_in, st_pr, nmov, dirty, alive)
                    killed += 1
            counts[op] += 1
            improved = True
            break
        if not improved:
            break
        it += 1
    return it, killed


class VNDIncremental:
    """Estado persistente de la VND (rutas en arrays + caché por operador)."""

    def __init__(self, routes, D, dem, Q, order=(0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 6, 7), max_seg=3,
                 par_min_pairs=64, granular_k=None):
        self.D = _as_D(D)
        self.dem = np.ascontiguousarray(dem, dtype=np.float64)
        self.Q = float(Q)
        n = self.D.shape[0]
        self.rt, self.ln = _vf_to_arrays(routes, n)
        R = self.rt.shape[0]
        self.R = R
        self.alive = np.ones(R, np.bool_)
        self.ld = np.array([_vf_load(self.rt, self.ln, r, self.dem) for r in range(R)])
        self.route_of = np.full(n, -1, np.int64)
        for r in range(R):
            self.route_of[self.rt[r, :self.ln[r]]] = r
        self.st_in = np.full((12, R), -1, np.int8)
        self.st_pr = np.full((7, R, R), -1, np.int8)
        self.k_i = np.zeros((7, R, R), np.int32)
        self.k_v = np.zeros((R, R))
        self.nmov = np.zeros(12, np.int64)
        self.dirty = np.ones((12, R), np.bool_)
        self.order = np.array(order, dtype=np.int64)
        self.max_seg = int(max_seg)
        self.par_min_pairs = int(par_min_pairs)
        self.counts = np.zeros(12, np.int64)
        self.use_nn = granular_k is not None
        self.nn = (_knn_por_bloques(self.D, int(granular_k), excluir_deposito=True) if self.use_nn
                   else np.zeros((1, 1), np.int64))

    def mark(self, routes_changed):
        for r in routes_changed:
            self.ld[r] = _vf_load(self.rt, self.ln, r, self.dem)
            self.route_of[self.rt[r, :self.ln[r]]] = r
            self.dirty[:, r] = True

    def kill(self, r):
        _vi_kill(r, self.R, self.st_in, self.st_pr, self.nmov, self.dirty, self.alive)

    def run(self, max_iterations=100000):
        return _vi_core(self.rt, self.ln, self.ld, self.route_of, self.alive, self.st_in, self.st_pr,
                        self.k_i, self.k_v, self.nmov, self.dirty, self.D, self.dem, self.Q, 0,
                        int(max_iterations), self.order, self.max_seg, self.par_min_pairs, self.counts,
                        self.use_nn, self.nn, self.nn.shape[1] if self.use_nn else 0)

    def cost(self):
        return float(_vf_total_cost(self.rt, self.ln, self.D, 0))

    def routes(self):
        return [[0] + [int(v) for v in self.rt[r, :self.ln[r]]] + [0]
                for r in range(self.R) if self.alive[r] and self.ln[r] > 0]


# ------------------------------------------------------------- paso RRE (todas las candidatas)
@njit(parallel=True, cache=True)
def _vi_eval_all(cand, ncand, order, R, posord, first, last, succ, pred, route_of, alive, load,
                 size, dem, Q, D, regret, K, n_chunks, nn, k_nn, has_dnn, granular):
    """Δ de eliminar cada ruta candidata (reinserción secuencial o regret-K), en paralelo."""
    n = D.shape[0]
    okc = np.zeros(ncand, np.bool_)
    dlt = np.full(ncand, INF)
    nch = max(1, min(n_chunks, ncand))
    chunk = (ncand + nch - 1) // nch
    for b in prange(nch):
        lo = b * chunk
        hi = min(ncand, lo + chunk)
        if lo >= hi:
            continue
        f_ = first.copy(); l_ = last.copy(); su = succ.copy(); pr = pred.copy()
        ro = route_of.copy(); ld = load.copy(); sz = size.copy()
        ins = np.empty(n, np.int64); seq = np.empty(n, np.int64)
        sv_s = np.empty(n, np.int64); sv_p = np.empty(n, np.int64)
        plan_route = np.empty(n, np.int64); plan_cost = np.empty(n)
        ck_max = np.empty(n); used_full = np.empty(n, np.bool_)
        mm = n if regret else 1
        RR = R if regret else 1
        val = np.empty((mm, RR)); vpos = np.empty((mm, RR), np.int64)
        tkv = np.empty((mm, K)); tkr = np.empty((mm, K), np.int64)
        nfv = np.empty(mm, np.int64); pend = np.empty(mm, np.bool_); fullm = np.empty(mm, np.bool_)
        for c in range(lo, hi):
            ri = cand[c]
            m = 0
            x = f_[ri]
            while x != 0:
                seq[m] = x; sv_s[m] = su[x]; sv_p[m] = pr[x]
                m += 1
                x = su[x]
            ok, d, k2 = _eval_any(regret, ri, seq, m, order, R, posord, f_, l_, su, pr, ro, alive,
                                  ld, sz, dem, Q, D, _DUMMY_XY, 0, nn, k_nn, has_dnn, granular, K, ins, plan_route,
                                  plan_cost, ck_max, used_full, val, vpos, tkv, tkr, nfv, pend, fullm)
            okc[c] = ok
            dlt[c] = d
            for t in range(k2 - 1, -1, -1):
                _unlink(ins[t], f_, l_, su, pr, ro, ld, sz, dem)
            for t in range(m):
                su[seq[t]] = sv_s[t]; pr[seq[t]] = sv_p[t]; ro[seq[t]] = ri
    return okc, dlt


@njit(cache=True)
def _vi_apply(rb, order, R, posord, first, last, succ, pred, route_of, alive, load, size,
              dem, Q, D, regret, K, nn, k_nn, has_dnn, granular):
    n = D.shape[0]
    seq = np.empty(n, np.int64)
    m = 0
    x = first[rb]
    while x != 0:
        seq[m] = x
        m += 1
        x = succ[x]
    ins = np.empty(n, np.int64)
    plan_route = np.empty(n, np.int64); plan_cost = np.empty(n)
    ck_max = np.empty(n); used_full = np.empty(n, np.bool_)
    mm = max(m, 1) if regret else 1
    RR = R if regret else 1
    val = np.empty((mm, RR)); vpos = np.empty((mm, RR), np.int64)
    tkv = np.empty((mm, K)); tkr = np.empty((mm, K), np.int64)
    nfv = np.empty(mm, np.int64); pend = np.empty(mm, np.bool_); fullm = np.empty(mm, np.bool_)
    ok, d, k2 = _eval_any(regret, rb, seq, m, order, R, posord, first, last, succ, pred, route_of,
                          alive, load, size, dem, Q, D, _DUMMY_XY, 0, nn, k_nn, has_dnn, granular, K, ins, plan_route,
                          plan_cost, ck_max, used_full, val, vpos, tkv, tkr, nfv, pend, fullm)
    return ok, d, seq[:m].copy()


def _ll_from_arrays(rt, ln, alive, n, dem):
    """Listas enlazadas del RRE (ids de ruta = filas de la VND)."""
    R = rt.shape[0]
    first = np.zeros(R, np.int64); last = np.zeros(R, np.int64)
    load = np.zeros(R, np.int64); size = np.zeros(R, np.int64)
    succ = np.zeros(n, np.int64); pred = np.zeros(n, np.int64)
    route_of = np.full(n, -1, np.int64)
    for r in range(R):
        L = int(ln[r])
        if not alive[r] or L == 0:
            continue
        c = rt[r, :L]
        first[r] = c[0]; last[r] = c[-1]
        succ[c[:-1]] = c[1:]; succ[c[-1]] = 0
        pred[c[1:]] = c[:-1]; pred[c[0]] = 0
        route_of[c] = r
        load[r] = int(dem[c].sum()); size[r] = L
    return first, last, succ, pred, route_of, load, size


def rre_vndi(D, demand, Q, insertion_policy="original", regret_k=2, vnd_desde=None,
             vnd_final="best_of_two", n_chunks=None, verbose=False, intercalar=True):
    """RRE con VND incremental intercalada tras cada eliminación de ruta ("RRE-VNDi").

    Fase 1: RRE lazy (reduce_routes_lazy) hasta `vnd_desde` rutas (sin VND; rapidísimo).
    Fase 2: en cada iteración se evalúan todas las rutas vivas, se elimina la de menor Δ
            (misma política y desempates que el RRE lazy) y se aplica la VND incremental
            a las rutas modificadas. Las rutas que la VND vacía también se eliminan.
    vnd_desde: nº de rutas a partir del cual se intercala la VND.
               None  -> ceil(1.5 * cota inferior de rutas)
               "todo" -> desde la solución inicial (una ruta por cliente)
    vnd_final: modo de vnd_fast aplicado al final a la solución de mínimo coste y a la de
               mínimas rutas ("best_of_two", "original", ... o None).
    Devuelve (rutas de mínimas rutas, coste, info) con info['best_cost_solution'] como RRE lazy.
    """
    import numba
    t0 = time.time()
    D = _as_D(D)
    dem = np.ascontiguousarray(demand, dtype=np.int64)
    n = D.shape[0]
    regret = insertion_policy == "regret"
    grande = n >= cfg.GRANULAR_DESDE               # fase 2 granular (no lazy) y VND granular
    if grande:
        nn_i = knn_matrix(D, cfg.VNDI_GRANULAR_K)
        has_dnn = np.ascontiguousarray((nn_i == 0).any(axis=1))
    else:
        nn_i = np.zeros((1, 1), np.int64)
        has_dnn = np.zeros(n, np.bool_)
    k_i = nn_i.shape[1] if grande else 0
    K = int(regret_k) if regret else 1
    k_lb = int(math.ceil(dem[1:].sum() / Q))
    if vnd_desde is None:
        vnd_desde = int(math.ceil(1.5 * k_lb))
    if n_chunks is None:
        n_chunks = numba.get_num_threads() * 4
    trajectory = []
    # ---- fase 1
    if vnd_desde == "todo":
        routes0 = [[0, j, 0] for j in range(1, n)]
        best = (float(routes_cost(routes0, D)), routes0)
        t_f1 = 0.0
    else:
        s1, c1, i1 = reduce_routes_lazy(D, dem, Q, insertion_policy=insertion_policy, regret_k=regret_k,
                                        track_best_cost=True, stop_at_routes=int(vnd_desde))
        routes0 = s1
        best = i1["best_cost_solution"]
        trajectory += [(r, c, "RRE") for r, c in i1["trajectory"]]
        t_f1 = time.time() - t0
    # ---- fase 2
    V = VNDIncremental(routes0, D, dem, Q, granular_k=cfg.VND_GRANULAR_K if grande else None)
    it_vnd, killed = V.run() if intercalar else (0, 0)
    cost = V.cost()
    trajectory.append((int(V.alive.sum()), cost, "VND"))
    if cost < best[0] - 1e-9:
        best = (cost, V.routes())
    n_rre = 0
    while V.alive.sum() > 1:
        order = np.flatnonzero(V.alive).astype(np.int64)
        R = V.R
        posord = np.full(R, -1, np.int64)
        posord[order] = np.arange(order.shape[0])
        first, last, succ, pred, route_of, load, size = _ll_from_arrays(V.rt, V.ln, V.alive, n, dem)
        okc, dlt = _vi_eval_all(order, order.shape[0], order, order.shape[0], posord, first, last, succ,
                                pred, route_of, V.alive, load, size, dem, int(Q), D, regret, K,
                                n_chunks, nn_i, k_i, has_dnn, grande)
        if not okc.any():
            break
        dlt = np.where(okc, dlt, np.inf)
        rb = int(order[int(np.argmin(dlt))])
        ok, d, seqb = _vi_apply(rb, order, order.shape[0], posord, first, last, succ, pred, route_of,
                                V.alive, load, size, dem, int(Q), D, regret, K, nn_i, k_i, has_dnn, grande)
        assert ok
        # volcar al estado de la VND: rb muere, las rutas receptoras cambian
        S = sorted(set(int(route_of[v]) for v in seqb))
        for r in S:
            c = []
            x = first[r]
            while x != 0:
                c.append(x); x = succ[x]
            V.rt[r, :len(c)] = c
            V.ln[r] = len(c)
        V.ln[rb] = 0
        V.kill(rb)
        V.mark(S)
        n_rre += 1
        trajectory.append((int(V.alive.sum()), V.cost(), "RRE"))
        it, k = V.run() if intercalar else (0, 0)
        it_vnd += it; killed += k
        cost = V.cost()
        trajectory.append((int(V.alive.sum()), cost, "VND"))
        if cost < best[0] - 1e-9:
            best = (cost, V.routes())
        if verbose:
            print(f"rutas {int(V.alive.sum())} | coste {cost:.0f} | movimientos VND {it} | vaciadas {k}")
    final = V.routes()
    cfinal = V.cost()
    info = dict(trajectory=trajectory, iterations_rre_fase2=n_rre, vnd_moves=int(it_vnd),
                routes_emptied_by_vnd=int(killed), vnd_desde=vnd_desde, t_fase1=t_f1,
                vnd_counts={OP_NAMES[k]: int(V.counts[k]) for k in range(12) if V.counts[k]})
    cands = [(cfinal, final), (float(best[0]), best[1])]
    if vnd_final:
        cands = [tuple(reversed(vnd_fast(s_, D, dem, Q, mode=vnd_final)[:2])) for _, s_ in cands]
    cfinal, final = min(cands, key=lambda t: (len(t[1]), t[0]))     # mínimas rutas
    best_sol = min(cands, key=lambda t: (t[0], len(t[1])))           # mínimo coste
    info["best_cost_solution"] = best_sol
    info["time"] = time.time() - t0
    return final, float(cfinal), info
