# -*- coding: utf-8 -*-
"""VND rápida (vnd_fast): 12 operadores, caché por ruta/par, SWAP* O(L1·L2), modos original/swapstar_first/best_of_two."""
import numpy as np
from numba import njit
from numba import prange
from . import config as cfg
from .utils import _as_D, _knn_por_bloques

OP_NAMES = ['relocate_intra', 'swap_intra', 'two_opt_intra', 'relocate_inter', 'swap_inter',
            'two_opt_star', 'crossover', 'swap_star', 'relocate_intra_2', 'relocate_inter_2',
            'swap_intra_2', 'swap_inter_2']


# ============================================================================
# VND rápida ("VND-cache"): MISMA trayectoria que vnd() con arrays + caché por
# operador y por ruta / par de rutas + SWAP* O(L1·L2) + evaluación en paralelo.
# ============================================================================

_NONE = -1e300

# Clasificación de operadores (códigos de OP_NAMES)
#   intra (por ruta):                       0, 1, 2, 8, 10   clave = r
#   pares dirigidos, orden (r1, i, r2):     3, 9             clave = (r1, i, r2)
#   pares r1<r2,     orden (r1, i, r2):     4, 11            clave = (r1, i, r2)
#   pares r1<r2,     orden (r1, r2):        5, 6             clave = (r1, r2)
#   SWAP* (mejor mejora), pares r1<r2:      7                clave = (Δ, r1, i, r2)
_IS_INTRA = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0], np.int64)
_DIRECTED = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0], np.int64)
_KEY_I = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1], np.int64)   # la clave usa i
_PIDX = np.array([-1, -1, -1, 0, 1, 2, 3, 4, -1, 5, -1, 6], np.int64)  # índice compacto inter


# ------------------------------------------------------------------ utilidades
@njit(cache=True)
def _vf_load(rt, ln, r, dem):
    s = 0.0
    for k in range(ln[r]):
        s += dem[rt[r, k]]
    return s


@njit(cache=True)
def _vf_route_cost(rt, ln, r, D, base):
    L = ln[r]
    if L == 0:
        return 0.0
    c = D[base, rt[r, 0]]
    for i in range(L - 1):
        c += D[rt[r, i], rt[r, i + 1]]
    return c + D[rt[r, L - 1], base]


@njit(cache=True)
def _vf_total_cost(rt, ln, D, base):
    t = 0.0
    for r in range(rt.shape[0]):
        t += _vf_route_cost(rt, ln, r, D, base)
    return t


@njit(cache=True)
def _vf_pop(rt, ln, r, i):
    v = rt[r, i]
    for k in range(i, ln[r] - 1):
        rt[r, k] = rt[r, k + 1]
    ln[r] -= 1
    return v


@njit(cache=True)
def _vf_insert(rt, ln, r, pos, v):
    for k in range(ln[r], pos, -1):
        rt[r, k] = rt[r, k - 1]
    rt[r, pos] = v
    ln[r] += 1


# ------------------------------------------------- escaneos intra (una ruta)
# Devuelven (found, a, b, c): primer movimiento de mejora en el orden original.
@njit(cache=True)
def _sc_relocate_intra(rt, ln, r, D, base):
    L = ln[r]
    if L <= 2:
        return False, 0, 0, 0
    for i in range(L):
        c = rt[r, i]
        u = base if i == 0 else rt[r, i - 1]
        v = base if i == L - 1 else rt[r, i + 1]
        drem = D[u, c] + D[c, v] - D[u, v]
        for t in range(L):
            if t == i:
                continue
            p = base if t == 0 else (rt[r, t - 1] if t - 1 < i else rt[r, t])
            q = base if t == L - 1 else (rt[r, t] if t < i else rt[r, t + 1])
            if t - 1 < i <= t:
                continue
            if D[p, c] + D[c, q] - D[p, q] - drem < -1e-9:
                return True, i, t, 0
    return False, 0, 0, 0


@njit(cache=True)
def _sc_swap_intra(rt, ln, r, D, base):
    L = ln[r]
    for i in range(L):
        for j in range(i + 1, L):
            A = rt[r, i]; B = rt[r, j]
            ui = base if i == 0 else rt[r, i - 1]
            vi = base if i == L - 1 else rt[r, i + 1]
            uj = base if j == 0 else rt[r, j - 1]
            vj = base if j == L - 1 else rt[r, j + 1]
            if j == i + 1:
                d = D[ui, B] + D[B, A] + D[A, vj] - D[ui, A] - D[A, B] - D[B, vj]
            else:
                d = (D[ui, B] + D[B, vi] + D[uj, A] + D[A, vj]
                     - D[ui, A] - D[A, vi] - D[uj, B] - D[B, vj])
            if d < -1e-9:
                return True, i, j, 0
    return False, 0, 0, 0


@njit(cache=True)
def _sc_two_opt_intra(rt, ln, r, D, base):
    L = ln[r]
    if L <= 2:
        return False, 0, 0, 0
    for i in range(L - 1):
        u = base if i == 0 else rt[r, i - 1]
        a = rt[r, i]
        for j in range(i + 1, L):
            if i == 0 and j == L - 1:
                continue
            b = rt[r, j]
            v = base if j == L - 1 else rt[r, j + 1]
            d = D[u, b] + D[a, v] - D[u, a] - D[b, v]
            if d < -1e-9:
                return True, i, j, 0
    return False, 0, 0, 0


@njit(cache=True)
def _sc_relocate_intra_2(rt, ln, r, D, base):
    L = ln[r]
    if L <= 3:
        return False, 0, 0, 0
    T = L - 2
    for i in range(L - 1):
        a = rt[r, i]; b = rt[r, i + 1]
        u = base if i == 0 else rt[r, i - 1]
        v = base if i + 2 >= L else rt[r, i + 2]
        drem = D[u, a] + D[a, b] + D[b, v] - D[u, v]
        for j in range(T + 1):
            if j == i:
                continue
            # temp = ruta sin (a, b): temp[k] = rt[k] si k < i, rt[k+2] si no
            p = base if j == 0 else (rt[r, j - 1] if j - 1 < i else rt[r, j + 1])
            q = base if j == T else (rt[r, j] if j < i else rt[r, j + 2])
            for rev in range(2):
                x = a if rev == 0 else b
                y = b if rev == 0 else a
                dins = D[p, x] + D[x, y] + D[y, q] - D[p, q]
                if dins - drem < -1e-9:
                    return True, i, j, rev
    return False, 0, 0, 0


@njit(cache=True)
def _sc_swap_intra_2(rt, ln, r, D, base):
    L = ln[r]
    if L < 4:
        return False, 0, 0, 0
    for i in range(L - 1):
        A = rt[r, i]; B = rt[r, i + 1]
        u = base if i == 0 else rt[r, i - 1]
        v = rt[r, i + 2] if i + 2 < L else base
        for j in range(i + 2, L - 1):
            C = rt[r, j]; Dn = rt[r, j + 1]
            p = rt[r, j - 1]
            q = rt[r, j + 2] if j + 2 < L else base
            if j == i + 2:
                d = D[u, C] + D[Dn, A] + D[B, q] - D[u, A] - D[B, C] - D[Dn, q]
            else:
                d = (D[u, C] + D[Dn, v] + D[p, A] + D[B, q]
                     - D[u, A] - D[B, v] - D[p, C] - D[Dn, q])
            if d < -1e-9:
                return True, i, j, 0
    return False, 0, 0, 0


@njit(cache=True)
def _sc_intra(op, rt, ln, r, D, base):
    if op == 0:
        return _sc_relocate_intra(rt, ln, r, D, base)
    if op == 1:
        return _sc_swap_intra(rt, ln, r, D, base)
    if op == 2:
        return _sc_two_opt_intra(rt, ln, r, D, base)
    if op == 8:
        return _sc_relocate_intra_2(rt, ln, r, D, base)
    return _sc_swap_intra_2(rt, ln, r, D, base)


@njit(cache=True)
def _ap_intra(op, rt, ln, r, a, b, c):
    if op == 0:                          # relocate: quitar i=a, insertar en t=b
        v = _vf_pop(rt, ln, r, a)
        _vf_insert(rt, ln, r, b, v)
    elif op == 1:                        # swap i=a, j=b
        t = rt[r, a]; rt[r, a] = rt[r, b]; rt[r, b] = t
    elif op == 2:                        # invertir a..b
        i = a; j = b
        while i < j:
            t = rt[r, i]; rt[r, i] = rt[r, j]; rt[r, j] = t
            i += 1; j -= 1
    elif op == 8:                        # mover par (a, a+1) al hueco b, invertido si c
        x = rt[r, a]; y = rt[r, a + 1]
        _vf_pop(rt, ln, r, a)
        _vf_pop(rt, ln, r, a)
        if c == 1:
            t = x; x = y; y = t
        _vf_insert(rt, ln, r, b, x)
        _vf_insert(rt, ln, r, b + 1, y)
    else:                                # swap de pares (a,a+1) <-> (b,b+1)
        A = rt[r, a]; B = rt[r, a + 1]
        rt[r, a] = rt[r, b]; rt[r, a + 1] = rt[r, b + 1]
        rt[r, b] = A; rt[r, b + 1] = B


# ------------------------------------------------- escaneos de un par de rutas
# Devuelven (found, i, j, a, b, val).
@njit(cache=True)
def _sc_relocate_inter(rt, ln, ld, r1, r2, D, dem, Q, base):
    L1 = ln[r1]; L2 = ln[r2]
    for i in range(L1):
        c = rt[r1, i]
        u1 = base if i == 0 else rt[r1, i - 1]
        v1 = base if i == L1 - 1 else rt[r1, i + 1]
        drem = D[u1, c] + D[c, v1] - D[u1, v1]
        if ld[r2] + dem[c] > Q:
            continue
        for j in range(L2 + 1):
            p = base if j == 0 else rt[r2, j - 1]
            q = base if j == L2 else rt[r2, j]
            if D[p, c] + D[c, q] - D[p, q] - drem < -1e-9:
                return True, i, j, 0, 0, 0.0
    return False, 0, 0, 0, 0, 0.0


@njit(cache=True)
def _sc_swap_inter(rt, ln, ld, r1, r2, D, dem, Q, base):
    L1 = ln[r1]; L2 = ln[r2]
    for i in range(L1):
        c1 = rt[r1, i]
        u1 = base if i == 0 else rt[r1, i - 1]
        v1 = base if i == L1 - 1 else rt[r1, i + 1]
        for j in range(L2):
            c2 = rt[r2, j]
            if ld[r1] - dem[c1] + dem[c2] > Q or ld[r2] - dem[c2] + dem[c1] > Q:
                continue
            u2 = base if j == 0 else rt[r2, j - 1]
            v2 = base if j == L2 - 1 else rt[r2, j + 1]
            d = (D[u1, c2] + D[c2, v1] - D[u1, c1] - D[c1, v1]
                 + D[u2, c1] + D[c1, v2] - D[u2, c2] - D[c2, v2])
            if d < -1e-9:
                return True, i, j, 0, 0, 0.0
    return False, 0, 0, 0, 0, 0.0


@njit(cache=True)
def _sc_two_opt_star(rt, ln, ld, r1, r2, D, dem, Q, base):
    L1 = ln[r1]; L2 = ln[r2]
    pre1 = np.zeros(L1 + 1)
    for k in range(L1):
        pre1[k + 1] = pre1[k] + dem[rt[r1, k]]
    pre2 = np.zeros(L2 + 1)
    for k in range(L2):
        pre2[k + 1] = pre2[k] + dem[rt[r2, k]]
    for i in range(-1, L1):
        a1 = base if i == -1 else rt[r1, i]
        v1 = rt[r1, i + 1] if i + 1 < L1 else base
        for j in range(-1, L2):
            if (i == -1 and j == -1) or (i == L1 - 1 and j == L2 - 1):
                continue
            b2 = base if j == -1 else rt[r2, j]
            v2 = rt[r2, j + 1] if j + 1 < L2 else base
            d = D[a1, v2] + D[b2, v1] - D[a1, v1] - D[b2, v2]
            if d >= -1e-9:
                continue
            l1 = pre1[i + 1] + (pre2[L2] - pre2[j + 1])
            l2 = pre2[j + 1] + (pre1[L1] - pre1[i + 1])
            if l1 > Q or l2 > Q:
                continue
            return True, i, j, 0, 0, 0.0
    return False, 0, 0, 0, 0, 0.0


@njit(cache=True)
def _sc_crossover(rt, ln, ld, r1, r2, D, dem, Q, base, max_seg):
    L1 = ln[r1]; L2 = ln[r2]
    if L1 < 2 or L2 < 2:
        return False, 0, 0, 0, 0, 0.0
    for i1 in range(L1 - 1):
        s1 = 0.0
        for j1 in range(i1, min(L1, i1 + max_seg)):
            s1 += dem[rt[r1, j1]]
            if j1 == i1:
                continue
            u1 = base if i1 == 0 else rt[r1, i1 - 1]
            a1 = rt[r1, i1]; b1 = rt[r1, j1]
            v1 = base if j1 == L1 - 1 else rt[r1, j1 + 1]
            for i2 in range(L2 - 1):
                s2 = 0.0
                for j2 in range(i2, min(L2, i2 + max_seg)):
                    s2 += dem[rt[r2, j2]]
                    if j2 == i2:
                        continue
                    if ld[r1] - s1 + s2 > Q or ld[r2] - s2 + s1 > Q:
                        continue
                    u2 = base if i2 == 0 else rt[r2, i2 - 1]
                    c2 = rt[r2, i2]; d2 = rt[r2, j2]
                    v2 = base if j2 == L2 - 1 else rt[r2, j2 + 1]
                    d = (D[u1, c2] + D[d2, v1] + D[u2, a1] + D[b1, v2]
                         - D[u1, a1] - D[b1, v1] - D[u2, c2] - D[d2, v2])
                    if d < -1e-9:
                        return True, i1, j1, i2, j2, 0.0
    return False, 0, 0, 0, 0, 0.0


@njit(cache=True)
def _sc_relocate_inter_2(rt, ln, ld, r1, r2, D, dem, Q, base):
    L1 = ln[r1]; L2 = ln[r2]
    for i in range(L1 - 1):
        A = rt[r1, i]; B = rt[r1, i + 1]
        u = base if i == 0 else rt[r1, i - 1]
        v = rt[r1, i + 2] if i + 2 < L1 else base
        drem = D[u, A] + D[A, B] + D[B, v] - D[u, v]
        dab = dem[A] + dem[B]
        if ld[r2] + dab > Q:
            continue
        for j in range(L2 + 1):
            p = base if j == 0 else rt[r2, j - 1]
            q = rt[r2, j] if j < L2 else base
            if D[p, A] + D[A, B] + D[B, q] - D[p, q] - drem < -1e-9:
                return True, i, j, 0, 0, 0.0
    return False, 0, 0, 0, 0, 0.0


@njit(cache=True)
def _sc_swap_inter_2(rt, ln, ld, r1, r2, D, dem, Q, base):
    L1 = ln[r1]; L2 = ln[r2]
    for i in range(L1 - 1):
        A = rt[r1, i]; B = rt[r1, i + 1]
        u1 = base if i == 0 else rt[r1, i - 1]
        v1 = rt[r1, i + 2] if i + 2 < L1 else base
        for j in range(L2 - 1):
            C = rt[r2, j]; Dn = rt[r2, j + 1]
            if (ld[r1] - dem[A] - dem[B] + dem[C] + dem[Dn] > Q or
                    ld[r2] - dem[C] - dem[Dn] + dem[A] + dem[B] > Q):
                continue
            u2 = base if j == 0 else rt[r2, j - 1]
            v2 = rt[r2, j + 2] if j + 2 < L2 else base
            d = (D[u1, C] + D[Dn, v1] - D[u1, A] - D[B, v1]
                 + D[u2, A] + D[B, v2] - D[u2, C] - D[Dn, v2])
            if d < -1e-9:
                return True, i, j, 0, 0, 0.0
    return False, 0, 0, 0, 0, 0.0


@njit(cache=True)
def _top3_gaps(rt, ln, rd, c, D, base, tv, tg):
    """Top-3 huecos de inserción de c en la ruta rd (con todos sus clientes), ordenados
    por (coste, índice de hueco) -> desempate estable, como el buffer del original."""
    L = ln[rd]
    for k in range(3):
        tv[k] = 1e18
        tg[k] = -1
    for g in range(L + 1):
        pp = base if g == 0 else rt[rd, g - 1]
        qq = base if g == L else rt[rd, g]
        dd = D[pp, c] + D[c, qq] - D[pp, qq]
        if dd < tv[2]:
            k = 2
            while k > 0 and tv[k - 1] > dd:
                tv[k] = tv[k - 1]; tg[k] = tg[k - 1]; k -= 1
            tv[k] = dd; tg[k] = g


@njit(cache=True)
def _best_ins_without(rt, ln, rd, j, c, D, base, tv, tg):
    """Mejor hueco de c en rd sin su cliente j: el hueco fusionado (pos j) o el mejor del
    top-3 no adyacente a j. Desempate por posición en la ruta reducida (como el original)."""
    L = ln[rd]
    pp = base if j == 0 else rt[rd, j - 1]
    qq = base if j == L - 1 else rt[rd, j + 1]
    bv = D[pp, c] + D[c, qq] - D[pp, qq]
    bp = j
    for k in range(3):
        g = tg[k]
        if g < 0:
            break
        if g == j or g == j + 1:
            continue
        pos = g if g < j else g - 1
        if tv[k] < bv or (tv[k] == bv and pos < bp):
            bv = tv[k]; bp = pos
        break
    return bv, bp


@njit(cache=True)
def _sc_swap_star(rt, ln, ld, r1, r2, D, dem, Q, base):
    """SWAP* del par (r1<r2): mejor movimiento (Δ < -1e-9), primero en orden (i, j) ante
    empates. Mismo resultado que el original, en O(L1·L2) en vez de O(L1·L2·(L1+L2))."""
    L1 = ln[r1]; L2 = ln[r2]
    if L1 == 0 or L2 == 0:
        return False, 0, 0, 0, 0, 0.0
    t1v = np.empty((L1, 3)); t1g = np.empty((L1, 3), np.int64)    # c1 -> r2
    t2v = np.empty((L2, 3)); t2g = np.empty((L2, 3), np.int64)    # c2 -> r1
    for i in range(L1):
        _top3_gaps(rt, ln, r2, rt[r1, i], D, base, t1v[i], t1g[i])
    for j in range(L2):
        _top3_gaps(rt, ln, r1, rt[r2, j], D, base, t2v[j], t2g[j])
    best = -1e-9
    found = False
    bi = bj = bp1 = bp2 = 0
    for i in range(L1):
        c1 = rt[r1, i]
        a = base if i == 0 else rt[r1, i - 1]
        b = base if i == L1 - 1 else rt[r1, i + 1]
        drem1 = D[a, b] - D[a, c1] - D[c1, b]
        for j in range(L2):
            c2 = rt[r2, j]
            if ld[r1] - dem[c1] + dem[c2] > Q or ld[r2] - dem[c2] + dem[c1] > Q:
                continue
            a2 = base if j == 0 else rt[r2, j - 1]
            b2 = base if j == L2 - 1 else rt[r2, j + 1]
            drem2 = D[a2, b2] - D[a2, c2] - D[c2, b2]
            d1, p1 = _best_ins_without(rt, ln, r2, j, c1, D, base, t1v[i], t1g[i])
            d2, p2 = _best_ins_without(rt, ln, r1, i, c2, D, base, t2v[j], t2g[j])
            tot = drem1 + drem2 + d1 + d2
            if tot < best:
                best = tot; found = True
                bi = i; bj = j; bp1 = p1; bp2 = p2
    return found, bi, bj, bp1, bp2, best


@njit(cache=True)
def _sc_pair(op, rt, ln, ld, r1, r2, D, dem, Q, base, max_seg):
    if op == 3:
        return _sc_relocate_inter(rt, ln, ld, r1, r2, D, dem, Q, base)
    if op == 4:
        return _sc_swap_inter(rt, ln, ld, r1, r2, D, dem, Q, base)
    if op == 5:
        return _sc_two_opt_star(rt, ln, ld, r1, r2, D, dem, Q, base)
    if op == 6:
        return _sc_crossover(rt, ln, ld, r1, r2, D, dem, Q, base, max_seg)
    if op == 7:
        return _sc_swap_star(rt, ln, ld, r1, r2, D, dem, Q, base)
    if op == 9:
        return _sc_relocate_inter_2(rt, ln, ld, r1, r2, D, dem, Q, base)
    return _sc_swap_inter_2(rt, ln, ld, r1, r2, D, dem, Q, base)


@njit(cache=True)
def _ap_pair(op, rt, ln, r1, r2, i, j, a, b, tmp):
    if op == 3:                                      # relocate r1[i] -> r2 hueco j
        v = _vf_pop(rt, ln, r1, i)
        _vf_insert(rt, ln, r2, j, v)
    elif op == 4:                                    # swap r1[i] <-> r2[j]
        t = rt[r1, i]; rt[r1, i] = rt[r2, j]; rt[r2, j] = t
    elif op == 5:                                    # 2-opt*: intercambio de colas
        L1 = ln[r1]; L2 = ln[r2]
        m = 0
        for k in range(i + 1, L1):
            tmp[m] = rt[r1, k]; m += 1
        n1 = i + 1
        for k in range(j + 1, L2):
            rt[r1, n1] = rt[r2, k]; n1 += 1
        n2 = j + 1
        for k in range(m):
            rt[r2, n2] = tmp[k]; n2 += 1
        ln[r1] = n1; ln[r2] = n2
    elif op == 6:                                    # CROSS: r1[i..j] <-> r2[a..b]
        L1 = ln[r1]; L2 = ln[r2]
        for k in range(L1):
            tmp[k] = rt[r1, k]
        for k in range(L2):
            tmp[L1 + k] = rt[r2, k]
        w = i                                        # r1 = r1[:i] + r2[a..b] + r1[j+1:]
        for k in range(a, b + 1):
            rt[r1, w] = tmp[L1 + k]; w += 1
        for k in range(j + 1, L1):
            rt[r1, w] = tmp[k]; w += 1
        ln[r1] = w
        w = a                                        # r2 = r2[:a] + r1[i..j] + r2[b+1:]
        for k in range(i, j + 1):
            rt[r2, w] = tmp[k]; w += 1
        for k in range(b + 1, L2):
            rt[r2, w] = tmp[L1 + k]; w += 1
        ln[r2] = w
    elif op == 7:                                    # SWAP*
        c1 = _vf_pop(rt, ln, r1, i)
        c2 = _vf_pop(rt, ln, r2, j)
        _vf_insert(rt, ln, r2, a, c1)
        _vf_insert(rt, ln, r1, b, c2)
    elif op == 9:                                    # relocate par r1[i,i+1] -> r2 hueco j
        A = _vf_pop(rt, ln, r1, i)
        B = _vf_pop(rt, ln, r1, i)
        _vf_insert(rt, ln, r2, j, A)
        _vf_insert(rt, ln, r2, j + 1, B)
    else:                                            # swap de pares
        A = rt[r1, i]; B = rt[r1, i + 1]
        rt[r1, i] = rt[r2, j]; rt[r1, i + 1] = rt[r2, j + 1]
        rt[r2, j] = A; rt[r2, j + 1] = B


# ------------------------------------------------- filtro granular (opcional)
@njit(cache=True)
def _pair_close(rt, ln, r1, r2, route_of, nn, k_nn):
    """True si algún cliente de r1 tiene entre sus k vecinos un cliente de r2 o viceversa."""
    for t in range(ln[r1]):
        u = rt[r1, t]
        for q in range(k_nn):
            if route_of[nn[u, q]] == r2:
                return True
    for t in range(ln[r2]):
        u = rt[r2, t]
        for q in range(k_nn):
            if route_of[nn[u, q]] == r1:
                return True
    return False


# ------------------------------------------------- evaluación de pares
@njit(cache=True)
def _eval_pairs_ser(op, pa, pb, npairs, rt, ln, ld, D, dem, Q, base, max_seg,
                    of, oi, ov, use_nn, route_of, nn, k_nn):
    for k in range(npairs):
        r1 = pa[k]; r2 = pb[k]
        if use_nn and not _pair_close(rt, ln, r1, r2, route_of, nn, k_nn):
            of[k] = False
            continue
        f, i, j, a, b, v = _sc_pair(op, rt, ln, ld, r1, r2, D, dem, Q, base, max_seg)
        of[k] = f; oi[k] = i; ov[k] = v


@njit(parallel=True, cache=True)
def _eval_pairs_par(op, pa, pb, npairs, rt, ln, ld, D, dem, Q, base, max_seg,
                    of, oi, ov, use_nn, route_of, nn, k_nn):
    for k in prange(npairs):
        r1 = pa[k]; r2 = pb[k]
        if use_nn and not _pair_close(rt, ln, r1, r2, route_of, nn, k_nn):
            of[k] = False
            continue
        f, i, j, a, b, v = _sc_pair(op, rt, ln, ld, r1, r2, D, dem, Q, base, max_seg)
        of[k] = f; oi[k] = i; ov[k] = v


# ------------------------------------------------- núcleo VND
@njit(cache=True)
def _vnd_fast_core(rt, ln, D, dem, Q, base, max_iterations, order, max_seg,
                   par_min_pairs, record, use_nn, nn, k_nn):
    R = rt.shape[0]
    n = D.shape[0]
    ld = np.zeros(R)
    route_of = np.full(n, -1, np.int64)
    for r in range(R):
        ld[r] = _vf_load(rt, ln, r, dem)
        for k in range(ln[r]):
            route_of[rt[r, k]] = r
    # caché: estado -1 = sucio (sin calcular), 0 = sin mejora, 1 = hay movimiento
    st_in = np.full((12, R), -1, np.int8)
    # caché de pares sólo para los 7 operadores entre rutas (índice compacto _PIDX)
    st_pr = np.full((7, R, R), -1, np.int8)
    k_i = np.zeros((7, R, R), np.int32)           # i del primer/mejor movimiento del par
    k_v = np.zeros((R, R))                        # Δ del mejor SWAP* del par
    nmov = np.zeros(12, np.int64)
    dirty = np.ones((12, R), np.bool_)
    counts = np.zeros(12, np.int64)
    n_scans = np.zeros(12, np.int64)              # rutas (intra) o pares (inter) evaluados
    B = min(R, 64)                                # rutas sucias por bloque de refresco
    PB = max(2, 2 * R * B)
    pa = np.empty(PB, np.int64); pb = np.empty(PB, np.int64)
    of = np.empty(PB, np.bool_); oi = np.empty(PB, np.int64); ov = np.empty(PB)
    dl = np.empty(R, np.int64)
    isd = np.zeros(R, np.bool_)
    tmp = np.empty(2 * n + 4, np.int64)
    tr_code = np.empty(max(1, max_iterations if record else 1), np.int64)
    tr_cost = np.empty(max(1, max_iterations if record else 1))
    it = 0
    while it < max_iterations:
        improved = False
        for oo in range(order.shape[0]):
            op = order[oo]
            if op < 0 or op > 11:
                continue
            # ---- 1. refrescar la caché de este operador (sólo rutas sucias)
            nd = 0
            for r in range(R):
                if dirty[op, r]:
                    dl[nd] = r
                    nd += 1
                    dirty[op, r] = False
            if nd > 0:
                if _IS_INTRA[op] == 1:
                    n_scans[op] += nd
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
                                if x == a or (isd[x] and x < a):   # par sucio-sucio: una vez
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
                        n_scans[op] += np_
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
            # ---- 2. elegir el movimiento que el bucle original encontraría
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
            # ---- 3. aplicar (re-escaneando la ruta/par ganador para obtener el movimiento)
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
            counts[op] += 1
            if record:
                tr_code[it] = op
                tr_cost[it] = _vf_total_cost(rt, ln, D, base)
            improved = True
            break
        if not improved:
            break
        it += 1
    return counts, it, n_scans, tr_code[:it if record else 0].copy(), tr_cost[:it if record else 0].copy()


VND_MODES = ("original", "swapstar_first", "best_of_two")


def _vf_to_arrays(routes, n):
    rl = [[int(v) for v in r if v != 0] for r in routes]
    rl = [r for r in rl if len(r) > 0]
    R = len(rl)
    rt = np.zeros((R, n), np.int64)
    ln = np.zeros(R, np.int64)
    for k, r in enumerate(rl):
        rt[k, :len(r)] = r
        ln[k] = len(r)
    return rt, ln


def _vf_result(rt, ln, D, counts, it, nsc, trc, trv, return_info):
    R = rt.shape[0]
    out = [[0] + [int(v) for v in rt[k, :ln[k]]] + [0] for k in range(R) if ln[k] > 0]
    cost = float(_vf_total_cost(rt, ln, D, 0))
    stats = {OP_NAMES[k]: int(counts[k]) for k in range(12) if counts[k]}
    info = dict(trace_ops=trc, trace_cost=trv, iterations=int(it),
                pairs_evaluated=int(sum(nsc[k] for k in range(12) if _IS_INTRA[k] == 0)),
                scans_per_op={OP_NAMES[k]: int(nsc[k]) for k in range(12)})
    return out, cost, stats, info


def vnd_fast(routes, D, dem, Q, order=(0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 6, 7), max_iterations=100000,
             max_seg=3, verbose=False, granular_k="auto", parallel=True, par_min_pairs=64,
             return_info=False, mode="best_of_two"):
    """VND rápida. Misma interfaz y salida que vnd(): (rutas [0,...,0], coste, {operador: nº mejoras}).

    mode="original"       : MISMA trayectoria que vnd_original con el `order` dado (el más rápido).
    mode="swapstar_first" : la misma VND con SWAP* movido al principio de `order` (otra trayectoria;
                            idéntica a vnd_original(order=(7, ...))).
    mode="best_of_two"    : (por defecto) ejecuta las dos anteriores y devuelve la de menor coste
                            (empate: menos rutas; después "original").
    parallel     : True = evaluar en prange los pares a refrescar (>= par_min_pairs). False = todo en
                   serie: úsalo dentro de un multiarranque paralelo (procesos o hilos) para no
                   sobresuscribir núcleos ni anidar regiones paralelas.
    granular_k   : "auto" (defecto) = cfg.VND_GRANULAR_K si n >= cfg.GRANULAR_DESDE, si no None (exacta).
                   k = sólo explora pares de rutas "cercanos" (algún cliente de una tiene un
                   cliente de la otra entre sus k vecinos). No conserva la trayectoria exacta.
    return_info  : añade un 4º elemento: traza (operador y coste tras cada movimiento), iteraciones,
                   pares evaluados y, en best_of_two, el modo ganador y los costes de ambos.
    """
    if mode not in VND_MODES:
        raise ValueError(f"mode debe ser uno de {VND_MODES}")
    D = _as_D(D)
    dem = np.ascontiguousarray(dem, dtype=np.float64)
    n = D.shape[0]
    if granular_k == "auto":                 # filtro granular sólo en instancias grandes
        granular_k = cfg.VND_GRANULAR_K if n >= cfg.GRANULAR_DESDE else None
    rt, ln = _vf_to_arrays(routes, n)
    use_nn = granular_k is not None
    if use_nn:
        nn = _knn_por_bloques(D, int(granular_k), excluir_deposito=True)
        kk = nn.shape[1]
    else:
        nn = np.zeros((1, 1), np.int64); kk = 0
    order_o = np.array(order, dtype=np.int64)
    order_s = np.array([7] + [o for o in order if o != 7], dtype=np.int64)
    record = bool(return_info or verbose)
    pmp = int(par_min_pairs) if parallel else 1 << 62

    def run_one(ordr):
        r_, l_ = rt.copy(), ln.copy()
        c, it, sc, tc, tv = _vnd_fast_core(r_, l_, D, dem, float(Q), 0, int(max_iterations), ordr,
                                           int(max_seg), pmp, record, use_nn, nn, kk)
        return _vf_result(r_, l_, D, c, it, sc, tc, tv, return_info)

    if mode == "original":
        res = run_one(order_o)
        res[3]['mode'] = "original"
    elif mode == "swapstar_first":
        res = run_one(order_s)
        res[3]['mode'] = "swapstar_first"
    else:
        # una tras otra, cada una con todos los hilos (medido: más rápido que ejecutarlas a la vez,
        # porque swapstar_first suele tardar 2-4x más y el otro hilo quedaría ocioso)
        both = [run_one(order_o), run_one(order_s)]
        k = 1 if (both[1][1], len(both[1][0])) < (both[0][1], len(both[0][0])) else 0
        res = both[k]
        res[3].update(mode="best_of_two", winner=VND_MODES[k],
                      costs={"original": both[0][1], "swapstar_first": both[1][1]})
    out, cost, stats, info = res
    if verbose:
        for c, v in zip(info['trace_ops'], info['trace_cost']):
            print('mejora', int(c), v)
    if return_info:
        return out, cost, stats, info
    return out, cost, stats
