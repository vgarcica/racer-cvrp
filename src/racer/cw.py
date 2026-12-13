# -*- coding: utf-8 -*-
"""Clarke & Wright (ahorros, versión paralela) y RCW multiarranque, en numba.

RCW (v2): arranque 0 = CW clásico; arranques s > 0 = ahorros paramétricos (Altinel & Öncan 2005)
s_ij = d0i + d0j − λ·dij + μ·|d0i − d0j| + ν·(qi+qj)/q̄ con (λ, μ, ν) al azar, y selección sesgada
aleatoria de la lista de ahorros (Juan et al. 2010, P(k-ésimo par libre) ∝ β(1−β)^k). Lista de ahorros
completa o granular (pares de los k vecinos). Arranques en oleadas de `hilos` en paralelo (núcleo numba
nogil), hasta el máximo de arranques y/o el límite de tiempo (manda el primero)."""
import math
import time
from concurrent.futures import ThreadPoolExecutor
import numba
import numpy as np
from numba import njit

# ============================================================================
# Clarke & Wright (numba)
# ============================================================================
@njit
def _cw_reverse(head, nxt, prev):
    """Invertir una ruta enlazada y devolver su nueva cabeza."""
    v = head
    new_head = head
    while v != -1:
        siguiente = nxt[v]
        nxt[v] = prev[v]
        prev[v] = siguiente
        new_head = v
        v = siguiente
    return new_head


@njit
def _cw_merge_numba(n, demand, Q, i, j, savings, idx):
    # Rutas unitarias, representadas mediante listas enlazadas.
    rid = np.arange(n)
    head = np.arange(n)
    tail = np.arange(n)
    nxt = np.full(n, -1, dtype=np.int64)
    prev = np.full(n, -1, dtype=np.int64)
    active = np.ones(n, dtype=np.bool_)
    active[0] = False

    load = np.zeros(n, dtype=np.int64)
    for v in range(1, n):
        load[v] = int(demand[v])

    for k in idx:
        if savings[k] <= 0:
            break

        a, b = i[k], j[k]
        ra, rb = rid[a], rid[b]

        if ra == rb or load[ra] + load[rb] > Q:
            continue

        # Mantener exactamente el orden de condiciones del baseline.
        if tail[ra] == a and head[rb] == b:
            caso = 1                 # A + B
        elif head[ra] == a and tail[rb] == b:
            caso = 2                 # B + A
        elif tail[ra] == a and tail[rb] == b:
            caso = 3                 # A + B[::-1]
        elif head[ra] == a and head[rb] == b:
            caso = 4                 # A[::-1] + B
        else:
            continue

        # Actualizar los clientes de B antes de modificar sus enlaces.
        v = head[rb]
        while v != -1:
            rid[v] = ra
            v = nxt[v]

        if caso == 3:
            old_head = head[rb]
            head[rb] = _cw_reverse(head[rb], nxt, prev)
            tail[rb] = old_head
        elif caso == 4:
            old_head = head[ra]
            head[ra] = _cw_reverse(head[ra], nxt, prev)
            tail[ra] = old_head

        if caso == 2:
            # B + A, pero el identificador superviviente sigue siendo ra.
            nxt[tail[rb]] = head[ra]
            prev[head[ra]] = tail[rb]
            head[ra] = head[rb]
        else:
            # A + B, tras las inversiones necesarias.
            nxt[tail[ra]] = head[rb]
            prev[head[rb]] = tail[ra]
            tail[ra] = tail[rb]

        load[ra] += load[rb]
        active[rb] = False

    return head, nxt, active


def _comprobar_memoria(n_pares, bytes_por_par, que):
    """MemoryError anticipado si la lista de ahorros no cabe holgadamente en la RAM libre (evita que el sistema
    se quede paginando). Sin psutil no se comprueba."""
    try:
        import psutil
        libre = psutil.virtual_memory().available
    except ImportError:
        return
    nec = n_pares * bytes_por_par
    if nec > 0.7 * libre:
        raise MemoryError(f"{que}: lista de ahorros de {n_pares:,} pares ~ {nec / 2**30:.1f} GB "
                          f"(RAM libre {libre / 2**30:.1f} GB); use la versión granular (gK)")


def clarke_wright(D, demand, Q):
    n = D.shape[0]
    _comprobar_memoria((n - 1) * (n - 2) // 2, 48, "CW")

    # Mismos pares, ahorros y desempates que el baseline.
    i, j = np.triu_indices(n - 1, 1)
    i += 1
    j += 1
    savings = D[0, i] + D[0, j] - D[i, j]
    idx = np.argsort(-savings, kind="stable")

    head, nxt, active = _cw_merge_numba(
        n, np.asarray(demand), Q, i, j, savings, idx
    )

    # El diccionario original conserva el orden de sus claves
    # supervivientes: aquí se reproduce recorriendo ra en orden.
    solution = []
    for ra in range(1, n):
        if active[ra]:
            route = [0]
            v = int(head[ra])
            while v != -1:
                route.append(v)
                v = int(nxt[v])
            route.append(0)
            solution.append(route)

    return solution


# ============================================================================
# RCW: CW paramétrico + selección sesgada, multiarranque
# ============================================================================
@njit(cache=True)
def _rcw_reverse(head, nxt, prev):
    v = head; new_head = head
    while v != -1:
        s = nxt[v]; nxt[v] = prev[v]; prev[v] = s; new_head = v; v = s
    return new_head


@njit(cache=True, nogil=True)
def _rcw_core(n, dem, Q, D, pi, pj, ps, beta, seed):
    """Fusiones de CW sobre los pares (pi, pj) con ahorros ps (> 0). beta = 0: orden estricto (CW);
    beta > 0: en cada paso se toma el k-ésimo par aún no usado, k ~ Geométrica(beta)."""
    np.random.seed(seed)
    P = ps.shape[0]
    idx = np.argsort(-ps, kind="mergesort")       # estable: arranque 0 = CW exacto
    rid = np.arange(n); head = np.arange(n); tail = np.arange(n)
    nxt = np.full(n, -1, np.int64); prev = np.full(n, -1, np.int64)
    active = np.ones(n, np.bool_); active[0] = False
    load = dem.astype(np.int64).copy()
    used = np.zeros(P, np.bool_)
    pos = 0
    lg = math.log(1.0 - beta) if beta > 0 else 0.0
    while True:
        while pos < P and used[pos]:
            pos += 1
        if pos >= P:
            break
        q = pos
        if beta > 0:
            k = int(math.log(1.0 - np.random.random()) / lg)
            c = 0; last = pos
            while q < P and c < k:
                q += 1
                while q < P and used[q]:
                    q += 1
                if q < P:
                    last = q; c += 1
            q = last
        used[q] = True
        e = idx[q]
        a = pi[e]; b = pj[e]
        ra = rid[a]; rb = rid[b]
        if ra == rb or load[ra] + load[rb] > Q:
            continue
        if tail[ra] == a and head[rb] == b:
            caso = 1
        elif head[ra] == a and tail[rb] == b:
            caso = 2
        elif tail[ra] == a and tail[rb] == b:
            caso = 3
        elif head[ra] == a and head[rb] == b:
            caso = 4
        else:
            continue
        v = head[rb]
        while v != -1:
            rid[v] = ra; v = nxt[v]
        if caso == 3:
            oh = head[rb]; head[rb] = _rcw_reverse(head[rb], nxt, prev); tail[rb] = oh
        elif caso == 4:
            oh = head[ra]; head[ra] = _rcw_reverse(head[ra], nxt, prev); tail[ra] = oh
        if caso == 2:
            nxt[tail[rb]] = head[ra]; prev[head[ra]] = tail[rb]; head[ra] = head[rb]
        else:
            nxt[tail[ra]] = head[rb]; prev[head[rb]] = tail[ra]; tail[ra] = tail[rb]
        load[ra] += load[rb]; active[rb] = False
    cost = 0.0
    for r in range(1, n):
        if active[r]:
            p = 0; v = head[r]
            while v != -1:
                cost += np.float64(D[p, v]); p = v; v = nxt[v]
            cost += np.float64(D[p, 0])
    return cost, head, nxt, active


@njit(cache=True, nogil=True)
def _rcw_ahorros(D, dem, pi, pj, lam, mu, nu, qbar):
    P = pi.shape[0]
    s = np.empty(P)
    for e in range(P):
        a = pi[e]; b = pj[e]
        da = np.float64(D[0, a]); db = np.float64(D[0, b])
        s[e] = da + db - lam * np.float64(D[a, b]) + mu * abs(da - db) + nu * (dem[a] + dem[b]) / qbar
    return s


def _rcw_pares(D, k=None):
    """Pares i<j de clientes: todos (k=None) o los de la k-vecindad (simetrizada). La k-vecindad se calcula
    por bloques de filas (sin copiar D)."""
    n = D.shape[0]
    if k is None or k >= n - 2:
        _comprobar_memoria((n - 1) * (n - 2) // 2, 64, "RCW")
        i, j = np.triu_indices(n - 1, 1)
        return (i + 1).astype(np.int64), (j + 1).astype(np.int64)
    nn = np.empty((n - 1, k), np.int64)
    for i0 in range(1, n, 1024):                   # por bloques de filas: misma selección, sin copiar D
        C = np.array(D[i0:i0 + 1024, 1:], dtype=np.float64)
        C[np.arange(C.shape[0]), np.arange(i0 - 1, i0 - 1 + C.shape[0])] = np.inf
        nn[i0 - 1:i0 - 1 + C.shape[0]] = np.argpartition(C, k, axis=1)[:, :k] + 1
    a = np.repeat(np.arange(1, n), k); b = nn.ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    code = np.unique(lo.astype(np.int64) * n + hi)
    return (code // n).astype(np.int64), (code % n).astype(np.int64)


def _rcw_rutas(head, nxt, active):
    sol = []
    for r in range(1, len(head)):
        if active[r]:
            ruta = [0]; v = int(head[r])
            while v != -1:
                ruta.append(v); v = int(nxt[v])
            ruta.append(0); sol.append(ruta)
    return sol


def randomized_clarke_wright(D, dem, Q, seed=0, n_starts=16, beta=0.3, parametrico=True, lam=(0.1, 2.0),
                             mu=(0.0, 1.0), nu=(0.0, 1.0), granular_k=None, workers=None, return_info=False,
                             tiempo=None):
    """RCW multiarranque. n_starts = máximo de arranques (None = sin máximo: manda `tiempo`);
    tiempo = segundos (preparación incluida; None = sin límite). Se lanzan oleadas de `workers`
    arranques en paralelo y se para antes de una oleada que ya no cabría en el tiempo.
    Arranque 0 = CW (sobre la misma lista de pares: con granular_k no es exactamente el CW).
    Cada arranque usa su propia semilla: el resultado de un arranque no depende de los hilos.
    Devuelve las rutas (y, con return_info, info: costs, best_start, theta, cw_cost, best_cost,
    n_starts, tiempo)."""
    t0 = time.perf_counter()
    if n_starts is None and tiempo is None:
        raise ValueError("RCW necesita un límite: n_starts y/o tiempo.")
    D = np.asarray(D)
    if D.dtype not in (np.float32, np.float64):
        D = D.astype(np.float64)
    D = np.ascontiguousarray(D)
    dem = np.ascontiguousarray(dem, dtype=np.int64)
    n = D.shape[0]
    pi, pj = _rcw_pares(D, granular_k)
    qbar = float(dem[1:].mean())
    workers = workers or numba.get_num_threads()
    if n_starts is not None:
        workers = max(1, min(workers, int(n_starts)))

    def run(s):
        if s == 0:
            l, m, v, sd = 1.0, 0.0, 0.0, 0
        else:
            rng = np.random.default_rng([int(seed), s])
            l, m, v = ((rng.uniform(*lam), rng.uniform(*mu), rng.uniform(*nu)) if parametrico
                       else (1.0, 0.0, 0.0))
            sd = int(rng.integers(0, 2**31 - 1))
        ps = _rcw_ahorros(D, dem, pi, pj, l, m, v, qbar)
        keep = ps > 0
        r = _rcw_core(n, dem, int(Q), D, pi[keep], pj[keep], ps[keep], 0.0 if s == 0 else beta, sd)
        return r + ((float(l), float(m), float(v)),)

    res, s, t_ola = [], 0, 0.0
    with ThreadPoolExecutor(workers) as ex:
        while True:
            k = workers if n_starts is None else min(workers, int(n_starts) - s)
            if k <= 0:
                break
            ta = time.perf_counter()
            res += list(ex.map(run, range(s, s + k)))
            s += k
            t_ola = max(t_ola, time.perf_counter() - ta)
            if tiempo is not None and time.perf_counter() - t0 + t_ola > tiempo:
                break
    costes = [float(r[0]) for r in res]
    b = int(np.argmin(costes))
    sol = _rcw_rutas(*res[b][1:4])
    info = dict(costs=costes, best_start=b, theta=res[b][4], cw_cost=costes[0], best_cost=costes[b],
                n_starts=len(res), tiempo=time.perf_counter() - t0)
    return (sol, info) if return_info else sol
