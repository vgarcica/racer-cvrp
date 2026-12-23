# -*- coding: utf-8 -*-
"""Utilidades numéricas: matriz de distancias (float32 exacto), modo sin matriz y k vecinos más cercanos."""
import math
import numpy as np
from numba import njit

_DUMMY_D = np.zeros((1, 1), dtype=np.float32)
_DUMMY_XY = np.zeros((1, 2), dtype=np.float64)


def _as_D(D):
    """D contigua conservando float32/float64 (otros tipos -> float64)."""
    D = np.asarray(D)
    if D.dtype == np.float32 or D.dtype == np.float64:
        return np.ascontiguousarray(D)
    return np.ascontiguousarray(D, dtype=np.float64)


def _dist_args(D, coords=None, ewt="EUC_2D"):
    """Prepara (D_arr, xy_arr, d_mode, n) para núcleos Numba.
    d_mode: 0 = matriz densa D[i, j], 1 = EUC_2D (nint TSPLIB), 2 = CEIL_2D."""
    if D is not None:
        D_arr = _as_D(D)
        return D_arr, _DUMMY_XY, 0, int(D_arr.shape[0])
    if coords is None:
        raise ValueError("Se necesita matriz D o coordenadas (EUC_2D / CEIL_2D).")
    xy = np.ascontiguousarray(coords, dtype=np.float64)
    ew = str(ewt or "EUC_2D").upper()
    if ew == "EUC_2D":
        return _DUMMY_D, xy, 1, int(xy.shape[0])
    if ew == "CEIL_2D":
        return _DUMMY_D, xy, 2, int(xy.shape[0])
    raise ValueError(f"Modo sin matriz sólo soporta EUC_2D o CEIL_2D (recibido: {ewt!r}).")


@njit(cache=True)
def _dist_nb(i, j, D, xy, d_mode):
    """Distancia TSPLIB entre i y j: lectura directa de D (d_mode=0) o al vuelo desde xy (d_mode=1/2)."""
    if d_mode == 0:
        return np.float64(D[i, j])
    dx = xy[i, 0] - xy[j, 0]
    dy = xy[i, 1] - xy[j, 1]
    dist = math.sqrt(dx * dx + dy * dy)
    if d_mode == 1:
        return math.floor(dist + 0.5)
    return math.ceil(dist)


def _exacta_en_float32(B):
    return bool(np.all(B < 2 ** 24) and np.array_equal(B, np.rint(B)))


@njit(cache=True)
def _knn_post_numba(xy, idx, ed, k, d_mode, excluir_deposito):
    """Ordenación exacta por (distancia TSPLIB, ID) sobre los candidatos del cKDTree; marca filas con
    posibles empates en el borde para reconsulta exacta por radio."""
    n = xy.shape[0]
    k_q = idx.shape[1]
    out = np.empty((n, k), dtype=np.int64)
    need_ball = np.zeros(n, dtype=np.bool_)
    ball_r = np.zeros(n, dtype=np.float64)
    cand_id = np.empty(k_q, dtype=np.int64)
    cand_d = np.empty(k_q, dtype=np.float64)
    margin = 0.5 if d_mode == 1 else 0.0
    for i in range(n):
        xi = xy[i, 0]
        yi = xy[i, 1]
        m = 0
        for t in range(k_q):
            j = idx[i, t]
            if j == i or (excluir_deposito and j == 0):
                continue
            dx = xi - xy[j, 0]
            dy = yi - xy[j, 1]
            r = math.sqrt(dx * dx + dy * dy)
            d = math.floor(r + 0.5) if d_mode == 1 else math.ceil(r)
            pos = m
            while pos > 0 and (cand_d[pos - 1] > d or (cand_d[pos - 1] == d and cand_id[pos - 1] > j)):
                cand_d[pos] = cand_d[pos - 1]
                cand_id[pos] = cand_id[pos - 1]
                pos -= 1
            cand_d[pos] = d
            cand_id[pos] = j
            m += 1
        if m < k:
            need_ball[i] = True
            ball_r[i] = -1.0
            continue
        dk = cand_d[k - 1]
        if k_q < n and ed[i, k_q - 1] <= dk + margin + 1e-9:
            need_ball[i] = True
            ball_r[i] = dk + margin + 1e-7
        else:
            for t in range(k):
                out[i, t] = cand_id[t]
    return out, need_ball, ball_r


def _knn_coords(coords, k, ewt="EUC_2D", excluir_deposito=False):
    """Top-k exacto por (distancia TSPLIB, ID) en O(n log n) tiempo y O(n·k) memoria mediante cKDTree."""
    from scipy.spatial import cKDTree

    xy = np.ascontiguousarray(coords, dtype=np.float64)
    n = xy.shape[0]
    ew = str(ewt or "EUC_2D").upper()
    if ew == "EUC_2D":
        d_mode = 1
    elif ew == "CEIL_2D":
        d_mode = 2
    else:
        raise ValueError(f"_knn_coords sólo soporta EUC_2D o CEIL_2D (recibido: {ewt!r}).")
    k_lim = n - (2 if excluir_deposito else 1)
    k = min(int(k), k_lim)
    if k < 1:
        raise ValueError("k debe ser positivo y debe existir al menos un vecino")
    tree = cKDTree(xy)
    k_q = min(n, k + (2 if excluir_deposito else 1) + 24)
    ed, idx = tree.query(xy, k=k_q)
    if k_q == 1:
        ed = ed[:, None]
        idx = idx[:, None]
    ed = np.ascontiguousarray(ed, dtype=np.float64)
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    out, need_ball, ball_r = _knn_post_numba(xy, idx, ed, k, d_mode, bool(excluir_deposito))
    if np.any(need_ball):
        filas = np.flatnonzero(need_ball)
        for i in filas:
            r = float(ball_r[i])
            if r >= 0.0:
                cand = np.asarray(tree.query_ball_point(xy[i], r=r), dtype=np.int64)
            else:
                cand = np.arange(n, dtype=np.int64)
            mask = cand != i
            if excluir_deposito:
                mask &= cand != 0
            cand = cand[mask]
            if cand.size < k:
                cand = np.arange(n, dtype=np.int64)
                mask = cand != i
                if excluir_deposito:
                    mask &= cand != 0
                cand = cand[mask]
            diff = xy[cand] - xy[i]
            dist = np.sqrt((diff * diff).sum(axis=-1))
            d_ts = np.floor(dist + 0.5) if d_mode == 1 else np.ceil(dist)
            ord_c = np.lexsort((cand, d_ts))
            out[i] = cand[ord_c[:k]]
    return out


def _knn_por_bloques(D, k, excluir_deposito, coords=None, ewt="EUC_2D"):
    """k vecinos más cercanos por fila (argsort estable), sin copiar D entera.
    Usa cKDTree O(n log n) si D es None o si hay coordenadas EUC_2D/CEIL_2D con n >= 512."""
    ew = str(ewt or "").upper()
    if D is None:
        return _knn_coords(coords, k, ewt=ewt, excluir_deposito=excluir_deposito)
    n = D.shape[0]
    if coords is not None and ew in ("EUC_2D", "CEIL_2D") and n >= 512:
        return _knn_coords(coords, k, ewt=ew, excluir_deposito=excluir_deposito)
    k = min(k, n - (2 if excluir_deposito else 1))
    out = np.empty((n, k), np.int64)
    for i0 in range(0, n, 1024):
        B = np.array(D[i0:i0 + 1024], dtype=np.float64)
        B[np.arange(B.shape[0]), np.arange(i0, i0 + B.shape[0])] = np.inf
        if excluir_deposito:
            B[:, 0] = np.inf
        out[i0:i0 + B.shape[0]] = np.argsort(B, axis=1, kind='stable')[:, :k]
    return out
