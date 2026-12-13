# -*- coding: utf-8 -*-
"""Utilidades numéricas: matriz de distancias (float32 exacto) y k vecinos más cercanos."""
import numpy as np

def _as_D(D):
    """D contigua conservando float32/float64 (otros tipos -> float64)."""
    D = np.asarray(D)
    if D.dtype == np.float32 or D.dtype == np.float64:
        return np.ascontiguousarray(D)
    return np.ascontiguousarray(D, dtype=np.float64)


def _exacta_en_float32(B):
    return bool(np.all(B < 2 ** 24) and np.array_equal(B, np.rint(B)))


def _knn_por_bloques(D, k, excluir_deposito):
    """k vecinos más cercanos por fila (argsort estable), sin copiar D entera."""
    n = D.shape[0]
    k = min(k, n - (2 if excluir_deposito else 1))
    out = np.empty((n, k), np.int64)
    for i0 in range(0, n, 1024):
        B = np.array(D[i0:i0 + 1024], dtype=np.float64)
        B[np.arange(B.shape[0]), np.arange(i0, i0 + B.shape[0])] = np.inf
        if excluir_deposito:
            B[:, 0] = np.inf
        out[i0:i0 + B.shape[0]] = np.argsort(B, axis=1, kind='stable')[:, :k]
    return out
