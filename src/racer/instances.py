# -*- coding: utf-8 -*-
"""Instancias CVRPLIB: búsqueda local / descarga, lectura (.vrp/.sol), coste y validación."""
import math
import numpy as np
import os
import re
import urllib.request
from . import config as cfg
from .utils import _exacta_en_float32

# ============================================================================
# Instancias (CVRPLIB): descarga, lectura, coste y validación
# ============================================================================
# Orden de búsqueda: 1) carpeta local cfg.DATA_DIR ("instancias/"), 2) espejo de GitHub de PyVRP
# (conjunto X de Uchoa et al. 2017 y XXL de Arnold et al. 2019). El resto de conjuntos de CVRPLIB
# (A, B, E, F, M, P, CMT, Golden, Li, XL, ...) se descargan a mano desde
# https://galgos.inf.puc-rio.br/cvrplib/en/instances y se guardan como instancias/<nombre>.vrp y .sol
MIRRORS = [
    'https://raw.githubusercontent.com/PyVRP/Instances/main/CVRP/{name}.{ext}',
    'https://raw.githubusercontent.com/PyVRP/Instances/main/CVRP/XXL/{name}.{ext}',
]


def _download(name, ext):
    path = os.path.join(cfg.DATA_DIR, f'{name}.{ext}')
    if os.path.exists(path) and os.path.getsize(path) > 100:
        return path
    for url in MIRRORS:
        try:
            with urllib.request.urlopen(url.format(name=name, ext=ext), timeout=60) as r:
                data = r.read()
            if len(data) > 100:
                os.makedirs(cfg.DATA_DIR, exist_ok=True)
                with open(path, 'wb') as fh:
                    fh.write(data)
                return path
        except Exception:
            pass
    return None


# Instancias sintéticas para estudios de escalado (D8): S-n<n>-L<L>-s<semilla>
#   n clientes uniformes en [0, 1000]^2 (enteros), depósito en el centro, demandas uniformes en 1..10 y
#   capacidad Q = round(5.5 L), de modo que la longitud media de ruta es ~L clientes (n / L rutas).
#   Se generan en cfg.DATA_DIR la primera vez que se piden; no tienen .sol (gap vacío).
_PATRON_SINT = re.compile(r"^S-n(\d+)-L(\d+)-s(\d+)$")


def generar_sintetica(n, L, semilla=0, carpeta=None):
    """Escribe <carpeta>/S-n{n}-L{L}-s{semilla}.vrp (EUC_2D) y devuelve la ruta."""
    carpeta = carpeta or cfg.DATA_DIR
    nombre = f"S-n{n}-L{L}-s{semilla}"
    ruta = os.path.join(carpeta, nombre + ".vrp")
    if os.path.exists(ruta):
        return ruta
    rng = np.random.default_rng([int(n), int(L), int(semilla)])
    xy = rng.integers(0, 1001, size=(n, 2))
    dem = rng.integers(1, 11, size=n)
    Q = int(round(5.5 * L))
    os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as fh:
        fh.write(f"NAME : {nombre}\nCOMMENT : sintetica uniforme, ~{L} clientes por ruta (racer-cvrp)\n"
                 f"TYPE : CVRP\nDIMENSION : {n + 1}\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : {Q}\n")
        fh.write("NODE_COORD_SECTION\n1 500 500\n")
        fh.writelines(f"{i + 2} {x} {y}\n" for i, (x, y) in enumerate(xy))
        fh.write("DEMAND_SECTION\n1 0\n")
        fh.writelines(f"{i + 2} {q}\n" for i, q in enumerate(dem))
        fh.write("DEPOT_SECTION\n1\n-1\nEOF\n")
    return ruta


def get_instance(name):
    """Instancia por nombre (carpeta cfg.DATA_DIR o espejo) o por ruta a un .vrp (con el .sol
    al lado, si existe). Añade 'bks' (coste del .sol o None)."""
    if name.endswith('.vrp') and os.path.exists(name):
        inst = read_vrp(name)
        s = name[:-4] + '.sol'
        inst['bks'] = read_sol(s)[1] if os.path.exists(s) else None
        inst['ruta'] = os.path.abspath(name)
        return inst
    m = _PATRON_SINT.match(name)
    p = generar_sintetica(*map(int, m.groups())) if m else _download(name, 'vrp')
    if p is None:
        raise FileNotFoundError(
            f"{name}: no está en '{cfg.DATA_DIR}/' ni en el espejo de GitHub. Descárgala de "
            f"https://galgos.inf.puc-rio.br/cvrplib/en/instances y guárdala como "
            f"{cfg.DATA_DIR}/{name}.vrp (y la solución, si existe, como {cfg.DATA_DIR}/{name}.sol).")
    inst = read_vrp(p)
    s = None if m else _download(name, 'sol')
    inst['bks'] = read_sol(s)[1] if s else None      # sin .sol: BKS desconocida (gap vacío)
    inst['ruta'] = os.path.abspath(p)
    inst['name'] = name
    return inst

def _dist_block(A, X, ewt):
    """Distancias TSPLIB entre las filas A y todos los puntos X."""
    diff = A[:, None, :] - X[None, :, :]
    if ewt == 'EUC_2D':
        return np.floor(np.sqrt((diff ** 2).sum(-1)) + 0.5)        # nint de TSPLIB
    if ewt == 'CEIL_2D':
        return np.ceil(np.sqrt((diff ** 2).sum(-1)))
    if ewt == 'ATT':
        r = np.sqrt((diff ** 2).sum(-1) / 10.0)
        t = np.floor(r + 0.5)
        return np.where(t < r, t + 1, t)
    if ewt == 'GEO':
        def rad(x):
            deg = np.trunc(x); mn = x - deg
            return math.pi * (deg + 5.0 * mn / 3.0) / 180.0
        la, lo = rad(A[:, 0]), rad(A[:, 1])
        LA, LO = rad(X[:, 0]), rad(X[:, 1])
        q1 = np.cos(lo[:, None] - LO[None, :])
        q2 = np.cos(la[:, None] - LA[None, :])
        q3 = np.cos(la[:, None] + LA[None, :])
        G = np.floor(6378.388 * np.arccos(np.clip(0.5 * ((1 + q1) * q2 - (1 - q1) * q3), -1, 1)) + 1.0)
        G[np.all(diff == 0, axis=-1)] = 0                          # diagonal
        return G
    raise ValueError(f'EDGE_WEIGHT_TYPE no soportado: {ewt}')


# Lectura de instancias (CVRPLIB / TSPLIB)
def read_vrp(path):
    """Lee una instancia CVRPLIB. Devuelve dict con D (float64 NxN), demand (int64),
    capacity, coords (o None), depot (=0 tras reindexar), name.
    Soporta EUC_2D, CEIL_2D, ATT, GEO y EXPLICIT (FULL_MATRIX, LOWER_ROW,
    LOWER_DIAG_ROW, UPPER_ROW, UPPER_DIAG_ROW). Reordena para que el depósito sea 0."""
    with open(path, encoding='utf-8', errors='replace') as fh:
        tokens_by_line = [ln.strip() for ln in fh]
    hdr, sections, cur = {}, {}, None
    for ln in tokens_by_line:
        if not ln:
            continue
        head = ln.split()[0].rstrip(':').upper()
        if head == 'EOF':
            break
        if head.endswith('_SECTION'):
            cur = head
            sections[cur] = []
            continue
        if ':' in ln and head.replace('_', '').isalpha():   # línea de cabecera "CLAVE : valor"
            k, v = ln.split(':', 1)
            hdr[k.strip().upper()] = v.strip().strip('"')
            cur = None
            continue
        if cur is not None:
            sections[cur].extend(ln.split())
    n = int(hdr['DIMENSION'])
    Q = int(float(hdr['CAPACITY']))
    ewt = hdr.get('EDGE_WEIGHT_TYPE', 'EUC_2D').upper()
    coords = None
    if 'NODE_COORD_SECTION' in sections:
        a = np.array(sections['NODE_COORD_SECTION'], dtype=float).reshape(n, -1)
        coords = a[np.argsort(a[:, 0]), 1:3]
    if ewt == 'EXPLICIT':
        fmt = hdr.get('EDGE_WEIGHT_FORMAT', 'FULL_MATRIX').upper()
        w = np.array(sections['EDGE_WEIGHT_SECTION'], dtype=float)
        D = np.zeros((n, n))
        if fmt == 'FULL_MATRIX':
            D = w[:n * n].reshape(n, n)
        else:
            if fmt == 'LOWER_ROW':
                idx = [(r, c) for r in range(n) for c in range(r)]
            elif fmt == 'LOWER_DIAG_ROW':
                idx = [(r, c) for r in range(n) for c in range(r + 1)]
            elif fmt == 'UPPER_ROW':
                idx = [(r, c) for r in range(n) for c in range(r + 1, n)]
            elif fmt == 'UPPER_DIAG_ROW':
                idx = [(r, c) for r in range(n) for c in range(r, n)]
            else:
                raise ValueError(f'EDGE_WEIGHT_FORMAT no soportado: {fmt}')
            rr, cc = np.array(idx).T
            D[rr, cc] = w[:len(idx)]
            D[cc, rr] = w[:len(idx)]
    else:
        D = None
        for dt in ((np.float32, np.float64) if cfg.D_FLOAT32 else (np.float64,)):
            D = np.empty((n, n), dtype=dt)
            for i0 in range(0, n, 1024):      # por bloques de filas: memoria ~ n²
                B = _dist_block(coords[i0:i0 + 1024], coords, ewt)
                if dt == np.float32 and not _exacta_en_float32(B):
                    D = None                  # no cabe exacta en float32: repetir en float64
                    break
                D[i0:i0 + 1024] = B
            if D is not None:
                break
    if D.dtype == np.float64 and cfg.D_FLOAT32 and _exacta_en_float32(D):
        D = D.astype(np.float32)              # EXPLICIT con pesos enteros
    dem = np.zeros(n, dtype=np.int64)
    if 'DEMAND_SECTION' in sections:
        a = np.array(sections['DEMAND_SECTION'], dtype=np.int64).reshape(n, 2)
        dem[a[:, 0] - 1] = a[:, 1]
    depot = 0
    if 'DEPOT_SECTION' in sections:
        ds = [int(x) for x in sections['DEPOT_SECTION'] if int(x) > 0]
        if ds:
            depot = ds[0] - 1
    if depot != 0:                       # reindexar para que el depósito sea el nodo 0
        perm = np.r_[depot, np.delete(np.arange(n), depot)]
        D = D[np.ix_(perm, perm)]
        dem = dem[perm]
        coords = None if coords is None else coords[perm]
    return dict(name=hdr.get('NAME', path), D=np.ascontiguousarray(D),
                demand=dem, capacity=Q, coords=coords, n=n)


def read_sol(path):
    routes, cost = [], None
    with open(path) as fh:
        for ln in fh:
            if ln.lower().startswith('route'):
                routes.append([int(x) for x in ln.split(':')[1].split()])
            elif ln.lower().startswith('cost'):
                cost = float(ln.split()[1])
    return routes, cost


# Utilidades de solución (rutas como listas [0, ..., 0])
def routes_cost(routes, D):
    c = 0.0
    for r in routes:
        seq = [0] + [v for v in r if v != 0] + [0]
        c += sum(D[seq[k], seq[k + 1]] for k in range(len(seq) - 1))
    return c


def check_solution(routes, demand, Q):
    """Validación sin efectos secundarios (no modifica las rutas)."""
    errors = []
    n = len(demand)
    seen = np.zeros(n, dtype=np.int64)
    for k, r in enumerate(routes):
        cust = [v for v in r if v != 0]
        load = int(sum(demand[v] for v in cust))
        if load > Q:
            errors.append(f'ruta {k}: carga {load} > {Q}')
        for v in cust:
            seen[v] += 1
    dup = np.where(seen[1:] > 1)[0] + 1
    miss = np.where(seen[1:] == 0)[0] + 1
    if len(dup):
        errors.append(f'duplicados: {dup.tolist()}')
    if len(miss):
        errors.append(f'no visitados: {miss.tolist()}')
    return len(errors) == 0, errors
