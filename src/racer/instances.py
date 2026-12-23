# -*- coding: utf-8 -*-
"""Instancias CVRPLIB: búsqueda local / descarga, lectura (.vrp/.sol), coste y validación."""
import ctypes
import math
import numpy as np
import os
import re
import urllib.request
from . import config as cfg
from .utils import _exacta_en_float32


def _memoria_disponible_bytes():
    """Estimación en bytes de la RAM disponible (respetando límites cgroup en Linux y RAM física en Windows).
    Devuelve None si no puede determinarse de forma fiable."""
    # 1) Linux cgroup v2 (contenedores cloud)
    try:
        if os.path.exists('/sys/fs/cgroup/memory.max'):
            with open('/sys/fs/cgroup/memory.max', encoding='ascii') as fh:
                raw = fh.read().strip()
            if raw.isdigit():
                lim = int(raw)
                used = 0
                if os.path.exists('/sys/fs/cgroup/memory.current'):
                    with open('/sys/fs/cgroup/memory.current', encoding='ascii') as fh:
                        cur = fh.read().strip()
                    if cur.isdigit():
                        used = int(cur)
                return max(0, lim - used)
    except OSError:
        pass
    # 2) Linux cgroup v1
    try:
        p_lim = '/sys/fs/cgroup/memory/memory.limit_in_bytes'
        if os.path.exists(p_lim):
            with open(p_lim, encoding='ascii') as fh:
                raw = fh.read().strip()
            if raw.isdigit():
                lim = int(raw)
                if lim < (1 << 60):
                    used = 0
                    p_cur = '/sys/fs/cgroup/memory/memory.usage_in_bytes'
                    if os.path.exists(p_cur):
                        with open(p_cur, encoding='ascii') as fh:
                            cur = fh.read().strip()
                        if cur.isdigit():
                            used = int(cur)
                    return max(0, lim - used)
    except OSError:
        pass
    # 3) Linux /proc/meminfo
    try:
        if os.path.exists('/proc/meminfo'):
            with open('/proc/meminfo', encoding='ascii') as fh:
                for ln in fh:
                    if ln.startswith('MemAvailable:'):
                        parts = ln.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return int(parts[1]) * 1024
    except OSError:
        pass
    # 4) Windows GlobalMemoryStatusEx
    if os.name == 'nt':
        try:
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPhys)
        except Exception:
            pass
    return None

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


def get_instance(name, sin_matriz=None):
    """Instancia por nombre (carpeta cfg.DATA_DIR o espejo) o por ruta a un .vrp (con el .sol
    al lado, si existe). Añade 'bks' (coste del .sol o None)."""
    if name.endswith('.vrp') and os.path.exists(name):
        inst = read_vrp(name, sin_matriz=sin_matriz)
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
    inst = read_vrp(p, sin_matriz=sin_matriz)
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
def read_vrp(path, sin_matriz=None):
    """Lee una instancia CVRPLIB. Devuelve dict con D (NxN o None en modo sin matriz), demand (int64),
    capacity, coords (o None), ewt, n, name.
    Soporta EUC_2D, CEIL_2D, ATT, GEO y EXPLICIT (FULL_MATRIX, LOWER_ROW,
    LOWER_DIAG_ROW, UPPER_ROW, UPPER_DIAG_ROW). Reordena para que el depósito sea 0.
    Si sin_matriz es True (o None con n > cfg.DENSE_MAX_N en EUC_2D/CEIL_2D), omite D (O(n) memoria)."""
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
        usar_sin_matriz = False
        if ewt in ('EUC_2D', 'CEIL_2D') and coords is not None:
            if sin_matriz is not None:
                usar_sin_matriz = bool(sin_matriz)
            elif n > cfg.DENSE_MAX_N:
                usar_sin_matriz = True
            elif cfg.DENSE_MAX_RAM_FRAC and cfg.DENSE_MAX_RAM_FRAC > 0:
                mem_avail = _memoria_disponible_bytes()
                if mem_avail is not None:
                    bpe = 4 if cfg.D_FLOAT32 else 8
                    if (bpe * n * n) > float(cfg.DENSE_MAX_RAM_FRAC) * float(mem_avail):
                        usar_sin_matriz = True
        D = None
        if not usar_sin_matriz:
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
    if D is not None and D.dtype == np.float64 and cfg.D_FLOAT32 and _exacta_en_float32(D):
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
        if D is not None:
            D = D[np.ix_(perm, perm)]
        dem = dem[perm]
        coords = None if coords is None else coords[perm]
    if coords is not None:
        coords = np.ascontiguousarray(coords, dtype=np.float64)
    return dict(name=hdr.get('NAME', path),
                D=None if D is None else np.ascontiguousarray(D),
                demand=dem, capacity=Q, coords=coords, ewt=ewt, n=n)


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
def routes_cost(routes, D, coords=None, ewt='EUC_2D'):
    if D is not None:
        c = 0.0
        for r in routes:
            seq = [0] + [v for v in r if v != 0] + [0]
            c += sum(float(D[seq[k], seq[k + 1]]) for k in range(len(seq) - 1))
        return c
    if coords is None:
        raise ValueError("routes_cost requiere D o coords.")
    ew = str(ewt or 'EUC_2D').upper()
    if ew not in ('EUC_2D', 'CEIL_2D'):
        raise ValueError(f"routes_cost sin matriz D sólo soporta EUC_2D o CEIL_2D (recibido: {ewt!r}).")
    xy = np.asarray(coords, dtype=np.float64)
    c = 0.0
    is_euc = (ew == 'EUC_2D')
    for r in routes:
        seq = [0] + [int(v) for v in r if v != 0] + [0]
        for k in range(len(seq) - 1):
            a, b = seq[k], seq[k + 1]
            dx = xy[a, 0] - xy[b, 0]
            dy = xy[a, 1] - xy[b, 1]
            d = math.sqrt(dx * dx + dy * dy)
            c += math.floor(d + 0.5) if is_euc else math.ceil(d)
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
