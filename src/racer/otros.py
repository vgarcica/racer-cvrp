# -*- coding: utf-8 -*-
"""Otros constructores de referencia: inserción más barata (CI), Sweep + CI y regret-2 (monohilo)."""
import numpy as np
from numba import njit


@njit
def _ci_best_gap(D, nxt, u):
    """Mejor hueco para insertar u en la ruta actual."""
    best = np.inf
    left = -1
    a = 0

    while True:
        b = nxt[a]
        delta = D[a, u] + D[u, b] - D[a, b]

        # Desempate determinista por identificador del nodo izquierdo.
        if delta < best or (
            delta == best and (left < 0 or a < left)
        ):
            best = delta
            left = a

        if b == 0:
            break

        a = b

    return best, left


@njit
def _ci_core(D, dem, Q):
    n = len(dem)

    pending = np.ones(n, dtype=np.bool_)
    pending[0] = False

    # Rutas representadas mediante sucesores.
    nxt = np.zeros(n, dtype=np.int64)
    heads = np.empty(n, dtype=np.int64)

    # Mejor inserción conocida para cada cliente pendiente.
    best = np.empty(n, dtype=np.float64)
    left = np.empty(n, dtype=np.int64)

    remaining = n - 1
    nr = 0

    while remaining > 0:
        # Semilla: cliente pendiente más lejano al depósito.
        # En empate gana el identificador menor.
        seed = -1
        farthest = -np.inf

        for u in range(1, n):
            if pending[u] and D[0, u] > farthest:
                seed = u
                farthest = D[0, u]

        pending[seed] = False
        remaining -= 1
        load = dem[seed]

        # Nueva ruta: 0 -> seed -> 0.
        nxt[0] = seed
        nxt[seed] = 0

        for u in range(1, n):
            if pending[u] and load + dem[u] <= Q:
                best[u], left[u] = _ci_best_gap(D, nxt, u)

        while True:
            chosen = -1
            delta = np.inf

            # Mejor cliente factible para la ruta actual.
            # En empate gana el identificador menor.
            for u in range(1, n):
                if pending[u] and load + dem[u] <= Q:
                    if best[u] < delta:
                        chosen = u
                        delta = best[u]

            if chosen == -1:
                break

            # Sustituir el arco a -> b por a -> chosen -> b.
            a = left[chosen]
            b = nxt[a]

            nxt[a] = chosen
            nxt[chosen] = b

            pending[chosen] = False
            remaining -= 1
            load += dem[chosen]

            # Actualización incremental de las mejores inserciones.
            for u in range(1, n):
                if not pending[u] or load + dem[u] > Q:
                    continue

                if left[u] == a:
                    # Su mejor hueco desapareció: recalcular.
                    best[u], left[u] = _ci_best_gap(D, nxt, u)

                else:
                    # Su mejor hueco sigue existiendo.
                    # Solo pueden mejorarlo los dos arcos nuevos.
                    for x in (a, chosen):
                        y = nxt[x]
                        d = D[x, u] + D[u, y] - D[x, y]

                        if d < best[u] or (
                            d == best[u] and x < left[u]
                        ):
                            best[u] = d
                            left[u] = x

        heads[nr] = nxt[0]
        nr += 1

    return heads[:nr], nxt


def cheapest_insertion(D, demand, Q):
    """
    Cheapest insertion secuencial.

    - Semilla de ruta: cliente más lejano al depósito.
    - Inserción: menor incremento de coste factible.
    - Desempates deterministas.
    - Sin aleatoriedad ni búsqueda local.
    """
    D = np.ascontiguousarray(D, dtype=np.float64)
    dem = np.ascontiguousarray(demand, dtype=np.float64)
    Q = float(Q)

    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D debe ser una matriz cuadrada.")

    n = D.shape[0]

    if n < 1 or dem.shape != (n,):
        raise ValueError("Dimensiones incompatibles.")

    if not np.isfinite(Q) or Q <= 0:
        raise ValueError("Q debe ser positiva y finita.")

    if not np.isfinite(dem).all() or np.any(dem < 0):
        raise ValueError("Las demandas deben ser finitas y no negativas.")

    if dem[0] != 0 or np.any(dem[1:] > Q):
        raise ValueError("Demanda del depósito distinta de 0 o cliente > Q.")

    heads, nxt = _ci_core(D, dem, Q)

    solution = []

    for head in heads:
        route = [0]
        v = int(head)

        while v != 0:
            route.append(v)
            v = int(nxt[v])

        route.append(0)
        solution.append(route)

    return solution


def sweep_cheapest_insertion(
    D, demand, Q, coords,
    n_starts=1,
    both_directions=False,
):
    """
    Sweep angular + cheapest insertion dentro de cada grupo.

    - Agrupación respetando capacidad.
    - Inicios repartidos por posiciones del orden angular.
    - Opcionalmente ambos sentidos de barrido.
    - Sin aleatoriedad ni búsqueda local.
    - Conserva la solución de menor coste.
    """
    if coords is None:
        raise ValueError(
            "SWEEP-CI necesita coordenadas reales de la instancia."
        )

    if (
        isinstance(n_starts, (bool, np.bool_))
        or not isinstance(n_starts, (int, np.integer))
        or n_starts < 1
    ):
        raise ValueError("n_starts debe ser un entero >= 1.")

    D = np.asarray(D, dtype=np.float64)
    dem = np.asarray(demand, dtype=np.float64)
    xy = np.asarray(coords, dtype=np.float64)
    Q = float(Q)

    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D debe ser cuadrada.")

    n = D.shape[0]

    if n < 1 or dem.shape != (n,):
        raise ValueError("Dimensiones de demandas incompatibles.")

    if xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError("coords debe tener forma (n, 2) y ser finita.")

    if not np.isfinite(Q) or Q <= 0:
        raise ValueError("Q debe ser positiva y finita.")

    if (
        not np.isfinite(dem).all()
        or np.any(dem < 0)
        or dem[0] != 0
        or np.any(dem[1:] > Q)
    ):
        raise ValueError("Demandas inválidas.")

    if n == 1:
        return []

    # Orden angular; en empate, identificador menor.
    clients = np.arange(1, n, dtype=np.int64)
    angles = np.arctan2(
        xy[1:, 1] - xy[0, 1],
        xy[1:, 0] - xy[0, 0],
    )
    angular_order = clients[
        np.argsort(angles, kind="stable")
    ]

    m = len(clients)
    starts = min(int(n_starts), m)

    # Posiciones iniciales distintas y reproducibles.
    offsets = [
        s * m // starts
        for s in range(starts)
    ]

    directions = (1, -1) if both_directions else (1,)

    best_solution = None
    best_cost = np.inf

    def build_cluster(group):
        # Ordenar IDs conserva desempates por identificador original.
        nodes = np.array(
            [0] + sorted(group),
            dtype=np.int64,
        )

        sub_D = D[np.ix_(nodes, nodes)]
        sub_dem = dem[nodes]

        # Todo el grupo cabe en un vehículo:
        # CI debe devolver exactamente una ruta.
        local_solution = cheapest_insertion(
            sub_D, sub_dem, Q
        )

        if len(local_solution) != 1:
            raise RuntimeError(
                "El grupo Sweep no produjo una única ruta. "
                "Comprueba capacidad y demandas."
            )

        return [
            int(nodes[v])
            for v in local_solution[0]
        ]

    for offset in offsets:
        for direction in directions:
            positions = (
                offset + direction * np.arange(m)
            ) % m
            order = angular_order[positions]

            solution = []
            group = []
            load = 0.0

            for value in order:
                u = int(value)

                if group and load + dem[u] > Q:
                    solution.append(build_cluster(group))
                    group = []
                    load = 0.0

                group.append(u)
                load += dem[u]

            if group:
                solution.append(build_cluster(group))

            cost = sum(
                np.float64(D[a, b])
                for route in solution
                for a, b in zip(route, route[1:])
            )

            # En empate conserva la primera construcción.
            if best_solution is None or cost < best_cost:
                best_solution = solution
                best_cost = cost

    return best_solution


@njit
def _regret2_core(D, dem, Q):
    n = len(dem)

    pending = np.ones(n, dtype=np.bool_)
    pending[0] = False

    # Cada ruta tiene cabeza y carga propias.
    # nxt[v] indica el sucesor de un cliente; 0 = depósito.
    heads = np.zeros(n, dtype=np.int64)
    loads = np.zeros(n, dtype=np.float64)
    nxt = np.zeros(n, dtype=np.int64)

    if n == 1:
        return heads[:0], nxt

    # Primera semilla: cliente más lejano al depósito.
    seed = 1
    for u in range(2, n):
        if D[0, u] > D[0, seed]:
            seed = u

    heads[0] = seed
    loads[0] = dem[seed]
    pending[seed] = False

    nr = 1
    remaining = n - 2

    while remaining > 0:
        chosen = -1
        chosen_route = -1
        chosen_left = -1

        max_regret = -np.inf
        chosen_cost = np.inf

        for u in range(1, n):
            if not pending[u]:
                continue

            # Alternativa inicial: abrir una ruta nueva.
            c1 = D[0, u] + D[u, 0]
            c2 = np.inf
            route1 = nr
            left1 = 0

            for r in range(nr):
                if loads[r] + dem[u] > Q:
                    continue

                # Mejor hueco de esta ruta.
                route_cost = np.inf
                route_left = -1

                a = 0
                b = heads[r]

                while True:
                    delta = D[a, u] + D[u, b] - D[a, b]

                    if delta < route_cost or (
                        delta == route_cost
                        and (route_left < 0 or a < route_left)
                    ):
                        route_cost = delta
                        route_left = a

                    if b == 0:
                        break

                    a = b
                    b = nxt[a]

                # Mantener las dos mejores alternativas
                # correspondientes a rutas distintas.
                if route_cost < c1 or (
                    route_cost == c1 and r < route1
                ):
                    c2 = c1
                    c1 = route_cost
                    route1 = r
                    left1 = route_left

                elif route_cost < c2:
                    c2 = route_cost

            # Si solo puede abrir ruta nueva, tiene prioridad.
            regret = c2 - c1

            # Desempates: menor c1 y después menor ID.
            # El recorrido ascendente conserva el menor ID.
            if (
                chosen == -1
                or regret > max_regret
                or (
                    regret == max_regret
                    and c1 < chosen_cost
                )
            ):
                chosen = u
                chosen_route = route1
                chosen_left = left1
                max_regret = regret
                chosen_cost = c1

        u = chosen
        r = chosen_route
        a = chosen_left

        if r == nr:
            # Abrir ruta nueva.
            heads[r] = u
            nxt[u] = 0
            loads[r] = dem[u]
            nr += 1

        else:
            # Insertar en una ruta existente.
            if a == 0:
                nxt[u] = heads[r]
                heads[r] = u
            else:
                nxt[u] = nxt[a]
                nxt[a] = u

            loads[r] += dem[u]

        pending[u] = False
        remaining -= 1

    return heads[:nr], nxt


def regret2_insertion(D, demand, Q):
    """
    Regret-2 entre rutas, incluyendo apertura de ruta nueva.

    Determinista, monohilo y sin búsqueda local.
    Admite D float32 o float64 sin convertir float32 a float64.
    """
    D = np.asarray(D)

    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D debe ser una matriz cuadrada.")

    if D.dtype not in (np.dtype("float32"), np.dtype("float64")):
        D = D.astype(np.float64)

    D = np.ascontiguousarray(D)
    dem = np.ascontiguousarray(demand, dtype=np.float64)
    Q = float(Q)

    n = D.shape[0]

    if n < 1 or dem.shape != (n,):
        raise ValueError("Dimensiones incompatibles.")

    if not np.isfinite(Q) or Q <= 0:
        raise ValueError("Q debe ser positiva y finita.")

    if (
        not np.isfinite(dem).all()
        or np.any(dem < 0)
        or dem[0] != 0
        or np.any(dem[1:] > Q)
    ):
        raise ValueError("Demandas inválidas.")

    # Se presupone una matriz de distancias finitas.
    heads, nxt = _regret2_core(D, dem, Q)

    solution = []

    for head in heads:
        route = [0]
        v = int(head)

        while v != 0:
            route.append(v)
            v = int(nxt[v])

        route.append(0)
        solution.append(route)

    return solution
