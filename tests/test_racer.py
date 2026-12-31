"""Tests: factibilidad, equivalencias y determinismo. Usa X-n101-k25 (instances/ o espejo)."""
import os

import numpy as np
import pytest

import racer as R

INST = "X-n101-k25"


@pytest.fixture(scope="module")
def inst():
    return R.get_instance(INST)


def _ok(routes, cost, I):
    ok, err = R.check_solution(routes, I["demand"], I["capacity"])
    assert ok, err
    assert np.isclose(R.routes_cost(routes, I["D"]), cost)


def test_instance(inst):
    assert inst["D"].dtype == np.float32           # D exacta en float32
    assert inst["bks"] == 27591


@pytest.mark.parametrize("mode", R.VND_MODES)
def test_vnd_improves_cw(inst, mode):
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    s0 = R.clarke_wright(D, d, Q)
    s, c, _ = R.vnd_fast(s0, D, d, Q, mode=mode)
    _ok(s, c, inst)
    assert c <= R.routes_cost(s0, D) + 1e-9


def test_float32_equals_float64(inst):
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    a = R.rre_lazy_vnd(D, d, Q)
    b = R.rre_lazy_vnd(D.astype(np.float64), d, Q)
    assert a[0] == b[0] and a[1] == b[1]


def test_rre_ep_vnd_contains_rre_vnd(inst):
    """El nivel inicial de RRE-EP-VND es RRE lazy + VND: nunca puede ser peor."""
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    s0, c0, i0 = R.rre_lazy_vnd(D, d, Q)
    s, c, i = R.rre_ep_vnd(D, d, Q, semillas=2, max_iter=2000)
    _ok(s, c, inst)
    _ok(i["best_cost_solution"][1], i["best_cost_solution"][0], inst)
    assert i["historia"][0][1][len(s0)] == pytest.approx(c0)
    assert i["best_cost_solution"][0] <= i0["best_cost_solution"][0] + 1e-9
    assert len(s) <= len(s0)


def test_threads_deterministic(inst):
    """Las semillas en hilos dan exactamente lo mismo que en secuencia."""
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    a = R.rre_ep_vnd(D, d, Q, semillas=4, max_iter=2000, hilos=1)
    b = R.rre_ep_vnd(D, d, Q, semillas=4, max_iter=2000, hilos=4)
    assert a[0] == b[0] and a[2]["niveles"] == b[2]["niveles"]


def test_seed_sets_nested():
    assert R.lista_semillas(8, 3)[:4] == R.lista_semillas(4, 3)
    assert R.lista_semillas(4, 0) != R.lista_semillas(4, 1)


def test_budget_contains_v01_and_stops(inst):
    """Con presupuesto, la ronda 0 es la v0.1: el resultado nunca es peor; y respeta el tiempo."""
    import time
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    a = R.rre_ep_vnd(D, d, Q, semillas=2, max_iter=2000)
    t = time.perf_counter()
    b = R.rre_ep_vnd(D, d, Q, semillas=2, max_iter=2000, tiempo=1.5)
    assert time.perf_counter() - t < 1.5 + 1.0
    assert b[2]["ep_rondas"] >= 2
    assert b[2]["best_cost_solution"][0] <= a[2]["best_cost_solution"][0] + 1e-9
    _ok(b[2]["best_cost_solution"][1], b[2]["best_cost_solution"][0], inst)


def test_budget_at_lower_bound_fixed_level():
    """En la cota inferior (X-n401: el RRE ya alcanza 29 rutas) sólo trabaja el nivel fijo."""
    I = R.get_instance("X-n401-k29")
    D, d, Q = I["D"], I["demand"], I["capacity"]
    s, c, i = R.rre_ep_vnd(D, d, Q, semillas=2, tiempo=2.0, nivel_fijo=False)
    assert i["ep_tandas"] == 0                         # nada que hacer sin nivel fijo: termina
    s, c, i = R.rre_ep_vnd(D, d, Q, semillas=2, tiempo=2.0)
    assert i["ep_nivel_fijo"] >= 1
    _ok(i["best_cost_solution"][1], i["best_cost_solution"][0], I)


def test_vndi_feasible_and_not_worse_than_parent(inst):
    """Con VNDi (por defecto) las soluciones son válidas y el resultado contiene RRE + VND."""
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    s0, c0, i0 = R.rre_lazy_vnd(D, d, Q)
    s, c, i = R.rre_ep_vnd(D, d, Q, semillas=2, max_iter=2000, max_semillas=6)
    assert i["ep_vndi"] > 0
    _ok(i["best_cost_solution"][1], i["best_cost_solution"][0], inst)
    assert i["best_cost_solution"][0] <= i0["best_cost_solution"][0] + 1e-9


@pytest.mark.parametrize("objetivo,esperado", [("coste", 1), ("rutas", 1), ("ambos", 2)])
def test_objetivo_focaliza_niveles(objetivo, esperado):
    """EP2: 'coste' y 'rutas' trabajan un único nivel objetivo (salvo nivel casi empatado), 'ambos' dos o más."""
    I = R.get_instance("X-n148-k46")
    D, d, Q = I["D"], I["demand"], I["capacity"]
    s, c, i = R.rre_ep_vnd(D, d, Q, semillas=4, semilla_base=0, max_semillas=12, objetivo=objetivo,
                           margen_tercera=0.0)
    _ok(s, c, I)
    _ok(i["best_cost_solution"][1], i["best_cost_solution"][0], I)
    assert all(len(o) == esperado for o in i["ep_objetivos"]) or esperado == 2
    if objetivo == "rutas":
        assert all(o == [min(i["niveles"])] or o[0] >= min(i["niveles"]) for o in i["ep_objetivos"])


def test_rregret_equivalente(inst):
    """Rregret con p_regret=0 y un solo tramo = RRE lazy (inserción más barata)."""
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    s0, c0, _ = R.reduce_routes_lazy(D, d, Q, track_best_cost=True)
    s1, c1, _ = R.reduce_routes_rregret(D, d, Q, p_regret=0.0, tramos=1)
    assert s0 == s1 and np.isclose(c0, c1)
    s2, c2, i2 = R.reduce_routes_rregret(D, d, Q, semilla=3)
    _ok(s2, c2, inst)
    _ok(i2["best_cost_solution"][1], i2["best_cost_solution"][0], inst)


def test_ils_factible_y_mejora(inst):
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    _, _, i0 = R.rre_lazy_vnd(D, d, Q)
    c0, s0 = i0["best_cost_solution"]
    s, c, info = R.ils([s0], D, d, Q, 1.0, cadenas=2, semilla=1, rvnd=True)
    _ok(s, c, inst)
    assert c <= c0 + 1e-6 and info["iteraciones"] > 0


@pytest.mark.parametrize("objetivo", ["coste", "rutas", "ambos"])
@pytest.mark.parametrize("politica", ["regret", "rregret"])
def test_rre_ep_ils(inst, objetivo, politica):
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    s, c, info = R.rre_ep_vnd(D, d, Q, semillas=2, tiempo=1.5, fase2="ils", objetivo=objetivo,
                              insertion_policy=politica, vnd_modo="rvnd")
    _ok(s, c, inst)
    _ok(info["best_cost_solution"][1], info["best_cost_solution"][0], inst)
    assert "ils" in info and info["ils"]["iteraciones"] > 0


# ----------------------------------------------------------------------------- v0.8: RAC / RACER / RCW / métodos
def _traj(info):
    return [tuple(x) for x in info["trajectory"]]


@pytest.mark.parametrize("gk", [None, 30])
def test_rac_racer_racercontrol_identicos(inst, gk):
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    a = R.reduce_routes_lazy(D, d, Q, granular_k=gk, track_best_cost=True)
    b = R.reduce_routes(D, d, Q, granular_k=gk, track_best_cost=True)
    c = R.reduce_routes_lazy(D, d, Q, granular_k=gk, track_best_cost=True, recompute_all=True)
    assert a[0] == b[0] == c[0]
    assert _traj(a[2]) == _traj(b[2]) == _traj(c[2])
    assert a[2]["best_cost_solution"] == b[2]["best_cost_solution"]
    assert a[2]["n_evals"] < c[2]["n_evals"]


def test_rcw_arranque0_es_cw_y_mejora(inst):
    D, d, Q = inst["D"], inst["demand"], inst["capacity"]
    s, info = R.randomized_clarke_wright(D, d, Q, n_starts=8, return_info=True, workers=2)
    _ok(s, info["best_cost"], inst)
    assert np.isclose(info["cw_cost"], R.routes_cost(R.clarke_wright(D, d, Q), D))
    assert info["best_cost"] <= info["cw_cost"] and info["n_starts"] == 8
    s2, info2 = R.randomized_clarke_wright(D, d, Q, n_starts=8, return_info=True, workers=1)
    assert info2["costs"] == info["costs"]                      # no depende de los hilos
    _, info3 = R.randomized_clarke_wright(D, d, Q, n_starts=None, tiempo=0.2, return_info=True)
    assert info3["n_starts"] >= 1 and info3["tiempo"] < 1.0


@pytest.mark.parametrize("nombre", ["CW", "RCW", "RCWg50", "RAC", "RAC-control", "RACER", "RACERg30",
                                    "RACER[r2]", "RACER[Rr2]", "CI", "SWEEP-CI", "REGRET2"])
def test_constructores(inst, nombre):
    r = R.construir(nombre, inst, 0, rcw=dict(max_arranques=4))
    for c, s in (r["min_coste"], r["min_rutas"]):
        _ok(s, c, inst)


def test_nombres():
    assert R.normalizar("RRE-EP-ILS-RVNDi") == "RACER+EP-ILS-RVNDi"
    assert R.normalizar("RREg30[Rr2]-EP2-VNDi") == "RACERg30[Rr2]+EP2-VNDi"
    assert R.normalizar("RRE lazy + VND") == "RACER+VND"
    with pytest.raises(KeyError):
        R.analizar_metodo("RACER+XYZ")
    with pytest.raises(KeyError):
        R.construir("RCW[r2]", None)


@pytest.mark.parametrize("metodo", ["RACER+VND", "CW+EP-VNDi", "RCW+EP-ILS-RVNDi", "RACER+ILS-VNDi",
                                    "RACERg30+EP2-RVNDi"])
def test_resolver(inst, metodo):
    r = R.resolver(metodo, inst, 0, tiempo=1.0, rcw=dict(max_arranques=4))
    for c, s in (r["min_coste"], r["min_rutas"]):
        _ok(s, c, inst)
    assert r["tiempo"] < 1.6
    assert r["min_coste"][0] <= r["traza"][0]["coste"] + 1e-6


def test_cadena_rcw_racer(inst):
    r = R.construir("RCW>RACER", inst, 0, rcw=dict(max_arranques=8))
    for c, s in (r["min_coste"], r["min_rutas"]):
        _ok(s, c, inst)
    rcw = R.construir("RCW", inst, 0, rcw=dict(max_arranques=8))
    assert len(r["min_rutas"][1]) <= len(rcw["min_rutas"][1])
    assert r["min_coste"][0] <= rcw["min_coste"][0] + 1e-6
    q = R.resolver("RCW>RACER+ILS-RVNDi", inst, 0, tiempo=1.0, rcw=dict(max_arranques=8))
    _ok(q["min_coste"][1], q["min_coste"][0], inst)


def test_sintetica(tmp_path):
    """Instancias sintéticas S-n<n>-L<L>-s<semilla>: deterministas y con ~n/L rutas."""
    from racer.instances import generar_sintetica, read_vrp
    a = read_vrp(generar_sintetica(200, 20, 3, carpeta=str(tmp_path / "a")))
    b = read_vrp(generar_sintetica(200, 20, 3, carpeta=str(tmp_path / "b")))
    assert np.array_equal(a["D"], b["D"]) and np.array_equal(a["demand"], b["demand"])
    assert a["capacity"] == 110 and len(a["demand"]) == 201
    assert 8 <= int(np.ceil(a["demand"].sum() / a["capacity"])) <= 12


def _instancia_empates(rng, n, grid, Qf, dmax):
    xy = rng.integers(0, grid + 1, size=(n + 1, 2)).astype(float)
    if rng.random() < 0.5:
        xy[0] = grid / 2
    D = np.rint(np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)))
    dem = np.zeros(n + 1, np.int64)
    dem[1:] = rng.integers(1, dmax + 1, n)
    return D, dem, int(max(dem.max(), np.ceil(Qf * dem[1:].sum())))


@pytest.mark.parametrize("semilla", [7, 8])
def test_equivalencia_adversarial(semilla):
    """Banco adversarial reducido: muchas distancias iguales, capacidades ajustadas y K granular mínimo.
    RACER = RAC (cheapest) y RACER = control sin pereza (regret-2): trayectoria, mejor estado y estado final.
    Con K pequeño ejercita la regla I3 (cliente insertado con el escaneo completo de respaldo)."""
    rng = np.random.default_rng(semilla)
    for _ in range(60):
        n = int(rng.integers(5, 45))
        D, dem, Q = _instancia_empates(rng, n, int(rng.choice([3, 5, 8, 20])), float(rng.choice([0.05, 0.08, 0.15, 0.3])),
                                       int(rng.choice([1, 3, 10])))
        for gk in (None, 1, 2, 3, 5):
            if gk is not None and gk >= n:
                continue
            a = R.reduce_routes_lazy(D, dem, Q, granular_k=gk, track_best_cost=True)
            b = R.reduce_routes(D, dem, Q, granular_k=gk, track_best_cost=True)
            assert a[0] == b[0] and _traj(a[2]) == _traj(b[2])
            assert a[2]["best_cost_solution"] == b[2]["best_cost_solution"]
            c = R.reduce_routes_lazy(D, dem, Q, granular_k=gk, track_best_cost=True, insertion_policy="regret")
            e = R.reduce_routes_lazy(D, dem, Q, granular_k=gk, track_best_cost=True, insertion_policy="regret",
                                     recompute_all=True)
            assert c[0] == e[0] and _traj(c[2]) == _traj(e[2])


def test_trabajador_pyvrp_guarda_una_instancia(tmp_path, monkeypatch):
    """Los procesos de PyVRP viven toda la campaña: si guardan todas las matrices, agotan la memoria."""
    pytest.importorskip("pyvrp")
    from racer import pyvrp_puente
    (tmp_path / "trabajador_prueba.py").write_text(pyvrp_puente._PYVRP_SRC, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    import trabajador_prueba as t
    carpeta = os.path.join(os.path.dirname(__file__), "..", "instances")
    for i in ("X-n101-k25", "X-n106-k14"):
        t.precargar(os.path.join(carpeta, i + ".vrp"))
        assert len(t._CACHE) == 1
