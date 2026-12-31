"""HHL simulation and the cost model."""

import numpy as np
import pytest

from hhl.quantum import cli, evolution, qdk, resources, simulate, systems

FACTS = cli.load_facts()


def test_circuit_matches_spectral_method_and_converges():
    rng = np.random.default_rng(1)
    A = np.eye(12) + 0.3 * rng.standard_normal((12, 12))
    b = rng.standard_normal(12)
    exact = np.linalg.solve(A, b)
    smin = np.linalg.svd(A, compute_uv=False)[-1]
    basis = simulate.spectral_basis(A, b)
    errors = []
    for t in (9, 11):
        circuit = simulate.hhl_circuit(A, b, t, smin)
        spectral = simulate.hhl_spectral(basis, t, smin)
        assert np.linalg.norm(circuit.x - spectral.x) < 1e-10 * np.linalg.norm(exact)
        assert circuit.success == pytest.approx(spectral.success, rel=1e-10)
        errors.append(np.linalg.norm(circuit.x - exact) / np.linalg.norm(exact))
    assert errors[1] < 1e-3 and errors[1] < errors[0] / 10  # second order in 2^-t


def test_one_sparse_terms_rebuild_the_matrix():
    A = systems.load_tornado(systems.N1_FILE).A
    terms = evolution.one_sparse_terms(A)
    assert len(terms) == 4
    total = 0 * A
    for rows, columns, values in terms:
        assert len(set(rows)) == len(rows) and len(set(columns)) == len(columns)
        total = total + systems.sp.csr_matrix((values, (rows, columns)), shape=A.shape)
    assert abs(total - A).max() == 0


@pytest.mark.parametrize("name", cli.CARLEMAN[:-1])
def test_carleman_circuit_meets_its_error_target(name):
    assert cli.carleman_run(name, FACTS[name]) < 0.01


def test_coarse_one_step_circuit_meets_its_error_target():
    problem = systems.tornado_change(cli.coarse_one_step())
    exact = np.linalg.solve(problem.A.toarray(), problem.b)
    result = cli.run_circuit(problem, systems.measure(problem))
    assert systems.velocity_error(problem, result.x, exact) < 0.01


def test_full_one_step_clock_error_matches_prediction():
    s = systems.load_tornado(systems.N1_FILE)
    problem = systems.tornado_change(s)
    facts = FACTS[cli.ONE_STEP]
    t = resources.clock_qubits(facts)
    result = simulate.hhl_spectral(simulate.spectral_basis(s.A, problem.b), t, facts["sigma_min"])
    error = systems.velocity_error(problem, result.x, s.reference - problem.start)
    assert error == pytest.approx(facts["clock_coefficient"] / 4**t, rel=0.02)
    assert result.success == pytest.approx(facts["success"], rel=0.01)


def test_hardware_rule_reproduces_table_7():
    for _, _, logical, physical, t_gates, seconds, kwh in resources.TABLE_7:
        hw = resources.table_hardware(logical, t_gates)
        assert hw.physical == physical
        assert hw.seconds == pytest.approx(seconds, rel=2e-3)
        assert hw.kwh == pytest.approx(kwh, rel=2e-3)


def test_qsharp_circuit_matches_python_circuit():
    # Entries and bound are chosen so that every phase is exact in the Q# lookup tables.
    A = systems.sp.csr_matrix([[2.0, 1, 0, 1], [0, 3, -1, 0], [1, 0, 2, 0], [1, 0, 0, -2]])
    b = np.array([1.0, 2, -1, 0.5])
    smin = np.linalg.svd(A.toarray(), compute_uv=False)[-1]
    for t, steps in ((4, 1), (3, 2)):
        python = simulate.hhl_circuit(A, b, t, smin, steps)
        qsharp = qdk.simulate(A, b, t, steps, 2, smin)
        x = qsharp.x * np.sign(np.vdot(python.x, qsharp.x).real)  # the global sign is not observable
        assert np.linalg.norm(x - python.x) < 1e-5 * np.linalg.norm(python.x)
    amplified = qdk.simulate(A, b, 3, 1, 2, smin, rounds=1)
    once = simulate.hhl_circuit(A, b, 3, smin, 1).success
    assert amplified.success == pytest.approx(np.sin(3 * np.arcsin(np.sqrt(once))) ** 2, rel=1e-4)


@pytest.mark.parametrize("name", ["carleman_r02_order2_steps2", "carleman_r02_order2", "carleman_r04_order2"])
def test_qdk_gate_count_matches_cost_model(name):
    A = systems.carleman_change(f"{cli.EXAMPLES_DIR}/{name}.mat").A
    c = qdk.count(A, FACTS[name])
    ours = resources.logical_cost(FACTS[name], table_lookup=True)
    assert 4 * c.counts["cczCount"] * c.attempts == pytest.approx(ours.t_gates, rel=0.03)
