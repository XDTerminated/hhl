"""HHL simulation and cost estimates for the Carleman and one-step tornado systems.

    uv run quantum <command>

Commands:
  simulate   run HHL: the complete circuit on the seven Carleman examples and an
             11x8 one-step tornado system, then the full 88x64 one-step system
  cost       cost estimates, and a comparison with Table 7
  qdk        count the gates of the same circuit in Q#, and cost it, with Microsoft's QDK
  facts      remeasure data/quantum/matrix_facts.json (a few minutes)

simulate, cost and qdk also write CSV files to output/quantum/.
"""

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from ..tornado.config import REPO_DIR
from ..tornado.io import write_table
from . import resources as R

FACTS_FILE = os.path.join(REPO_DIR, "data", "quantum", "matrix_facts.json")
EXAMPLES_DIR = os.path.join(REPO_DIR, "data", "carleman", "examples")
OUTPUT_DIR = os.path.join(REPO_DIR, "output", "quantum")

CARLEMAN = [
    "carleman_r02_order1",
    "carleman_r04_order1",
    "carleman_r08_order1",
    "carleman_r02_order2_steps2",
    "carleman_r02_order2",
    "carleman_r04_order2",
    "carleman_r08_order2",
]
ONE_STEP = "tornado_n1"
# Rows of TABLE_7 (equation-specific precision) for which this repo has the matrix.
COMPARISON = [("shear", 5), ("shear_original_units", 5), ("shear_a5", 6), ("tornado_n10", 7)]


def load_facts():
    with open(FACTS_FILE) as fh:
        return json.load(fh)


def coarse_one_step():
    """The one-step system on the 11x8 grid, small enough for the complete circuit."""
    from ..tornado.export import export_tornado_hhl
    from .systems import COARSE_RUN

    with tempfile.TemporaryDirectory() as folder:
        opts = SimpleNamespace(stateTime=200, N=1, fullOnly=True, outputDir=folder)
        return export_tornado_hhl(COARSE_RUN, opts, verbose=False)[1]


def run_circuit(problem, facts):
    """The complete circuit at the size the cost model chooses, coefficients rounded."""
    from .simulate import hhl_circuit
    from .systems import round_coefficients

    A = round_coefficients(problem.A, R.coefficient_bits(facts))
    return hhl_circuit(A, problem.b, R.clock_qubits(facts), facts["sigma_min"], R.evolution_steps(facts))


def carleman_run(name, facts):
    """HHL on a Carleman example through run_carleman_hhl. Returns the velocity error."""
    from ..tornado.carleman_hhl import load_problem, run_carleman_hhl

    path = os.path.join(EXAMPLES_DIR, name + ".mat")
    p = load_problem(path)
    n = p.rawDimension

    def solver(H, rhs, metadata):
        # H = [0 A; A' 0] plus identity padding. The circuit applies its own padding.
        out = run_circuit(SimpleNamespace(A=H[:n, n : 2 * n], b=rhs[:n]), scaled)
        state = np.zeros(len(rhs))
        state[n : 2 * n] = out.x / np.linalg.norm(out.x)
        return state

    scaled = {**facts, "sigma_min": facts["sigma_min"] / p.spectralScale}
    decoded = run_carleman_hhl(path, solver).coordinates
    exact = np.linalg.solve(p.A.toarray(), p.rhs).reshape((p.liftDimension, p.steps), order="F")[1 : 1 + p.n]
    return np.linalg.norm(decoded - exact) / np.linalg.norm(exact)


def cmd_simulate():
    from .simulate import hhl_spectral, spectral_basis
    from .systems import N1_FILE, load_tornado, measure, tornado_change, velocity_error

    facts = load_facts()
    print("Complete circuit, sized for a velocity-change error below 1%")
    print(f"  {'system':28} clock  steps  bits  velocity error")
    line = "  {:28} {:5d}  {:5d}  {:4d}  {:.2e}"
    rows = []

    def report(name, f, error):
        rows.append((name, R.clock_qubits(f), R.evolution_steps(f), R.coefficient_bits(f), error))
        print(line.format(*rows[-1]), flush=True)

    for name in CARLEMAN:
        report(name, facts[name], carleman_run(name, facts[name]))
    problem = tornado_change(coarse_one_step())
    f = measure(problem)
    exact = np.linalg.solve(problem.A.toarray(), problem.b)
    report("one-step tornado, 11x8", f, velocity_error(problem, run_circuit(problem, f).x, exact))
    _write("circuit_runs.csv", ["system", "clock_qubits", "evolution_steps", "bits", "velocity_error"], rows)

    s = load_tornado(N1_FILE)
    problem = tornado_change(s)
    change = s.reference - problem.start
    v = problem.velocity
    step = np.linalg.norm(change[v]) / np.linalg.norm(s.reference[v])
    print(f"\nOne step on the 88x64 grid ({len(change):,} unknowns), exact evolution")
    print(f"The step changes the velocity by {step:.2e} of its norm. Errors are relative to that change.")
    print("  clock | full state | change only | success probability (change)")
    full_basis, change_basis = spectral_basis(s.A, s.rhs), spectral_basis(s.A, problem.b)
    rows = []
    for t in range(12, 22):
        full = hhl_spectral(full_basis, t, facts[ONE_STEP]["sigma_min"])
        part = hhl_spectral(change_basis, t, facts[ONE_STEP]["sigma_min"])
        errors = velocity_error(problem, full.x - problem.start, change), velocity_error(problem, part.x, change)
        rows.append((t, *errors, part.success))
        print("  {:5d} |  {:.2e}  |  {:.2e}   | {:.4f}".format(*rows[-1]))
    _write("one_step_clock.csv", ["clock_qubits", "full_state_error", "change_error", "success"], rows)


def cmd_cost():
    facts = load_facts()
    names = ["system", "loading", "bits", "clock", "steps", "circuit_uses", "logical", "t_gates"]
    names += [f"{hw}_{q}" for hw in ("table", "standard") for q in ("physical", "seconds", "kwh")]
    rows = []

    def estimate(name, lookup):
        c = R.logical_cost(facts[name], lookup)
        a, b = R.table_hardware(c.logical, c.t_gates), R.standard_hardware(c.logical, c.t_gates)
        loading = "table" if lookup else "excluded"
        sizes = (name, loading, c.bits, c.clock, c.steps, c.uses, c.logical, c.t_gates)
        rows.append((*sizes, a.physical, a.seconds, a.kwh, b.physical, b.seconds, b.kwh))
        return c, a, b

    print("Error in the velocity change: 1%. Loading: 'excluded' leaves out reading the matrix coefficients.")
    print("Hardware: A = rule behind Table 7 (10 ns per T gate), B = 1e-4 error rate and 1 us code cycle.\n")
    print(f"{'system':28} loading  logical   T gates |  A: physical   seconds       kWh |  B: physical   seconds")
    for name in [*CARLEMAN, ONE_STEP]:
        for lookup in (False, True):
            c, a, b = estimate(name, lookup)
            print(
                f"{name:28} {rows[-1][1]:8} {c.logical:6d}  {c.t_gates:.2e} | {a.physical:12,d}  {a.seconds:.2e}  "
                f"{a.kwh:.2e} | {b.physical:12,d}  {b.seconds:.2e}"
            )
    print("\nSame method on the systems of Table 7, hardware A")
    print(f"{'system':28} source     bits  logical   T gates     physical   seconds       kWh")
    line = "{:28} {:9} {:5d}   {:6d}  {:.2e} {:12,d}  {:.2e}  {:.2e}"
    for name, index in COMPARISON:
        label, bits, logical, physical, t_gates, seconds, kwh = R.TABLE_7[index]
        print(line.format(label, "Table 7", bits, logical, t_gates, physical, seconds, kwh))
        for lookup in (False, True):
            c, a, _ = estimate(name, lookup)
            print(line.format("  " + name, rows[-1][1], c.bits, c.logical, c.t_gates, a.physical, a.seconds, a.kwh))
    _write("cost_estimates.csv", names, rows)


def _measure(name):
    from .systems import N1_FILE, N10_FILE, carleman_change, load_tornado, measure, shear_systems, tornado_change

    if name.startswith("carleman"):
        return measure(carleman_change(os.path.join(EXAMPLES_DIR, name + ".mat")))
    if name.startswith("shear"):
        return measure(shear_systems()[name])
    return measure(tornado_change(load_tornado(N1_FILE if name == ONE_STEP else N10_FILE)))


def _qdk_row(name):
    from . import qdk
    from .systems import N1_FILE, carleman_change, load_tornado

    facts = load_facts()[name]
    if name == ONE_STEP:
        A = load_tornado(N1_FILE).A
    else:
        A = carleman_change(os.path.join(EXAMPLES_DIR, name + ".mat")).A
    c = qdk.count(A, facts)
    ours = R.logical_cost(facts, table_lookup=True)
    toffoli = (c.counts["cczCount"] + c.counts["ccixCount"]) * c.attempts
    row = {"system": name, "our_t_gates": ours.t_gates, "our_logical": ours.logical}
    row |= {"qdk_toffoli": toffoli, "qdk_logical": c.counts["numQubits"], "attempts": c.attempts}
    for hardware in qdk.HARDWARE:
        e = qdk.estimate(c.counts, c.attempts, hardware)
        kwh = 6.25 * e.physical * e.seconds / 3.6e6
        row["qdk_t_gates"] = e.t_states
        row |= {f"{hardware}_{k}": v for k, v in (("physical", e.physical), ("seconds", e.seconds), ("kwh", kwh))}
    return row


def cmd_qdk():
    from .qdk import HARDWARE

    names = [*CARLEMAN, ONE_STEP]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_qdk_row, names))
    print("Matrix loading included. T gates and time include failed attempts.\n")
    print(f"{'system':28} T gates: ours       QDK   ratio | logical qubits: ours  QDK")
    for r in rows:
        ratio = r["qdk_t_gates"] / r["our_t_gates"]
        print(
            f"{r['system']:28}     {r['our_t_gates']:.2e}  {r['qdk_t_gates']:.2e}  {ratio:.3f} |"
            f"                 {r['our_logical']:4d} {r['qdk_logical']:4d}"
        )
    for hardware in HARDWARE:
        print(f"\n{hardware}\n{'system':28}     physical   seconds       kWh")
        for r in rows:
            physical, seconds, kwh = (r[f"{hardware}_{k}"] for k in ("physical", "seconds", "kwh"))
            print(f"{r['system']:28} {physical:12,d}  {seconds:.2e}  {kwh:.2e}")
    _write("qdk_estimates.csv", list(rows[0]), [tuple(r.values()) for r in rows])


def cmd_facts():
    names = [*CARLEMAN, ONE_STEP, *(name for name, _ in COMPARISON)]
    with ProcessPoolExecutor(4) as pool:
        facts = dict(zip(names, pool.map(_measure, names)))
    os.makedirs(os.path.dirname(FACTS_FILE), exist_ok=True)
    with open(FACTS_FILE, "w") as fh:
        json.dump(facts, fh, indent=2)
        fh.write("\n")
    print("wrote", FACTS_FILE)


def _write(name, names, rows):
    path = os.path.join(OUTPUT_DIR, name)
    write_table(path, {n: np.array(column) for n, column in zip(names, zip(*rows))})
    print("wrote", os.path.relpath(path))


def main(argv=None):
    commands = {"simulate": cmd_simulate, "cost": cmd_cost, "qdk": cmd_qdk, "facts": cmd_facts}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args(argv).command]()


if __name__ == "__main__":
    main()
