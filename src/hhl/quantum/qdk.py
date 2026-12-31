"""The HHL circuit in Q# (hhl.qs), run, counted and costed with the Microsoft QDK.

This is an independent check of resources.py: QDK counts the gates of an explicit
circuit, and its resource estimator turns them into physical qubits and time.
Preparing |b> and reading out the solution are not included, as in resources.py.
"""

import math
import os
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QDK_PYTHON_TELEMETRY", "none")  # read on import
import qdk
from qdk import qsharp
from qdk.estimator import LogicalCounts

from . import resources as R
from .evolution import one_sparse_terms
from .simulate import _inverse_table, norm_bound

ANGLE_BITS = 20
# QDK's built-in hardware models. "ns" is similar to superconducting qubits, "us" to trapped ions.
HARDWARE = ["qubit_gate_ns_e3", "qubit_gate_ns_e4", "qubit_gate_us_e4", "qubit_maj_ns_e6"]
HARDWARE_ERROR = 0.01


def _load():
    qsharp.init()
    with open(os.path.join(os.path.dirname(__file__), "hhl.qs")) as fh:
        qsharp.eval(fh.read())
    return qdk.code


def _bits(values, width):
    return (np.asarray(values, dtype=np.int64)[:, None] >> np.arange(width) & 1).astype(bool)


def circuit_data(A, t, steps, bits, sigma_min):
    """Lookup tables of the Q# circuit. Phases are at least as fine as `bits`-bit coefficients."""
    order = A.shape[0]
    bound = norm_bound(A)
    n = math.ceil(math.log2(2 * order))
    # Smallest phase needed: half a step of the smallest coefficient unit.
    unit = 0.5 * math.pi / bound / steps * abs(A).max() / 2**bits
    g = math.ceil(math.log2(2 * math.pi / unit))
    terms = one_sparse_terms(A)
    sizes = []
    for r, c, v in terms:
        partner, value = np.arange(2 * order), np.zeros(2 * order)
        partner[r], partner[order + c] = order + c, r
        value[r] = value[order + c] = v
        sizes.append((partner, value))
    phase = lambda value, weight: np.rint(np.abs(value) * weight * math.pi / bound / steps * 2**g / (2 * math.pi))
    width = max(int(phase(value, 1.0).max()) for _, value in sizes).bit_length()

    def tables(weight):
        return [np.hstack([_bits(p, n), (v < 0)[:, None], _bits(phase(v, weight), width)]).tolist() for p, v in sizes]

    # Ry(2 arcsin(value)), in units of its full period 4 pi, so negative angles wrap around.
    angle = np.arcsin(_inverse_table(t, bound, 0.5 * sigma_min)) / (2 * math.pi)
    angles = _bits(np.rint(angle * 2**ANGLE_BITS).astype(np.int64) % 2**ANGLE_BITS, ANGLE_BITS)
    return SimpleNamespace(half=tables(0.5), full=tables(1.0), angles=angles.tolist(), n=n, g=g, width=width)


def simulate(A, b, t, steps, bits, sigma_min, rounds=0):
    """Run the Q# circuit on QDK's simulator. Returns x and the success probability.

    x has its physical scale if rounds = 0. Its overall sign is random from run to run:
    mid-circuit measurements leave a global phase, which no experiment can observe.
    """
    order = A.shape[0]
    d = circuit_data(A, t, steps, bits, sigma_min)
    amplitudes = np.zeros(2**d.n)
    amplitudes[:order] = b / np.linalg.norm(b)
    code = _load()
    args = (d.half, d.full, d.angles, amplitudes.tolist(), t, d.n, d.g, steps, rounds)
    dump = qsharp.run(code.Simulate, 1, *args, save_events=True)[0]["dumps"][0]
    good = np.zeros(2**d.n, dtype=complex)
    dirty = sum(abs(dump[label]) ** 2 for label in dump if label % 2**d.g)
    assert dirty < 1e-9, "the phase-gradient register was not returned to zero"
    for label in dump:
        # The first qubit (clock bit 0) is the highest bit of the label.
        word = format(label, f"0{dump.qubit_count}b")
        if word[t + d.n] == "1" and "1" not in word[:t]:
            good[int(word[t : t + d.n][::-1], 2)] = dump[label]
    x = good[order : 2 * order] * np.linalg.norm(b) / (0.5 * sigma_min)
    return SimpleNamespace(x=x, success=float(np.sum(np.abs(good) ** 2)))


def rounds_and_attempts(success):
    """Amplification rounds that minimize the expected cost, and the expected number of attempts."""
    angle = math.asin(math.sqrt(success))
    cost = lambda k: (2 * k + 1) / math.sin((2 * k + 1) * angle) ** 2
    k = min(range(math.ceil(math.pi / (4 * angle)) + 1), key=cost)
    return k, 1 / math.sin((2 * k + 1) * angle) ** 2


def count(A, facts):
    """QDK's gate counts for the circuit at the size resources.py chooses."""
    t, steps = R.clock_qubits(facts), R.evolution_steps(facts)
    rounds, attempts = rounds_and_attempts(facts["success"])
    d = circuit_data(A, t, steps, R.coefficient_bits(facts), facts["sigma_min"])
    code = _load()
    counts = dict(qsharp.logical_counts(code.Count, d.half, d.full, d.angles, t, d.n, d.g, steps, rounds))
    return SimpleNamespace(counts=counts, attempts=attempts, rounds=rounds, gradient=d.g, width=d.width)


def estimate(counts, attempts, hardware):
    """Physical qubits, distance, and expected seconds with one of QDK's hardware models."""
    params = {"qubitParams": {"name": hardware}, "errorBudget": HARDWARE_ERROR}
    if "maj" in hardware:
        params["qecScheme"] = {"name": "floquet_code"}
    out = LogicalCounts(counts).estimate(params)
    physical = out["physicalCounts"]
    return SimpleNamespace(
        physical=physical["physicalQubits"],
        seconds=physical["runtime"] * 1e-9 * attempts,
        logical=physical["breakdown"]["algorithmicLogicalQubits"],
        t_states=physical["breakdown"]["numTstates"] * attempts,
        distance=out["logicalQubit"]["codeDistance"],
    )
