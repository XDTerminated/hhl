"""Fault-tolerant cost of HHL: logical qubits, T gates, physical qubits, time and energy.

The circuit is the one in simulate.py: phase estimation with a sine-window clock,
exp(iHt) from second-order product formula steps over one-sparse terms, a 1/lambda
rotation, uncomputation, and amplitude amplification. Its size is set so that the
velocity change over the window is accurate to 1%, using errors measured on each
matrix (systems.measure).

Preparing |b> and reading out the solution are not included.
"""

import math
from types import SimpleNamespace

# Shares of the 1% error in the velocity change.
CLOCK_SHARE, EVOLUTION_SHARE, COEFFICIENT_SHARE = 0.005, 0.004, 0.001
T_PER_TOFFOLI = 4  # Jones 2013; Gidney 2018

# (system, r, logical, physical, T gates, seconds, kWh), Table 7 of the group's paper.
TABLE_7 = [
    ("shear, 15 terms", 4, 56, 456_750, 2.001e17, 2.201e9, 1.745e9),
    ("shear, 9 terms", 4, 56, 238_950, 1.201e17, 1.237e9, 5.130e8),
    ("shear, A5", 4, 42, 54_450, 9.389e10, 938.9, 88.76),
    ("tornado, N=10", 4, 61, 243_900, 1.181e16, 1.216e8, 5.151e7),
    ("shear, 15 terms", 45, 97, 496_350, 1.333e18, 1.466e10, 1.263e10),
    ("shear, 9 terms", 45, 97, 496_350, 7.996e17, 8.796e9, 7.580e9),
    ("shear, A5", 27, 65, 133_100, 4.423e11, 4.555e3, 1.053e3),
    ("tornado, N=10", 42, 99, 280_800, 7.080e16, 7.292e8, 3.555e8),
]


def clock_qubits(facts):
    return math.ceil(math.log(facts["clock_coefficient"] / CLOCK_SHARE, 4))


def evolution_steps(facts):
    """Product-formula steps per application of U = exp(i pi H / bound)."""
    return math.ceil(math.sqrt(facts["evolution_coefficient"] / EVOLUTION_SHARE))


def coefficient_bits(facts):
    """Fewest bits that meet the error share, for this and every larger size."""
    errors = {int(r): e for r, e in facts["coefficient_errors"].items()}
    return 1 + max((r for r, e in errors.items() if e > COEFFICIENT_SHARE), default=min(errors) - 1)


def circuit_uses(success):
    """Expected uses of the HHL circuit or its inverse, with amplitude amplification.

    k rounds use the circuit 2k + 1 times and succeed with probability
    sin^2((2k + 1) angle). k minimizes the expected total, failed attempts included.
    """
    angle = math.asin(math.sqrt(success))
    best = math.inf
    for k in range(math.ceil(math.pi / (4 * angle)) + 1):
        best = min(best, (2 * k + 1) / math.sin((2 * k + 1) * angle) ** 2)
    return best


def logical_cost(facts, table_lookup=False):
    """Logical qubits and T gates for a 1% accurate velocity change.

    table_lookup=False  computation core: each term's partner index comes from index
                        arithmetic and its coefficient is available for free. This is a
                        lower estimate, and the closest match to the scope of Table 7.
    table_lookup=True   partner index and coefficient are both read from a lookup table
                        with one entry per row and column, which works for any matrix.
    """
    t, steps, r = clock_qubits(facts), evolution_steps(facts), coefficient_bits(facts)
    system = math.ceil(math.log2(2 * facts["order"]))
    uses = circuit_uses(facts["success"])
    # Clock powers sum to 2^t - 1 uses of U, forward and inverse. Neighbouring steps share a half term.
    exponentials = uses * 2 * (2**t - 1) * steps * (2 * facts["terms"] - 2)
    if table_lookup:
        entries = 2 * facts["order"]
        access = entries + 2 * math.ceil(math.sqrt(entries))  # read, then erase by measurement
    else:
        access = 4 * system  # compute and uncompute the partner index
    # Exchange of index and partner, then an r-bit phase addition controlled by the clock.
    toffoli = access + 4 * system + 2 * r
    # Clock, index, partner, coefficient, phase gradient, work, and three flags.
    logical = t + 2 * system + 2 * r + max(system, r) + 3
    return SimpleNamespace(
        logical=logical, t_gates=T_PER_TOFFOLI * toffoli * exponentials, clock=t, steps=steps, bits=r, uses=uses
    )


def fast_block_tiles(logical):
    """Fast data block of Litinski, Quantum 3, 128 (2019)."""
    return math.ceil(2 * logical + math.sqrt(8 * logical) + 1)


def table_hardware(logical, t_gates):
    """Hardware rule inferred from Table 7; it reproduces every hardware entry there.

    Physical qubits = 2 d^2 (fast data block + distillation tiles), with 11 blocks of
    15-to-1 (11 tiles), 9 of 116-to-12 (44 tiles) or 5 of 225-to-1 (176 tiles).
    Time = 10 ns per T gate, times 1, 1.03 or 1.1 by protocol. Power = 6.25 W per
    physical qubit. The T counts where the protocol and distance change are only
    bracketed by the table; the values here are geometric midpoints of the brackets.
    """
    distance = 11 if t_gates < 7.2e13 else 15
    if t_gates < 2.0e11:
        distillation, factor = 11 * 11, 1.0
    elif t_gates < 1.55e17:
        distillation, factor = 9 * 44, 1.03
    else:
        distillation, factor = 5 * 176, 1.1
    physical = 2 * distance**2 * (fast_block_tiles(logical) + distillation)
    seconds = t_gates * 1e-8 * factor
    return _hardware(physical, seconds, distance)


def standard_hardware(logical, t_gates, p=1e-4, cycle=1e-6):
    """Litinski's assumptions: error rate p, 1 us code cycle, one T gate per d cycles.

    Each of the T-gate and memory error budgets is 1%. 6.25 W per qubit as above.
    """
    for error, tiles in (  # output error; tiles to deliver one state per time step
        (35 * p**3, 11 * 11),
        (41.25 * p**4, 9 * 44),
        (35 * (35 * p**3) ** 3, 15 * 176),
    ):
        if t_gates * error <= 0.01:
            break
    else:
        raise ValueError("Needs more than two levels of distillation.")
    total = fast_block_tiles(logical) + tiles
    distance = 3
    while total * distance * t_gates * 0.1 * (100 * p) ** ((distance + 1) / 2) > 0.01:
        distance += 2
    return _hardware(2 * distance**2 * total, t_gates * distance * cycle, distance)


def _hardware(physical, seconds, distance):
    return SimpleNamespace(physical=physical, seconds=seconds, kwh=6.25 * physical * seconds / 3.6e6, distance=distance)
