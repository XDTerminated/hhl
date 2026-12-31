# HHL simulation and cost estimates

This note estimates what HHL would cost for the Carleman systems and the new
one-step (N=1) tornado system, and compares the same method with Table 7 of the paper.

## Results

All estimates are for a velocity change that is accurate to 1%. "With loading"
includes reading the matrix from a lookup table; "without" leaves it out. Time and
energy use the hardware rule behind Table 7.

| System | Unknowns | Condition number | Logical qubits | Physical qubits | T gates, without loading | T gates, with loading | Time (s), with | Energy (kWh), with |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carleman, 2 modes, order 1 | 30 | 13.4 | 74 | 71,390 | 8.20e7 | 1.34e8 | 1.34 | 0.166 |
| Carleman, 4 modes, order 1 | 50 | 13.4 | 76 | 72,358 | 1.51e8 | 3.05e8 | 3.05 | 0.383 |
| Carleman, 8 modes, order 1 | 90 | 13.6 | 78 | 73,326 | 2.99e8 | 8.35e8 | 8.35 | 1.06 |
| Carleman, 2 modes, order 2, 2 steps | 14 | 2.63 | 67 | 67,760 | 1.92e7 | 2.45e7 | 0.245 | 0.0288 |
| Carleman, 2 modes, order 2 | 70 | 13.5 | 75 | 71,874 | 2.26e8 | 5.38e8 | 5.38 | 0.671 |
| Carleman, 4 modes, order 2 | 210 | 13.7 | 77 | 72,842 | 7.44e8 | 3.79e9 | 37.9 | 4.79 |
| Carleman, 8 modes, order 2 | 730 | 14.0 | 81 | 75,020 | 3.05e9 | 4.10e10 | 410 | 53.4 |
| One-step tornado, 88x64 | 22,400 | 523 | 103 | 284,400 | 2.21e12 | 6.20e14 | 6.38e6 | 3.15e6 |

Carleman windows cover ten 0.01 s steps, except where noted. The one-step system
covers one 0.005 s step. Without loading, it needs 152,944 physical qubits.

## Comparison with Table 7

Table 7 has no Carleman or one-step row. To compare methods, ours was applied to the
systems the table does contain, against its equation-specific panel.

| System | Logical qubits: table / ours | T gates: table | Ours, without loading | Ours, with loading | Table / ours, with loading |
|---|---:|---:|---:|---:|---:|
| Shear, 9 terms, original units | 97 / 133 | 8.00e17 | 1.28e14 | 3.21e16 | 25 |
| Shear, 9 terms, rescaled pressure | 97 / 96 | 8.00e17 | 3.15e11 | 8.77e13 | 9,100 |
| Shear, A5 | 65 / 73 | 4.42e11 | 1.10e9 | 7.50e10 | 5.9 |
| Tornado 88x64, N=10 | 99 / 113 | 7.08e16 | 1.81e12 | 4.28e15 | 17 |

- **With loading, our T counts are 6 to 25 times lower than the table**, and rank the
  three systems in the same order, if shear is in its original units. Without loading they are hundreds to tens of
  thousands of times lower.
- **Logical qubits are similar**, between 1 fewer and 36 more.
- **Units matter for the shear system.** Writing pressure as the impulse `dt*p/rho`
  lowers its condition number from 2.6 million to 4,292 and our T count by about 370.
  The table does not say which form it used.
- The table does not state its algorithm, error target or scope, so the remaining
  difference cannot be assigned to one cause. The T counts are not evidence that
  either estimate is wrong.

The shear rows assume a 21x21 grid, which the code calls the original grid.

### Hardware columns

One rule reproduces all eight rows of the table, so it was used for our estimates:

- Physical qubits = 2d² × tiles, with the block sizes in
  [Litinski, *A Game of Surface Codes*](https://arxiv.org/abs/1808.02892), and code
  distance d = 11 for A5 and 15 otherwise.
- Time = 10 ns per T gate, times 1, 1.03 or 1.1 depending on the distillation protocol.
- Power = 6.25 W per physical qubit.

This is optimistic. With an error rate of 1e-4 and a 1 µs code cycle, the times in the
table's lower panel would be about 1,650 to 2,230 times longer. `uv run quantum cost`
prints both versions for our systems.

## Check with Microsoft's QDK

The same circuit was also written gate by gate in Q# (`src/hhl/quantum/hhl.qs`), with
matrix loading included, and given to the Microsoft Quantum Development Kit (QDK).

- **Same answer.** On a 4x4 system small enough for QDK's simulator, the Q# circuit and
  `simulate.py` agree to about 1 part in 100,000, amplitude amplification included.
- **Same T count.** QDK's gate counts are within 2% of ours for all eight systems.
- **More logical qubits.** QDK counts 124 to 177 for the Carleman systems and 832 for the
  one-step system. Our formula leaves out the helper qubits that erase the lookup
  table, and uses a smaller register for adding phases. The number for the one-step
  system could be lowered by erasing the table with fewer helpers and slightly more gates.
- **Much longer times.** The table's rule allows 10 ns per T gate. QDK includes the time
  that error correction takes.

The hardware columns use QDK's `qubit_gate_ns_e4` model (50 ns gates, 100 ns
measurements, 1e-4 error rate) and a 1% failure budget. Energy is not a QDK output; it
uses 6.25 W per physical qubit, as in Table 7.

| System | T gates, ours | T gates, QDK | Logical qubits, ours | Logical qubits, QDK | Physical qubits, QDK | Time (s), QDK | Energy (kWh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Carleman, 2 modes, order 1 | 1.34e8 | 1.32e8 | 74 | 132 | 146,996 | 5.95e2 | 1.52e2 |
| Carleman, 4 modes, order 1 | 3.05e8 | 3.06e8 | 76 | 134 | 171,004 | 1.37e3 | 4.07e2 |
| Carleman, 8 modes, order 1 | 8.35e8 | 8.35e8 | 78 | 136 | 184,068 | 4.38e3 | 1.40e3 |
| Carleman, 2 modes, order 2, 2 steps | 2.45e7 | 2.43e7 | 67 | 124 | 103,642 | 1.11e2 | 1.99e1 |
| Carleman, 2 modes, order 2 | 5.38e8 | 5.47e8 | 75 | 132 | 181,364 | 2.88e3 | 9.06e2 |
| Carleman, 4 modes, order 2 | 3.79e9 | 3.80e9 | 77 | 134 | 182,716 | 1.98e4 | 6.29e3 |
| Carleman, 8 modes, order 2 | 4.10e10 | 4.13e10 | 81 | 177 | 400,850 | 2.48e5 | 1.73e5 |
| One-step tornado, 88x64 | 6.20e14 | 6.21e14 | 103 | 832 | 1,512,186 | 4.72e9 | 1.24e10 |

`uv run quantum qdk` also prints three other hardware models. The two circuits share the
same design, clock size and number of steps, so this checks the counting and the
implementation, not those choices. The "without loading" counts were not checked.

## Method

The circuit is standard HHL: phase estimation with a sine-window clock, a 1/λ
rotation, uncomputation and amplitude amplification. The matrix is embedded as
`[0 A; A' 0]` and split into the fewest one-sparse terms. Time evolution uses the
second-order product formula.

Three choices set the cost, and each is fixed by an error measured on the actual
matrix and right-hand side, not by a general bound:

| Choice | Error share |
|---|---:|
| Clock qubits | 0.5% |
| Evolution steps | 0.4% |
| Bits per matrix coefficient | 0.1% |

A Toffoli gate counts as 4 T gates. Preparing the right-hand side and reading out the
answer are not included.

## Checks

- **Complete circuit.** All seven Carleman systems and an 11x8 one-step system were run
  gate by gate, with the clock size, steps and rounding chosen above. The Carleman runs
  went through the package's own `run_carleman_hhl`. Velocity errors were 0.47% to
  0.72%, inside the 1% target.
- **Full one-step system.** It is too large to store as a full quantum state, so its
  clock error was simulated with an equivalent method that tracks each singular vector.
  It gave 0.40%, as predicted. Its evolution steps and rounding were measured separately.
- **Gate counts.** A separate tally over the circuit agrees with the formula to 0.06%.
- **Condition numbers** of the Carleman systems match the values saved from MATLAB.
- The shear and N=10 systems were costed from measured errors, but not simulated.

## Notes on the one-step system

One step changes the velocity by only 6.2e-6 of its size, so a small error in the full
velocity can be larger than the step itself. It is better to solve for the change:
with `x0` the starting velocity and zero pressure, solve `A dx = rhs - A x0`.

| Clock qubits | Error, solving for the full state | Error, solving for the change |
|---:|---:|---:|
| 14 | 5,190% | 21% |
| 16 | 338% | 1.6% |
| 17 | 85% | 0.40% |
| 20 | 1.3% | 0.006% |

Errors are relative to the change over the step. The matrix does not depend on the
velocity, so it can be reused at every step.

## Limits

- The Carleman examples use 2, 4 or 8 modes. They are approximations of the full flow.
  The full-grid order-2 system would need 37 qubits just to index it. Its T count is
  not estimated, because the pressure projection makes its matrix dense and a
  specific way to load it would have to be chosen first.
- Loading from a table works for any matrix but ignores structure. A circuit that
  computes the coefficients of the one-step matrix could fall between the two T counts.
- A classical sparse solver handles the one-step system in about 0.02 s on a laptop.

## Reproducing this

```sh
uv run quantum simulate   # HHL runs
uv run quantum cost       # cost tables
uv run quantum qdk        # gate counts and hardware estimates from Microsoft's QDK
uv run quantum facts      # remeasure data/quantum/matrix_facts.json
```

The CSV files are written to `output/quantum/`. The one-step system is described in
[n1-system.md](n1-system.md), and the Carleman systems in [carleman.md](carleman.md).
