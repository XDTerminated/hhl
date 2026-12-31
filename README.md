# HHL

Navier-Stokes problems turned into linear systems for the HHL quantum linear
solver, in MATLAB (the original code) and Python (a port that is checked against
the MATLAB results).

There are two test problems:

- **Unstable shear** (Prof. Li's test case): a small periodic 2D flow, and the
  easiest place to start.
- **Axisymmetric tornado**: a swirling flow, at simulator scale (11 m tall) and
  at full scale (1100 m tall).

The repo prepares the matrices, right-hand sides and classical reference
solutions. It also simulates HHL classically on the Carleman and one-step tornado systems, and
estimates what HHL would cost on a fault-tolerant quantum computer. To use your own
solver, see [Plugging in an HHL solver](#plugging-in-an-hhl-solver).

## Quick start

Install [uv](https://docs.astral.sh/uv/), then run from the repo root:

```sh
uv run shear-minimal       # build one small system
uv run tornado --help      # list every tornado command
uv run quantum cost        # estimate the cost of running HHL
uv run quantum qdk         # check the cost with Microsoft's QDK
uv run pytest -n 4         # run the tests
```

The first run installs Python and the dependencies if needed. Generated files go
to `output/`, which git ignores.

## Layout

```
src/hhl/
  shear/        unstable-shear systems
  tornado/      tornado model, studies, Carleman systems and command line
  quantum/      HHL simulation and cost estimates
tests/          self-checks and comparisons with the MATLAB results
matlab/
  shear/        the two unstable-shear scripts
  tornado/      scripts/ to run, src/ functions, checks/ self-checks
  carleman/     Carleman systems and HHL interface (uses tornado/src)
data/
  tornado/      MATLAB reference results and exported HHL matrices
  carleman/     Carleman inputs, ready-made example systems, validation results
  quantum/      matrix facts used by the cost estimates
docs/           physics, methods and results
```

## Unstable shear

| Python | MATLAB | What it builds |
|---|---|---|
| `uv run shear-minimal` | `prof_li_hhl_minimal` | One frozen-velocity slab as the full system `A z = b`, and its Hermitian form `H x = rhs` |
| `uv run shear-multislab` | `prof_li_hhl_reduced_multislab` | A smaller system on a divergence-free basis, with a transform that lowers the condition number, rebuilt after each slab |

## Tornado

Run commands as `uv run tornado <command>`. Common ones:

| Command | What it does |
|---|---|
| `start-here` | Short 20 s simulation on a 44x32 grid |
| `export-88x64` | Export HHL matrices from the saved 88x64 results |
| `export-exact-coarse` | Export the exactly reduced 11x8 system |
| `carleman-hhl-start` | Load the smallest Carleman example (32x32 Hermitian input) |
| `full-scale-plots` | Redraw the full-scale figures from the saved tables |
| `all-studies` | Run every simulator-scale study; takes hours, and can be stopped and rerun to continue |

## HHL simulation and cost

| Command | What it does |
|---|---|
| `uv run quantum simulate` | HHL on the Carleman examples and the one-step tornado system |
| `uv run quantum cost` | Qubits, T gates, time and energy for those systems, and a comparison with the paper's Table 7 |
| `uv run quantum qdk` | The same circuit written in Q#, counted and costed with Microsoft's QDK |

The findings are in [HHL simulation and cost estimates](docs/hhl-cost.md).

## Documentation

- [Tornado model and exported matrices](docs/tornado-model.md)
- [No-slip ground runs](docs/no-slip.md)
- [Conditioning](docs/conditioning.md)
- [Matrix validation](docs/matrix-validation.md)
- [One-step system (N=1)](docs/n1-system.md)
- [HHL simulation and cost estimates](docs/hhl-cost.md)
- [Full-scale case](docs/full-scale-case.md) and its [results](docs/full-scale-results.md)
- [Carleman systems and HHL interface](docs/carleman.md)

## Running the MATLAB code

- **Shear:** run either script in `matlab/shear/`.
- **Tornado:** open `matlab/tornado/scripts/` and run `START_HERE.m` or another
  script there. To call the functions directly, run `tornado_setup` in that folder
  first to set the path. Results go to `output/matlab/tornado/`.
- **Carleman:** open `matlab/carleman/` and run `START_HERE.m`.

Some tornado scripts continue from the output of an earlier study. Those large
result files are not in git, so run the earlier study first.

## Plugging in an HHL solver

HHL returns a normalized state, so the scale of the solution has to be recovered.
The two entry points handle this differently.

**Unstable shear.** In `reduced_multislab.py` or its MATLAB original, set
`useHHLadapter` to true and implement `student_hhl_adapter`. It must return `a` at
its correct scale.

**Carleman.** Pass a function to `run_carleman_hhl`. It receives the scaled
Hermitian matrix, the normalized right-hand side and metadata, and returns the full
padded solution vector. Any scale or phase is fine, because the decoder recovers both.

```python
from hhl.tornado.carleman_hhl import run_carleman_hhl


def my_solver(H, rhs, metadata): ...  # return a vector proportional to the solution of H x = rhs


result = run_carleman_hhl("data/carleman/examples/carleman_r02_order2_steps2.mat", my_solver)
```

These matrices have positive and negative eigenvalues, so the solver must keep the
sign when it inverts them.

## Development

Before committing:

```sh
uv run ruff format .
uv run ruff check .
uv run pytest -n 4
```
