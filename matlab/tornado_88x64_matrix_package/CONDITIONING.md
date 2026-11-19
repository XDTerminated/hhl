# Axisymmetric reduction and time transformation

Implemented and tested with MATLAB R2026b on 22 October 2026. The existing flow
solver and physical boundary conditions are unchanged. These routines test
individual frozen windows, initialized from stored non-frozen flow states.
They do not rerun the entire 200-second evolution in reduced coordinates.

## Run

Run `START_CONDITIONING.m`, or specify the source explicitly:

```matlab
opts.grid = [44 32];
opts.sampleTimes = 200;
opts.N = 10;
opts.explicitOrderLimit = 0;   % matrix-free time matrices
opts.fullSolveOrderLimit = 0;  % no large assembled saddle-point solve
opts.outputDir = fullfile(pwd,'my_conditioning_results');
study = run_tornado_conditioning(inputFile,opts);
```

`inputFile` is the saved `tornado_results.mat`. Outputs are
`conditioning_summary.csv` and `conditioning_study.mat`. Smaller grids can be
used for initial diagnostics. A changed grid interpolates the source velocities
and projects them onto the target-grid affine divergence constraint; the CSV
reports the relative projection correction. Actual-grid tests use the stored
state directly. Source files are read only.

## Boundary-compatible reduction

The original fine-step equations are

```text
y_j - C_y*pi_j = A*y_(j-1) + dt*b,
D_y*y_j = -d,          A = I + dt*H.
```

Here y includes free meridional face velocities and cell swirl; prescribed
boundary velocities contribute the affine term d. Pressure impulse is
pi=dt*p/rho. Both the inlet flux and the pressure outlet remain in the system.

The code builds cylindrical kinetic-energy weights: r*dz*dr for axial faces,
r_face*dz*dr for radial faces, and r_cell*dz*dr for swirl cells. Axial outlet
faces use half a cell volume, matching the half-cell pressure gradient there.
Common factors such as 2*pi are omitted. Weights are divided by Lref^3, with
Lref=R and Uref=abs(urIn). Let Sy and Sp be the square roots of the state and
cell weights. In scaled coordinates the compatible operators are

```text
C_e = Sy*(Lref*C_y)*inv(Sp),
D_e = Sp*(Lref*D_y)*inv(Sy),     C_e = D_e'.
```

The nondimensional pressure coordinate is Sp*pi/(Uref*Lref). This makes the
full matrix condition number a specified norm-dependent quantity. The raw
dimensional full-matrix condition estimate is also reported separately; it
depends on units and should not be mixed with the weighted values.

An affine lifting yL satisfies D_y*yL=-d. An orthonormal basis Z spans the
null space of D_e, including unconstrained swirl coordinates. Write

```text
y = yL + Uref*inv(Sy)*Z*a,
K = Z'*Sy*A*inv(Sy)*Z,
g = Z'*Sy*dt*(H*yL+b)/Uref.
```

Multiplying the momentum equation by Z' eliminates pressure because Z'*C_e=0.
Thus a_j=K*a_(j-1)+g preserves the original discrete projected step. Pressure
is recovered from the original pressure equation for each reconstructed step;
both momentum and affine continuity residuals are checked afterward.

## Time transformation

For N fine steps, let S be the lower shift and X=S (Kronecker) K. The reduced
time matrix is Ared=I-X. Left multiplication by

```text
P_p = I + X + ... + X^(p-1)
```

gives Atrans=I-X^p. The right-hand side is also multiplied by P_p. Initial
conditions and affine forcing are retained. This changes the linear system
representation, not the frozen discrete solution.

The current study uses even N and p=N/2. A time permutation separates Atrans
into p two-step chains with blocks [I,0;-K^p,I]. If s=norm(K^p,2), then

```text
kappa2(Atrans) = ((sqrt(4+s^2)+s)/2)^2.
```

This formula holds for s above or below one. A value of 2.618 is therefore not
a universal bound: these vortex windows have slight amplification, s>1.
For N=10, p=5 and P_5 contains powers zero through four. The transformation
retains the reduced matrix dimension.

## Results from the saved 200-second trial

All rows below use dt=0.01 s. Condition estimates use singular-value iterations
for both A and its exact classical inverse action, with converged flags and
residuals stored in the MAT file. The transformed value follows the formula
above using a dense SVD of K^p. It is not a one-norm `condest` result.

### Actual flow grid: 44 axial by 32 radial cells

Frozen window starts at t=200 s, N=10, duration 0.10 s. No interpolation or
target-grid projection is needed.

| System | Space-time order | Condition number in the specified coordinates |
|---|---:|---:|
| Full, weighted/nondimensional | 55,680 | 620.655 (estimate) |
| Divergence-free reduced | 27,520 | 13.4502 (estimate) |
| Time transformed, P_5 | 27,520 | 2.66374 |

The separate raw-dimensional full estimate is 3,949.17. The reduced propagator
has norm 1.00385 and norm(K^5)=1.01939. The transformed final physical velocity
differs from the original frozen sequential scheme by 6.06e-14 in the solver's
cylindrical volume-weighted norm; the normalized original-equation residual is
7.36e-14. The weighted gradient/divergence adjoint residual is 1.17e-16.

For this large test, time matrices and full-system singular-value actions are
matrix-free. No large assembled full solve was performed. Agreement is checked
against original sequential equations and their reconstructed residuals.

### Coarser diagnostic grid: 22 by 16 cells

Source states are interpolated from the actual grid and projected. Full orders
are 13,760 for N=10 and 27,520 for N=20; reduced orders are 6,720 and 13,440.

| Starting time (s) | N | Weighted full kappa2 estimate | Reduced kappa2 estimate | Transformed kappa2 |
|---|---:|---:|---:|---:|
| 0 | 10 | 309.20 | 13.257 | 2.6233 |
| 0 | 20 | 604.48 | 26.128 | 2.6285 |
| 80 | 10 | 309.89 | 13.291 | 2.6304 |
| 80 | 20 | 607.31 | 26.260 | 2.6429 |
| 200 | 10 | 311.70 | 13.379 | 2.6488 |
| 200 | 20 | 614.76 | 26.602 | 2.6803 |

These tests also performed assembled full all-at-once solves. Velocity recovery
errors and original-equation residuals were below 7e-14. Transfer projection
corrections were about 0.30% at startup and 0.10% at later states; these are
grid-transfer diagnostics, not freezing or continuum errors.

## Independent checks and limits

`check_tornado_conditioning` compares matrix-free forward, transpose, inverse,
and inverse-transpose actions against assembled matrices. On an 11x8 grid,
N=2, condition estimates agree with independent dense SVD values to within
1.5e-14 relative error. A deliberately amplifying, nonnormal toy propagator
checks the transformed condition formula above; its value is about 3.8797.
Pressure recovery and reconstructed original equations are checked as well.

The null-space basis and reduced spatial propagator are dense in this first
diagnostic implementation. Dense basis construction, powers of K, pressure
solves, inverse actions, and right-hand-side preparation have classical costs.
The test establishes algebraic equivalence and favorable conditioning for these
windows; it does not establish efficient quantum state preparation, sparse
quantum access, HHL execution, or quantum speedup. The production flow solver
still uses its original stepping path.

Next studies should separate spatial refinement, fine-step refinement, and
freezing duration N*dt, and examine conditioning over longer frozen windows
and different flow states. Low matrix condition number does not remove
freezing error, upwind numerical diffusion, or physical-model limitations.
