# Small-scale tornado-like vortex | One frozen time step

The case is an incompressible, laminar, axisymmetric vortex with swirl in a
cylinder 11 m high and 8 m in radius. The uniform grid has 88 axial cells and
64 radial cells. Air density is 1.20 kg/m³ and kinematic viscosity is
1.5 × 10⁻⁵ m²/s. The ground is no-slip. The outer wall admits inflow below
z = 3 m, with radial, tangential and axial velocities of −0.20, 0.30 and
0 m/s, respectively. The top has a zero-gauge-pressure outlet within
r < 3 m. The rest of the outer wall and top are symmetry boundaries, and
the axis satisfies regularity conditions.

## Matrix and vectors

Both data files are in `data/tornado/frozen_88x64_N1/`.

`full_frozen_system.mat` is a MATLAB v7 file containing the struct
`fullSystem`. Its sparse matrix `A`, column vector `rhs`, and classical
solution `reference` satisfy `A*x = rhs` in weighted nondimensional
coordinates. The system has 22,400 unknowns, comprising 16,768 velocity
unknowns followed by 5,632 pressure impulses.

`source_snapshot.mat` holds the velocity at t = 200 s from the classical run
that updates its coefficients at every time step. The exported system advances
that state by one step to t = 200.005 s. `matlab/tornado/scripts/EXPORT_N1.m`
reconstructs the MAT file in `output/matlab/tornado/` from the snapshot and compares the direct sparse solve with the
same-step classical pressure projection.

## Discretization and assembly

The state `y` stacks free axial face velocities, free radial face velocities,
and cell-centered swirl. Pressure is cell-centered. The spatial discretization
uses first-order upwind advection and centered viscous terms in cylindrical
coordinates. In the forward Euler predictor, the advecting velocities and one
factor of each quadratic swirl product are frozen using the starting
velocity `y0`. With frozen operator `H`, affine forcing `g`, and step size
`dt = 0.005 s`, the predictor is `f = (I + dt*H)*y0 + dt*g`.

```text
[ I   -Cy ] [ y1 ]   [ f  ]
[ Dy   0  ] [ pi ] = [ -d ]

Cy = negative discrete pressure gradient
Dy*y1 + d = 0
pi = dt*p/rho
```

With one fine step per frozen interval (N=1), the known starting velocity
enters the right-hand side. There is one velocity–pressure block, and the
time transformation is the identity because there are no couplings between
unknown time levels. The export retains all spatial unknowns and contains
the real, generally nonsymmetric matrix before any quantum encoding.

For the native matrix `B` and native right-hand side `b` above, the
export uses `A = diag(rowScale)*B*diag(columnScale)` and
`rhs = rowScale.*b`. For a solution `x` in exported coordinates, the
physical velocity and gauge pressure are recovered as follows.

```matlab
native = fullSystem.columnScale .* x;
velocity = native(1:fullSystem.ny);
pressurePa = (fullSystem.config.rho / fullSystem.config.dt) ...
    * native(fullSystem.ny+1:end);
m = tornado_build(fullSystem.config);
fields = tornado_fields(m, velocity);
pressurePa = reshape(pressurePa, fullSystem.config.Nz, fullSystem.config.Nr);
```

## MATLAB verification

The exported matrix is 22,400 × 22,400 with 61,264 nonzero entries.
The projection reference has relative residual 2.521 × 10⁻¹⁵.
The MATLAB sparse direct solve has relative residual 1.067 × 10⁻¹⁵
and agrees with the projection reference to 1.332 × 10⁻¹⁵ in relative
Euclidean norm in the exported coordinates.
