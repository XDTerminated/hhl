# Carleman linear systems for the full-scale tornado model
Prepared 1 December 2026

This package describes the physical problem, constructs discrete-time
Carleman matrices and provides an interface to an externally supplied HHL
solver. The time-system solver entry points have no classical fallback.
No HHL circuit implementation or quantum execution result is included.

## 1. The physical problem

The source is the existing full-scale laminar axisymmetric swirl case:
height 1100 m, radius 800 m, radial inlet height 300 m, axial outlet radius
300 m; no-slip ground, regular axis, original symmetry and outlet boundaries.
Air density is 1.2 kg/m^3 and kinematic viscosity is 1.5e-5 m^2/s.
The 176 x 128 ground-refined grid has dr=6.25 m and minimum dz about 2.196 m.
The free staggered axial/radial velocities and cell-centred swirl form a
67,328-coordinate velocity state. Pressure is eliminated with the same
compatible cylindrical projection as the original code.

The prescribed UDF radial and tangential speeds have multiplier 0.5 relative
to the original full-scale profile. With a=z/(20 m), radial speed is
-16.055*a^0.1429 m/s below z=20 m and 24.63*a^0.1736-40.685 m/s above it;
tangential speed is 10.15*a^0.1816 m/s. Axial inlet speed is zero; interior
axial flow is solved. No RANS model is used.

data/carleman/inputs/case_data.mat contains the saved conventional solution at t=400 s,
its configuration and the existing divergence-compatible localized seed of
relative velocity amplitude 1e-6. The preceding 400 s startup was classical.
The example step is dt=0.01 s. Main matrices cover 400 to 400.1 s (10 steps);
the smallest circuit-sized example covers 400 to 400.02 s (2 steps).
These local examples are not a completed 400-to-440 s HHL simulation.

## 2. Full grid and small matrix representations

data/carleman/inputs/full_grid_polynomial.mat contains full-grid sparse J, the pressure
projector components, constant increment d, and sparse factors specifying
the quadratic operator. No spatial mode reduction is used in this file.
full_grid_carleman_spec returns its dimensions and classical B/Q actions.
The full-grid quadratic moment has n^2 entries; a degree-two lift including
the constant has 1+n+n^2 entries. Full-grid size is recorded in
data/carleman/validation/package_summary.json. No dense full-grid lifted matrix or vector
is materialized. Numerical B/Q access is not a supplied quantum oracle or
efficient block encoding.

The data/carleman/examples/ matrices use 2, 4 or 8 weighted Galerkin increment modes on
that SAME 176 x 128 source grid. These are additional spatial approximations,
not exact reductions of the full flow. They are labelled spatialApproximation
in every problem and result. There is no change of physical scale or inlet.
The basis is built from the initial increment, the supplied seed and their
projected Jacobian Krylov directions, without future reference snapshots.
Each physical mode is scaled to maximum absolute component one.
The centre is the full saved velocity, so the initial field is represented
exactly even though subsequent increment dynamics have a Galerkin error.

data/carleman/inputs/increment_bases.mat contains V for each size. The physical recovery is
y = centre + 10*V*a, where a is dimensionless. The weighted projection is
R = (V'*W*V)^(-1)*V'*W, using the original cylindrical face/cell energy weights.
The full-grid numerical descriptors use y=centre+10*a without a basis.

## 3. The discrete Carleman matrix

For a fixed local upwind sign branch, the original projected Euler map is
exactly quadratic. The upwind sign pattern is piecewise-polynomial data;
fixing a branch does NOT freeze velocity amplitudes or remove quadratic
convection. All advective, viscous, centrifugal and swirl-geometric terms,
affine boundary forcing and pressure projection are included.

In reduced increment coordinates:

```text
a_next = d + B*a + Q*vec(a*a.')
d = R*(project(centre+dt*f(centre))-centre)/10
B = R*P*(V+dt*J*V)
Q[:,i+(j-1)*r] = 10*dt*R*P*F2(V_i,V_j)
```

F2 is symmetric bilinear polarization of the quadratic RHS. P is the linear
homogeneous pressure projector. Affine boundary corrections are retained in d
and in the local Jacobian through the base spatial derivatives.

Degree-two lift z=[c;a;vec(M)] with initial z0=[1;0;0]:

```text
c_next = c
a_next = d*c+B*a+Q*vec(M)
v = B*a+Q*vec(M)
M_next = d*d.'*c+d*v.'+v*d.'+B*M*B.'
```

This is degree truncation of the DISCRETE quadratic map. It is not Euler
applied to a continuous-time Carleman generator. The affine d*Q terms are
retained. Ordered moments use MATLAB column-major vec; no symmetric-monomial
compression is assumed. Moments evolve independently and are not replaced
by powers of the first moment between fine steps.

carleman_lift constructs K with z_next=K*z. With Nt fine steps:

```text
A = I - kron(S,K), S(i,i-1)=1
b = [K*z0; zeros((Nt-1)*length(z0),1)]
A*[z1;...;zNt] = b
```

No temporal condition-number transformation from the frozen-velocity scheme
is applied. The exported matrices are the Carleman systems themselves.

## 4. HHL input and output interface

Each example MAT file contains a struct named problem with:

```text
A, rhs                  original non-Hermitian time system
Hscaled, rhsNormalized  padded, scaled Hermitian HHL input
K, z0, n, order, steps, dt, stateTime
solutionIndices, anchorIndex, anchorValue
rawDimension, hermitianDimension, systemRegisterQubits
spectralScale, rhsNorm, signedSpectrum, spatialApproximation
```

Hermitian dilation is H=[0 A; A' 0]. RHS is [b;0]. Identity padding to the next
power of two preserves nonsingularity. Hscaled=H/norm(H,1), including the
identity padding, bounds spectral magnitudes by one. The matrix has positive
AND negative eigenvalues. Signed eigenvalue inversion is part of this input;
replacing inverse eigenvalues by inverse absolute values solves a different
system. Register sizes exclude phase, rotation and other algorithm ancillas.

run_carleman_hhl(problemFile,hhlSolver) calls

```text
state = hhlSolver(Hscaled,rhsNormalized,metadata)
```

The supplied function returns a vector proportional to the full padded
Hermitian solution, or a struct with field state. Arbitrary overall complex
phase and normalization are allowed. It must not return only the final
velocity block or an already decoded physical field.
The vector is the system-register output after the solver's postselection
and uncomputation, not the entire wavefunction including its ancillas.
START_HERE.m only loads the smallest example and exposes these input arrays;
it executes neither HHL nor a classical trajectory solve.

decode_carleman_hhl uses the known first-time constant moment=1 as an anchor
to recover both global phase and scalar magnitude. It then extracts the
lower solution block and reports the original-system residual, constant
moment errors, imaginary part and amplitude outside the solution block.
This classical vector interface assumes output readout; obtaining a known
anchor or all coordinates from a physical quantum device is not free.
State fidelity alone can conceal errors in the small increment coordinates
and especially in a 1e-6 perturbation. No quantum advantage is inferred.

The solver callback is external. The wrapper cannot certify that a callback
uses actual HHL. The only direct A\b solves provided here are in explicitly
labelled validation code; they are not used as a trajectory fallback.
Pressure has been eliminated in coefficient construction, which uses a
classical compatible pressure solve. The HHL target is lifted velocity
moments, not a separate quantum pressure solution.

## 5. Optional window continuation

run_restarted_carleman_hhl(hhlSolver,options) uses the same HHL interface for
every window. Defaults are rank=2, order=2, windows=1, stepsPerWindow=10 and
perturbed=false. With windows=400 this spans 400-to-440 s, but that long HHL
trajectory has NOT been executed or validated here. The increment basis
remains fixed. Each window builds a new local polynomial about the preceding
decoded field; the reference is never used for refresh.

Between windows, readout, branch selection, centring and resetting moments
are CLASSICAL nonlinear operations. Thus restarted continuation is not one
global fixed quantum linear solve. Within a window no nonlinear re-lifting
occurs at the fine steps. maxResidual defaults to 1e-3 and maxImaginaryRatio
to 1e-6; unsuccessful decoded states stop rather than being silently repaired.
Decoded branch-violation counts and maximum violating speeds are retained.
Crossing upwind signs introduces a separate branch error even if Carleman
truncation and HHL solution errors are small.

## 6. Numerical verification and limitations

The inputs were independently cross-checked with a NumPy/SciPy port of the
original stencils, then checked directly in licensed MATLAB. The independent
400-to-402 s full-grid replay differs from the saved MATLAB trajectory by
7.73e-16 in relative velocity; the native MATLAB replay reproduces it exactly.
Native full-grid Jacobian, quadratic action, constant increment and reduced
coefficient comparisons pass within 4e-12 relative error. Example matrices
are regenerated in MATLAB, and their Hermitian encoding, phase/scale decoding
and external-solver interface are checked classically. Numerical details are
in data/carleman/validation/package_summary.json. No HHL circuit
was executed; classical interface fixtures are explicitly labelled.

The independent generic degree-two coefficient fit, sequential lifted
evolution versus the assembled time-system solution, signed Hermitian solve,
power-of-two padding, and phase/scale recovery are checked classically.
data/carleman/validation/classical_checks.csv separates errors against original nonlinear
upwind NS from errors against the nonlinear Galerkin branch. The
nonlinear controls here use the SAME dt=0.01 s. The earlier dt=0.00125 s
temporal benchmark is not used for these local lifting checks. Full nonlinear
fixed-branch versus switching-upwind data also separate branch error from
Galerkin spatial error.
The
example errors concern the 0.1 s local interval and are CLASSICAL controls,
not HHL performance or full-horizon accuracy. They retain the shared grid
and initial state; no physical mesh independence is established.

validate_package is a fast MATLAB algebra/decoder check using prebuilt files.
validate_full_grid compares the full-grid descriptors and reduced polynomial
coefficients against the original MATLAB source and saved replay. It needs
a working MATLAB license and rebuilds the full spatial operators.
build_full_grid_data and build_carleman_examples regenerate the numerical
descriptors/examples from the original MATLAB source and supplied basis.
The flow model source is matlab/tornado/src/, which carleman_setup adds to the path. No extra MATLAB toolbox
or external quantum package is required just to load the prebuilt matrices.

The distinct errors are spatial Galerkin approximation, finite Euler step,
fixed upwind branch, Carleman degree truncation, inter-window restart,
and HHL numerical/measurement error. Increasing Carleman order alone cannot
remove the other errors. A small linear-system residual does not certify an
accurate physical perturbation field.
