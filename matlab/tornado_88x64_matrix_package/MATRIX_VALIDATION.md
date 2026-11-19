# Matrix construction validation

Executed with MATLAB R2026b. These checks validate classical matrix
construction and reference solutions.

## Supplied 88x64 source and exact full frozen system

- Laminar no-slip ground; dt=0.005 s; non-frozen source evolved to 200 s.
- Final source maximum swirl: 1.61891 m/s. This is mesh-dependent flow output.
- Maximum flux mismatch including initialization: 5.84e-13.
- Separate N=5 assembled all-at-once check: order 112,000, residual 4.98e-16,
  difference from original sequential states 7.08e-16.
- Exported N=10 system: order 224,000, nonzeros 1,458,802; cylindrical weighted
  nondimensional coordinates. Classical reference residual 2.83e-15.
- No full-grid reduction, time transformation, or condition number is claimed
  for that exported full saddle matrix.

## Supplied exact coarse-grid companion

- Separate 11x8 no-slip source evolved to 200 s with dt=0.005 s.
- Complete divergence-free basis; N=4. Reduced/time-transformed order 640.
- Identity-padded Hermitian order 2048, with signed eigenvalues.
- kappa2(Ared)=5.4151, kappa2(Atrans)=2.6198, by dense classical SVD.
- Reconstructed full velocity agrees with original sequential frozen equations
  within 6.71e-15 relative difference.
- Supplied Hermitian scaled matrices and reference vectors satisfy their
  normalized RHS equations to the checked tolerance of 1e-10.

## Two-mode approximation of the full-grid operator

- Two-mode Galerkin approximation of the 88x64 frozen operator at 200 s.
- N=4, order 8, Hermitian order 16. Not an exact full-grid reduction.
- Initial state projection difference 1.67e-16. This does NOT establish small
  subsequent spatial truncation error.
- kappa2(Ared)=5.4106; kappa2(Atrans)=2.6176.
- Reduced and transformed solution difference 8.96e-17.
- Hermitian encoding and normalized RHS checks passed.

The exporter was also exercised on an independent small source: its sparse
full system was solved directly and compared with the original sequential
reference to a relative tolerance of 1e-10. This checks the full row/column
scaling and RHS, in addition to the large-system residual check.

MATLAB's analyzer reports an array-growth performance suggestion for the
two-column prototype-basis construction. No syntax errors were reported in
the new launchers or exporters.
