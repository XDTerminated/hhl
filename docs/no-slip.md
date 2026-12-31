# No-slip ground trial

Run `START_NO_SLIP.m`. Default trial: 44 axial by 32 radial cells, dt=0.005 s,
T=200 s, N=1,5,10, sequential frozen windows plus a separate assembled
all-at-once check. Outputs go to `results_noslip_44x32_200s_dt005`, keeping
the previous free-slip outputs separate. Set Nz=88, Nr=64 in that script for
the second grid; its output name changes accordingly.

## Implementation

Set `cfg.groundBC='no-slip'`. At z=0, axial velocity was already fixed to zero
on the staggered ground face. Radial and swirl values are half a cell above
the ground; their ghost values are now the negative of the first interior
values. This imposes zero wall-interpolated radial and tangential velocity,
and changes both derivative and viscous stencils consistently. First-cell
velocities need not be zero: the wall itself lies below those cell centres.

The default remains `free-slip`. Older saved configurations without groundBC
are interpreted as free slip. The pressure projection, prescribed normal
fluxes, inlet profiles, outlet, symmetry cap, air viscosity and laminar
equations are unchanged. The explicit rate safeguard includes an extra margin
for the no-slip ground stencil. The inlet/ground corner retains discontinuous
boundary data; no smoothing, wall functions, or turbulence closure is added.

The divergence and pressure-gradient matrices and state counts are unchanged,
so the same boundary-compatible reduction applies. The frozen momentum
propagator changes, and its conditioning is recomputed rather than assumed.

## Verification

`check_tornado_no_slip` checks that linear-in-height tangential fields have the
correct zero axial second derivative at the ground, that only the expected
ground stencil changes, that old free-slip configurations retain their
operators, and that the pressure/divergence matrices remain compatible.
It then compares reduced and transformed solutions with original sequential
and assembled all-at-once solutions for a nonzero-swirl no-slip state.
The resulting report is saved in `checks/no_slip_checks.mat`.

The small-grid N=10 test recovered velocity to 1.30e-14 relative difference,
pressure impulse to 4.40e-12, and original equations to 1.70e-14 normalized
residual. Its transformed condition number was 2.6228. These are algebraic
checks, not flow validation or HHL execution.

## Conditioning the saved no-slip flow

After running START_NO_SLIP:

Run `START_NO_SLIP_CONDITIONING.m` for source-grid tests at 0, 80 and 200 s,
or use the following explicit settings. The bundled completed conditioning
study initially tests only the final state at 200 s.

```matlab
inputFile=fullfile(cfg.outputDir,'tornado_results.mat');
opts=struct;
opts.grid=[cfg.Nz cfg.Nr]; % match the source grid: no interpolation
opts.sampleTimes=[0 80 200];
opts.N=[10 20];
opts.explicitOrderLimit=0;
opts.fullSolveOrderLimit=0;
opts.outputDir=fullfile(cfg.outputDir,'conditioning');
study=run_tornado_conditioning(inputFile,opts);
```

## Completed 200-second trial

44x32 cells, dt=0.005 s, ordinary air viscosity, no-slip ground:

| N | Frozen duration (s) | Final velocity error vs matched N=1 | Final maximum swirl (m/s) |
|---|---:|---:|---:|
| 1 | 0.005 | 0 | 1.49517 |
| 5 | 0.025 | 0.01836% | 1.49494 |
| 10 | 0.050 | 0.04408% | 1.49461 |

These are final-time errors, not maximum errors over the trajectory. The
maximum mass-flux mismatch including initialization was 2.38e-13; maximum
cell divergence was 1.60e-13 1/s. The separate final-state N=5 assembled
all-at-once check (order 27,840) gave residual 2.77e-16 and state difference
3.07e-16. The non-frozen final pressure range was -0.03509 to 2.18911 Pa.

Final-state conditioning on the same 44x32 grid (no interpolation):

| N | Full order | Reduced order | Weighted full kappa2 estimate | Reduced kappa2 estimate | Transformed kappa2 |
|---|---:|---:|---:|---:|---:|
| 10 | 55,680 | 27,520 | 615.09 | 13.313 | 2.6349 |
| 20 | 111,360 | 55,040 | 1207.2 | 26.343 | 2.6519 |

All condition estimates converged. Reconstructed final velocity differences
were below 6.34e-14 and original-equation residuals below 7.69e-14. These are
single frozen-window tests from the saved non-frozen state, not a complete
200-second evolution in transformed coordinates. Their large time matrices
were handled matrix-free, with a dense spatial null-space basis. The earlier
assembled N=5 check is separate from these conditioning probes.

The dense null-space basis and reduced propagator become expensive on 88x64.
Initial conditioning checks can use 44x32 even with a finer source, provided
the resulting transfer is clearly reported. Use matching source/probe grids
when reporting actual-grid conditioning.

## Interpretation

The primary comparison is frozen versus non-frozen no-slip solutions on the
same grid and dt. Free-slip versus no-slip is a separate physical boundary
comparison, not freezing error. Mesh dependence is acceptable for this
discrete-scheme study; the calculation does not establish a resolved physical
wall layer, a grid-independent tornado, or a stationary vortex at 200 s.
