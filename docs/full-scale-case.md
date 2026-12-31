# Full-scale test with half of the original UDF velocities

This case restores the original geometry and evaluates the original radial and tangential UDF profiles at 50% of their original velocity magnitudes. It retains air viscosity and solves the same incompressible axisymmetric Navier–Stokes discretization without a turbulence closure. Axial inlet velocity remains zero; interior axial velocity is solved.

## Physical case

* Height H=1100 m, outer radius R=800 m, inlet height h=300 m and axial-outlet radius r0=300 m.
* No-slip ground; axis regularity, symmetry boundaries and pressure outlet as in the preceding calculation.
* Kinematic viscosity nu=1.5e-5 m²/s and density rho=1.2 kg/m³.
* UDF length scale=1, velocity scale=0.5, original reference height=20 m.

Writing a=z/(20 m), the imposed radial velocity is -16.055 a^0.1429 m/s below 20 m and (24.63 a^0.1736 - 40.685) m/s above 20 m. Tangential velocity is 10.15 a^0.1816 m/s throughout the inlet. The profile is prescribed on the outer radial boundary for 0<z<300 m. The constant-mode configuration values -10 and 15 m/s supply reference bookkeeping only; UDF mode supplies the actual inlet velocities.

On the chosen mesh, the height-weighted mean inward radial inlet speed is 6.72889911 m/s. Using the outer radius as the length scale gives Re_R=Ubar*R/nu=3.58874619e8. Using inlet height gives Re_h=1.34577982e8. These Reynolds numbers state their characteristic length explicitly.

Relative to the preceding 1:100 simulator calculation, length is multiplied by 100 and velocity by 50, while viscosity is unchanged. Thus Reynolds number is multiplied by 5000. This deliberately changes the Reynolds number; it is not a Reynolds-matched geometrically similar flow.

## Grid and comparison times

The initial trial retains 176 axial cells and 128 radial cells with the same relative concentration of axial cells near the ground. Radial spacing is 6.25 m; the smallest axial cell is about 2.196 m. This tests the numerical scheme at the higher Reynolds number on a fixed discretization. It does not establish a mesh-converged full-scale turbulent solution, and axisymmetry excludes azimuthal disturbance modes.

The fine time step is 0.01 s. Since characteristic advective time L/U doubles relative to the simulator case, both the time step and the comparison intervals double. The dimensionless advective step is retained, while the relative effect of physical viscosity is reduced by 5000.

Ordinary N=1 marching starts from the pressure-projected zero-velocity initialization and runs to 400 s. It then continues to 600 s. All scheme comparisons start from the common reference state at 400 s and cover 200 physical seconds, corresponding to the previous 100-second comparison in advective-time units.

* Frozen N=5: coefficients refreshed every 0.05 s.
* Frozen N=10: coefficients refreshed every 0.10 s.
* Degree-2 restarted Carleman: 0.10 s windows, ten fine steps per window, using its own predicted state for recentering and branch selection.

Carleman retains every spatial velocity coordinate and uses exact signed second-moment factors without rank truncation. Reference errors are evaluated afterward, so reference states do not enter its advancement. No HHL execution or conditioning transformation is part of these marching accuracy tests.

## Disturbance test

The existing localized disturbance is enlarged geometrically by 100. Its initial support is r<200 m and z<300 m, with its envelope concentrated near r=75 m, z=100 m. A discrete streamfunction curl supplies a divergence-compatible meridional increment, and a balanced tangential increment is added. Its global cylindrical-volume-weighted velocity norm is 1e-6 of the base-flow norm at 400 s.

N=1, N=5, N=10 and Carleman each have an undisturbed and disturbed trajectory. Each advances its own state and selects coefficients from its own state. A second N=1 disturbance with 100 times the initial amplitude (1e-4) tests amplitude dependence. Boundary data are identical in each pair.

The analysis distinguishes instantaneous bulk velocity error, time RMS bulk error, disturbance-field error relative to the current reference disturbance, and error relative to the initial disturbance. It also retains component velocity errors, disturbance-energy gain and the two-amplitude check. Diagnostics are sampled every 2 s; maxima refer to these samples.

## Scale verification

`check_tornado_full_scale` verifies the coordinate and velocity scaling, the pressure-projected update, and the scaled disturbance on a small ground-refined grid. The equivalent small-coordinate viscosity in this algebraic check is 3e-9 m²/s, exactly 1/5000 of the physical full-scale viscosity. That small-coordinate value is used only to check dimensional consistency; the production full-scale viscosity remains 1.5e-5 m²/s.

The RHS, time-step and disturbance scaling errors are 3.04e-16, 2.66e-16 and 1.90e-16. Sparse block Carleman actions are additionally checked against the original columnwise implementation on the full grid before the long run.

## Files and execution

* `tornado_full_scale_config` defines the physical case and mesh.
* `START_FULL_SCALE_HALF_UDF` runs the marching spin-up, reference, frozen and disturbed cases.
* `START_FULL_SCALE_CARLEMAN` runs the paired Carleman cases from the 400 s state, using the saved one in `data/` if there is no local run.
* `WAIT_AND_ANALYZE_FULL_SCALE` waits for completed outputs and writes comparisons and figures.

Reference results are in `data/tornado/full_scale_half_udf`; new runs are written to `output/matlab/tornado/full_scale_half_udf`. `case_metadata.mat` and `inlet_profile.csv` record the physical inputs. `experiment_setup.mat` retains the 400 s state and disturbance. Full trajectory MAT files retain the numerical states and pressure where evaluated; they are too large for git and are regenerated by the scripts.

The numerical report is [full-scale-results.md](full-scale-results.md). CSV histories and checkpoint tables contain raw fractional errors; reported percentages multiply these fractions by 100. `plot_tornado_full_scale_tables` regenerates the history figures directly from CSV files.

When the preceding simulator states are present, `changed_Re_comparison.csv` compares dimensionless velocities at corresponding advective times (full-scale 400/600 s against simulator 200/300 s). This is a comparison between two physical parameter cases, separate from the numerical-scheme errors measured against the new full-scale N=1 reference.
