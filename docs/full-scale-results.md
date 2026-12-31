# Full-scale, half-UDF velocity test: results

The reference completed 600 s with a peak tangential speed of **74.1 m/s**. Over 400–600 s, maximum bulk velocity errors were **0.112% (N=5), 0.257% (N=10), and 0.000729% (Carleman 0.10 s)**. The selected disturbance showed transient amplification followed by decay; detailed disturbance-field errors were larger than bulk errors. All runs completed within the rate safeguard.

The higher-Reynolds-number trial completed using the full original geometry and **50% of the original UDF radial and tangential velocity profiles**, with unchanged air viscosity. The height-weighted mean inward inlet speed is **6.7289 m/s**, giving **Re_R=3.58875e+08**, based on R=800 m. This is **5000 times** the Reynolds number of the preceding 1:100 simulator case. All comparisons retain the 176 × 128 grid and use dt=0.01 s.

## Physical case and reference evolution

* H=1100 m, R=800 m, inlet height h=300 m, outlet radius r0=300 m.
* No-slip ground; prescribed axial inlet speed zero; interior axial flow solved.
* nu=1.5e-5 m²/s, rho=1.2 kg/m³; no turbulence closure.
* UDF height scale restored to 20 m and original velocity profiles multiplied by 0.5.
* Radial grid spacing 6.25 m; minimum axial spacing about 2.196 m.

N=1 marching ran from initialization to 600 s. Its maximum sampled tangential speed was **74.1249 m/s at 410 s**, and its tangential-speed maximum at 600 s was **62.0421 m/s**. The final computed outlet-gauge pressure range is **-23.6995 to 2776.7764 Pa**.

The reference velocity changes by 19.446% between 400 and 600 s, and by 2.695% over the final 20 s. A steady-state claim is not part of this trial. The full reference histories show energy, swirl, pressure, flux balance and inner meridional circulation.

## Scheme accuracy at the higher Reynolds number

All accuracy comparisons start from the same N=1 state at 400 s and continue to 600 s, for 200 physical seconds. Because L/U doubles relative to the simulator case, this is equivalent to its previous 100-second comparison in advective-time units. Each disturbed or undisturbed scheme uses its own evolving state.

| Scheme | Maximum velocity error | Final velocity error | Time RMS velocity error | Maximum disturbance-field error | Final disturbance-field error |
|---|---:|---:|---:|---:|---:|
| N5 | 0.112060% | 0.027750% | 0.067082% | 16.513% | 8.446% |
| N10 | 0.257412% | 0.064334% | 0.154646% | 34.218% | 18.129% |
| Carleman100ms | 0.000729% | 0.000070% | 0.000310% | 8.101% | 3.099% |

Velocity errors use the collocated cylindrical-volume-weighted three-component norm relative to the full-scale N=1 reference. Disturbance errors compare paired response fields and divide by the current N=1 disturbance norm. These are different denominators and different accuracy questions. Pressure errors for frozen schemes use the same outlet gauge in both solutions.

| Physical time (s) | N=5 velocity error | N=10 velocity error | Carleman velocity error |
|---:|---:|---:|---:|
| 420 | 0.099138% | 0.226899% | 0.000393% |
| 450 | 0.090258% | 0.207441% | 0.000585% |
| 500 | 0.069550% | 0.162270% | 0.000182% |
| 550 | 0.038202% | 0.087734% | 0.000113% |
| 600 | 0.027750% | 0.064334% | 0.000070% |

Frozen N=5 and N=10 use intervals of 0.05 and 0.10 s. Restarted degree-2 Carleman uses 0.10 s windows with ten fine steps. Its centre and upwind directions come from its own predicted state. All 67,328 velocity coordinates are retained without additional spatial or moment-factor-rank truncation. This is a classical accuracy test, not an HHL execution.

## Perturbation and amplitude dependence

The initial perturbation is introduced at 400 s. It has global relative velocity amplitude 1e-6 and geometric support r<200 m, z<300 m, concentrated near r=75 m and z=100 m. It is a discrete divergence-compatible meridional curl plus balanced swirl. Inlet conditions are identical in each pair.

For N=1, disturbance energy peaks at **2.0179 times its initial value at 404 s**. At 600 s it is **0.014073 times** its initial value. This is the measured response of the selected seed on the evolving full-scale state.

| Scheme | Peak disturbance energy / initial energy | Final energy / initial energy | Maximum response error / initial disturbance | Final response error / initial disturbance |
|---|---:|---:|---:|---:|
| N1 | 2.0179 | 0.014073 | 0.000% | 0.000% |
| N5 | 2.032 | 0.013761 | 6.110% | 1.002% |
| N10 | 2.0501 | 0.013091 | 12.605% | 2.151% |
| Carleman100ms | 2.0213 | 0.013931 | 6.202% | 0.368% |

A second N=1 trajectory uses a 100-times larger seed, epsilon=1e-4. After dividing that response by 100, its maximum discrepancy from the smaller-seed response is **3.312%**, ending at **1.298%**. This amplitude check qualifies the interpretation of the small-disturbance response; it is not a complete linear stability analysis.

The histories also report disturbance error divided by the fixed initial disturbance norm and by the full base-flow norm. They help distinguish a large percentage error in a small response from a large error in the overall velocity field.

## Comparison with the preceding simulator case

For this comparison only, full-scale velocities are expressed in the simulator velocity units (dividing by 50), and times are matched using the advective factor of two. The grid has the same cell indices and relative grading. The physical viscosity is unchanged, so the two cases have different dimensionless viscosities.

| Full-scale time (s) | Simulator time (s) | Dimensionless velocity-field difference |
|---:|---:|---:|
| 400 | 200 | 5.545% |
| 600 | 300 | 2.805% |

These are differences between physical-parameter cases, not errors of the frozen or Carleman schemes. Higher-Reynolds-number behavior is assessed within the retained grid and upwind discretization. It should not be interpreted as a grid-independent full-scale turbulence prediction.

## Verification and scope

The production viscosity remains 1.5e-5 m²/s. Scaling checks give RHS, projected-step and disturbance errors of 3.04e-16, 2.66e-16 and 1.90e-16. The reference maximum sampled divergence is 2.7951e-12, its maximum relative flux error is 1.1062e-12, and the maximum checked rate×dt is 0.21047 against the unchanged limit 0.8. All simulations completed without triggering their rate safeguards.

Full-scale geometry, larger Reynolds number, perturbation response, and same-grid scheme accuracy are now tested together. The calculation remains axisymmetric, omits a turbulence closure, and does not resolve or validate general three-dimensional tornado turbulence. The manuscript remains unchanged.

## Output files

These are in `data/tornado/full_scale_half_udf/`.

* [`final_fields_and_seed.png`](../data/tornado/full_scale_half_udf/final_fields_and_seed.png): swirl, computed gauge pressure, inner streamfunction and the scaled seed.
* [`reference_evolution.png`](../data/tornado/full_scale_half_udf/reference_evolution.png): full-scale reference evolution from 0 to 600 s.
* [`scheme_errors.png`](../data/tornado/full_scale_half_udf/scheme_errors.png): bulk and disturbance errors over 400–600 s.
* [`disturbance_evolution.png`](../data/tornado/full_scale_half_udf/disturbance_evolution.png): paired disturbance energies and two-amplitude comparison.
* `error_checkpoints.csv` and per-scheme `*_error_history.csv`: raw fractional error histories.
* `case_metrics.csv`, `case_config.mat`, `case_metadata.mat`, `inlet_profile.csv`: inputs and diagnostic metrics.
* `experiment_setup.mat`: initial state and seed at 400 s. Full trajectory MAT files are not kept in git.
