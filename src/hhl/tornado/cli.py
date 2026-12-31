"""Command-line launchers for the tornado simulator (ports of the START_*.m scripts).

    uv run tornado <command> [options]

Commands (MATLAB launcher in brackets):
  start-here            short free-slip trial, 44x32, 20 s           [START_HERE.m]
  no-slip               no-slip trial, 44x32, 200 s, N=1,5,10        [START_NO_SLIP.m]
  88x64-hhl             88x64 no-slip 200 s run, then HHL export      [START_88x64_HHL.m]
  export-88x64          HHL export from the bundled 88x64 results     [EXPORT_88x64_HHL.m]
  export-exact-coarse   exact reduction of the bundled 11x8 source    [export_tornado_exact_coarse_hhl.m]
  conditioning          conditioning probes on a 22x16 transfer grid  [START_CONDITIONING.m]
  no-slip-conditioning  conditioning on the no-slip run's own grid    [START_NO_SLIP_CONDITIONING.m]
  compare-grids         44x32 vs 88x64 radial profiles                [compare_tornado_grids.m]
  checks                every implementation check suite              [check_tornado*.m]
  plots                 every figure from bundled or saved results
  validate              compare this port with the bundled MATLAB results (all grids)

Later studies (UDF inlet, graded mesh, Carleman, perturbation, full scale):
  profile-inlet                 88x64 UDF no-slip 200 s, N=1,5,10            [START_PROFILE_INLET.m]
  fine-grid-marching            176x128 uniform UDF 200 s, N=1               [START_FINE_GRID_MARCHING.m]
  ground-refined-marching       176x128 ground-refined UDF 200 s, N=1        [START_GROUND_REFINED_MARCHING.m]
  compare-fine-grid             88x64 vs 176x128 fields and circulation      [COMPARE_FINE_GRID_MARCHING.m]
  compare-ground-refined        uniform vs ground-refined 176x128            [COMPARE_GROUND_REFINED_MARCHING.m]
  check-flow-steadiness         unsteadiness diagnostics of the three runs   [CHECK_FLOW_STEADINESS.m]
  inspect-circulation           meridional streamfunction of a saved run     [inspect_tornado_circulation.m]
  carleman-test                 dense orders 1-3 on the 11x8 grid, 80->90 s  [START_CARLEMAN_TEST.m]
  fine-carleman                 full-grid orders 1-2, 88x64 and 176x128      [START_FINE_CARLEMAN.m]
  rerun-saved-fine-carleman     repeat the 176x128 study from its saved state [RERUN_SAVED_FINE_CARLEMAN.m]
  long-time-perturbation        paired 1e-6 seeds, 200->300 s, ref to 600 s  [START_LONG_TIME_PERTURBATION.m]
  restarted-carleman            own-state Carleman windows, 200->210 s       [START_RESTARTED_CARLEMAN.m]
  analyze-long-time-perturbation                                             [ANALYZE_LONG_TIME_PERTURBATION.m]
  extended-frozen               continue frozen/disturbed runs 300->600 s    [START_EXTENDED_FROZEN.m]
  extended-carleman             continue Carleman runs 210->300 s            [START_EXTENDED_CARLEMAN.m]
  analyze-extended                                                           [WAIT_AND_ANALYZE_EXTENDED.m]
  explicit-implicit-trial       explicit vs implicit, dt=0.005/0.01/0.02     [START_EXPLICIT_IMPLICIT_TRIAL.m]
  explicit-implicit-references  finer-dt explicit references                 [START_EXPLICIT_IMPLICIT_REFERENCES.m]
  analyze-explicit-implicit                                                  [WAIT_AND_ANALYZE_EXPLICIT_IMPLICIT.m]
  full-scale                    full-scale half-UDF marching, 0->600 s       [START_FULL_SCALE_HALF_UDF.m]
  full-scale-carleman           paired full-scale Carleman, 400->600 s       [START_FULL_SCALE_CARLEMAN.m]
  analyze-full-scale                                                         [WAIT_AND_ANALYZE_FULL_SCALE.m]
  full-scale-plots              redraw the full-scale figures from the bundled MATLAB CSVs (no simulation)
  all-studies                   every study above in order (not full scale); stop any time, rerun to continue

Full-scale Carleman systems (Carleman linear systems + external HHL interface):
  carleman-hhl-start            load the smallest example (inputs only)      [START_HERE.m]
  carleman-hhl-validate         algebra/decoder + solver/restart interface checks (classical)
                                                                             [validate_package.m, tests/test_*.m]
  carleman-hhl-validate-full-grid  this port vs the supplied MATLAB full-grid data and replay
                                                                             [validate_full_grid.m]
  carleman-hhl-build-examples   rebuild inputs/ and examples/ into output/tornado/carleman
                                                                             [build_carleman_examples.m]
  carleman-hhl-build-full-grid  rebuild full_grid_polynomial.mat into the same folder
                                                                             [build_full_grid_data.m]

The WAIT_AND_ANALYZE_* scripts poll until runs finish; here the analyze-* commands
run once and report any missing input instead. Everything is written under
output/tornado/. The MATLAB reference results under data/ are read, never modified.
"""

import argparse
import os
import sys
import warnings
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=DeprecationWarning)

from hhl.tornado.config import DATA_DIR, OUTPUT_DIR, tornado_config  # noqa: E402

BUNDLED_88x64 = os.path.join(DATA_DIR, "results_noslip_88x64_200s_dt005", "tornado_results.mat")
BUNDLED_COARSE = os.path.join(DATA_DIR, "hhl_exact_coarse_source", "tornado_results.mat")


def _no_slip_dir(Nz, Nr, T=200, tag="dt005"):
    return os.path.join(OUTPUT_DIR, f"results_noslip_{Nz}x{Nr}_{T:g}s_{tag}")


def _trial(args, cfg):
    from hhl.tornado.run import run_tornado_trial

    if args.grid:
        cfg.Nz, cfg.Nr = args.grid
    if args.T is not None:
        cfg.T = args.T
    results = run_tornado_trial(cfg)
    print(f"Outputs are in {cfg.outputDir}")
    return results


def cmd_start_here(args):
    cfg = tornado_config()
    cfg.T = 20.0  # seconds; use 80 to extend the startup
    cfg.Nz = 44
    cfg.Nr = 32  # 22x16, 44x32, 88x64 keep the boundary alignment
    cfg.dt = 0.01
    cfg.frozenSteps = [1, 5, 10]
    cfg.solveMode = "sequential"  # 'all-at-once' for frozen-window solves
    cfg.outputDir = os.path.join(OUTPUT_DIR, "results")
    _trial(args, cfg)


def _no_slip_config(Nz, Nr):
    cfg = tornado_config()
    cfg.groundBC = "no-slip"
    cfg.Nz = Nz
    cfg.Nr = Nr
    cfg.dt = 0.005
    cfg.T = 200.0
    cfg.frozenSteps = [1, 5, 10]
    cfg.snapshotEvery = 200
    cfg.progressEvery = 2000
    cfg.solveMode = "sequential"
    return cfg


def cmd_no_slip(args):
    Nz, Nr = args.grid or (44, 32)
    cfg = _no_slip_config(Nz, Nr)
    if args.T is not None:
        cfg.T = args.T
    cfg.outputDir = _no_slip_dir(Nz, Nr, cfg.T)
    args.grid = None
    args.T = None
    _trial(args, cfg)


def cmd_88x64_hhl(args):
    from hhl.tornado.export import export_tornado_hhl

    cfg = _no_slip_config(88, 64)
    if args.T is not None:
        cfg.T = args.T
    cfg.outputDir = _no_slip_dir(88, 64, cfg.T)
    args.T = None
    _trial(args, cfg)
    opts = SimpleNamespace(stateTime=cfg.T, N=10, smallN=4, outputDir=os.path.join(cfg.outputDir, "hhl_handoff"))
    export_tornado_hhl(os.path.join(cfg.outputDir, "tornado_results.mat"), opts)
    print(f"Matrix export: {opts.outputDir}")


def cmd_export_88x64(args):
    from hhl.tornado.export import export_tornado_hhl

    source = args.input or BUNDLED_88x64
    opts = SimpleNamespace(
        stateTime=200,
        N=10,
        smallN=4,
        outputDir=os.path.join(OUTPUT_DIR, "results_noslip_88x64_200s_dt005", "hhl_handoff"),
    )
    export_tornado_hhl(source, opts)
    print(f"Matrix export: {opts.outputDir}")


def cmd_export_exact_coarse(args):
    from hhl.tornado.export import export_tornado_exact_coarse_hhl

    export_tornado_exact_coarse_hhl(
        args.input or BUNDLED_COARSE, os.path.join(OUTPUT_DIR, "hhl_exact_coarse_source", "handoff")
    )


def cmd_conditioning(args):
    from hhl.tornado.conditioning import run_tornado_conditioning

    opts = SimpleNamespace()
    opts.grid = list(args.grid or (22, 16))  # initial classical matrix diagnostic grid
    opts.sampleTimes = [0, 80, 200]  # stored non-frozen states; unavailable times skipped
    opts.N = [10, 20]  # P5 for N=10; P10 for N=20
    opts.outputDir = os.path.join(OUTPUT_DIR, "conditioning_results")
    run_tornado_conditioning(args.input or BUNDLED_88x64, opts)


def cmd_no_slip_conditioning(args):
    from hhl.tornado.conditioning import run_tornado_conditioning
    from hhl.tornado.io import load_results

    inputFile = args.input or os.path.join(_no_slip_dir(44, 32), "tornado_results.mat")
    assert os.path.isfile(inputFile), "Run the no-slip command first or pass --input to a saved no-slip result."
    c = load_results(inputFile).config
    assert c.groundBC == "no-slip", "Select a no-slip source file."
    opts = SimpleNamespace(
        grid=[c.Nz, c.Nr],
        sampleTimes=[0, 80, 200],
        N=[10, 20],
        explicitOrderLimit=0,
        fullSolveOrderLimit=0,
        outputDir=os.path.join(os.path.dirname(inputFile), "conditioning"),
    )
    run_tornado_conditioning(inputFile, opts)


def cmd_compare_grids(args):
    from hhl.tornado.compare_grids import compare_tornado_grids

    coarse = os.path.join(_no_slip_dir(44, 32), "reference_final_fields.csv")
    fine = os.path.join(DATA_DIR, "results_noslip_88x64_200s_dt005", "reference_final_fields.csv")
    assert os.path.isfile(coarse), "Run the no-slip command (44x32) first."
    compare_tornado_grids(coarse, fine, os.path.join(OUTPUT_DIR, "grid_comparison"))


def cmd_checks(args):
    import hhl.tornado.checks as C

    names = [
        "check_tornado",
        "check_tornado_conditioning",
        "check_tornado_no_slip",
        "check_tornado_marching_rhs",
        "check_tornado_inlet_profile",
        "check_tornado_graded_mesh",
        "check_tornado_continuation",
        "check_tornado_implicit",
        "check_tornado_full_scale",
        "check_tornado_carleman_lift",
        "check_tornado_carleman_factors",
        "check_tornado_carleman_blocks",
    ]
    # The perturbation-growth check reuses the carleman-test study when it exists.
    if os.path.isfile(os.path.join(OUTPUT_DIR, "carleman_spinup_10s", "carleman_study.mat")):
        names.append("check_tornado_perturbation_growth")
    for name in names:
        print(f"===== {name}")
        getattr(C, name)()


def cmd_validate(args):
    from hhl.tornado.validate import validate_88x64_package, validate_full_scale

    ok = validate_88x64_package()
    ok &= validate_full_scale(args.T or 2.0)
    print("All comparisons with MATLAB are within tolerance." if ok else "SOME COMPARISONS FAILED.")
    return 0 if ok else 1


# ---------------------------------------------------------------- later studies


def _out(*parts):
    return os.path.join(OUTPUT_DIR, *parts)


UDF_88 = _out("results_udf_noslip_88x64_200s_dt005")
UDF_176 = _out("results_udf_noslip_176x128_marching_200s_dt005")
UDF_GROUND = _out("results_udf_ground_refined_176x128_200s_dt005")
LONG = _out("long_time_perturbation_test")
EXTENDED = _out("extended_error_accumulation")
EXPLICIT_IMPLICIT = _out("explicit_implicit_trial")


def _udf_config(args, Nz, Nr, frozen, outDir):
    cfg = tornado_config()
    cfg.inletProfile = "udf"
    cfg.groundBC = "no-slip"
    cfg.udfLengthScale = 0.01
    cfg.udfVelocityScale = 0.01
    cfg.udfReferenceHeight = 20.0
    cfg.Nz = Nz
    cfg.Nr = Nr
    cfg.dt = 0.005
    cfg.T = args.T or 200.0
    cfg.frozenSteps = frozen
    cfg.solveMode = "sequential"
    cfg.snapshotEvery = 200
    cfg.progressEvery = 4000
    cfg.outputDir = outDir
    return cfg


def cmd_profile_inlet(args):
    from hhl.tornado.figures import plot_inlet_profile
    from hhl.tornado.run import run_tornado_trial

    cfg = _udf_config(args, 88, 64, [1, 5, 10], UDF_88)
    plot_inlet_profile(cfg, cfg.outputDir)
    run_tornado_trial(cfg)


def cmd_fine_grid_marching(args):
    from hhl.tornado.figures import plot_inlet_profile
    from hhl.tornado.run import run_tornado_trial

    cfg = _udf_config(args, 176, 128, [1], UDF_176)
    cfg.checkAllAtOnce = False
    cfg.marchingPredictor = "matrix-free"
    cfg.progressEvery = 2000
    plot_inlet_profile(cfg, cfg.outputDir)
    run_tornado_trial(cfg)


def cmd_ground_refined_marching(args):
    from hhl.tornado.config import tornado_ground_mesh
    from hhl.tornado.figures import plot_ground_mesh, plot_inlet_profile
    from hhl.tornado.io import write_table
    from hhl.tornado.run import run_tornado_trial

    cfg = tornado_ground_mesh(_udf_config(args, 176, 128, [1], UDF_GROUND), 80, 96)
    cfg.Nr = 128
    cfg.checkAllAtOnce = False
    cfg.marchingPredictor = "matrix-free"
    os.makedirs(cfg.outputDir, exist_ok=True)
    plot_inlet_profile(cfg, cfg.outputDir)
    plot_ground_mesh(cfg, cfg.outputDir)
    zf = cfg.zFaces
    write_table(
        os.path.join(cfg.outputDir, "axial_mesh.csv"),
        {"Cell": list(range(1, cfg.Nz + 1)), "Bottom_m": zf[:-1], "Top_m": zf[1:], "Dz_m": zf[1:] - zf[:-1]},
    )
    run_tornado_trial(cfg)


def _need(path, hint):
    assert os.path.isfile(path), f"Missing {os.path.normpath(path)}. {hint}"
    return path


def cmd_compare_fine_grid(args):
    from hhl.tornado.studies import compare_tornado_marching_grids

    compare_tornado_marching_grids(
        _need(os.path.join(UDF_88, "tornado_results.mat"), "Run profile-inlet first."),
        _need(os.path.join(UDF_176, "tornado_results.mat"), "Run fine-grid-marching first."),
        _out("comparison_udf_88x64_vs_176x128"),
    )


def cmd_compare_ground_refined(args):
    from hhl.tornado.studies import compare_tornado_ground_mesh

    compare_tornado_ground_mesh(
        _need(os.path.join(UDF_176, "tornado_results.mat"), "Run fine-grid-marching first."),
        _need(os.path.join(UDF_GROUND, "tornado_results.mat"), "Run ground-refined-marching first."),
        _out("comparison_uniform_vs_ground_refined"),
    )


def cmd_check_flow_steadiness(args):
    from hhl.tornado.studies import analyze_tornado_unsteadiness

    files = [
        _need(os.path.join(d, "tornado_results.mat"), "Run the three UDF marching commands first.")
        for d in (UDF_88, UDF_176, UDF_GROUND)
    ]
    analyze_tornado_unsteadiness(
        files, ["Uniform 88 x 64", "Uniform 176 x 128", "Ground refined 176 x 128"], _out("unsteadiness_analysis")
    )


def cmd_inspect_circulation(args):
    from hhl.tornado.studies import inspect_tornado_circulation

    inspect_tornado_circulation(args.input or _need(os.path.join(UDF_88, "tornado_results.mat"), "Pass --input."))


def cmd_carleman_test(args):
    from hhl.tornado.carleman import run_tornado_carleman_test
    from hhl.tornado.figures import plot_carleman_fields

    opts = SimpleNamespace(
        centerTime=80.0, horizon=args.T or 10.0, orders=[1, 2, 3], outputDir=_out("carleman_spinup_10s")
    )
    study = run_tornado_carleman_test(opts)
    plot_carleman_fields(study, opts.outputDir)


def cmd_fine_carleman(args):
    from hhl.tornado.carleman import run_tornado_fine_carleman, summarize_tornado_fine_carleman

    for source, name in ((UDF_88, "carleman_fine_88x64"), (UDF_GROUND, "carleman_fine_ground176x128")):
        run_tornado_fine_carleman(
            _need(os.path.join(source, "tornado_results.mat"), "Run the UDF marching commands first."),
            SimpleNamespace(centerTime=200.0, horizon=args.T or 0.5, outputDir=_out(name)),
        )
    summarize_tornado_fine_carleman(OUTPUT_DIR)


def cmd_rerun_saved_fine_carleman(args):
    from hhl.tornado.carleman import run_tornado_fine_carleman

    run_tornado_fine_carleman(
        _need(_out("carleman_fine_ground176x128", "fine_carleman_study.mat"), "Run fine-carleman first."),
        SimpleNamespace(centerTime=200.0, horizon=0.5, outputDir=_out("carleman_rerun_ground176x128")),
    )


def _long_setup():
    from hhl.tornado.build import tornado_build
    from hhl.tornado.io import loadmat_struct

    setup = loadmat_struct(
        _need(os.path.join(LONG, "experiment_setup.mat"), "Run long-time-perturbation first."), "study"
    )
    setup.initialVelocity = setup.initialVelocity.astype(float)
    return setup, tornado_build(setup.config)


def cmd_long_time_perturbation(args):
    from hhl.tornado.perturbation import run_tornado_long_perturbation_test

    run_tornado_long_perturbation_test(args.input, LONG)


def cmd_restarted_carleman(args):
    from hhl.tornado.carleman import run_tornado_restarted_carleman
    from hhl.tornado.checks import check_tornado_carleman_factors
    from hhl.tornado.io import savemat_struct
    from hhl.tornado.marching import run_tornado_continuation

    report = check_tornado_carleman_factors()
    savemat_struct(_out("checks", "restarted_carleman_factor_checks.mat"), report=report)
    setup, m = _long_setup()
    reference = run_tornado_continuation(
        m, setup.initialVelocity, 200, 210, 1, SimpleNamespace(snapshotSeconds=1.0, progressSeconds=10.0)
    )
    run_tornado_restarted_carleman(m, setup, reference, LONG)


def cmd_analyze_long_time_perturbation(args):
    from hhl.tornado.perturbation import analyze_tornado_long_perturbation

    _, m = _long_setup()
    analyze_tornado_long_perturbation(m, LONG)


def cmd_extended_frozen(args):
    from hhl.tornado.marching import run_tornado_continuation
    from hhl.tornado.perturbation import load_run

    setup, m = _long_setup()
    os.makedirs(EXTENDED, exist_ok=True)
    reference = load_run(LONG, "reference_N1_200to600.mat")
    names = [
        "unperturbed_N5",
        "unperturbed_N10",
        "perturbed_N1_eps1e6",
        "perturbed_N5_eps1e6",
        "perturbed_N10_eps1e6",
        "perturbed_N1_eps1e4",
    ]
    for name, N in zip(names, (5, 10, 1, 5, 10, 1)):
        target = os.path.join(EXTENDED, f"{name}_300to600.mat")
        if os.path.isfile(target) and str(load_run(EXTENDED, os.path.basename(target)).status) == "complete":
            continue
        y0 = load_run(LONG, f"{name}_200to300.mat").final
        run_tornado_continuation(
            m,
            y0,
            300,
            600,
            N,
            SimpleNamespace(snapshotSeconds=1.0, progressSeconds=25.0, outputFile=target),
            reference if name.startswith("unperturbed") else None,
        )


def cmd_extended_carleman(args):
    import numpy as np

    from hhl.tornado.carleman import (
        run_tornado_carleman_continuation,
        tornado_carleman_physical_action,
        tornado_carleman_physical_context,
    )
    from hhl.tornado.checks import check_tornado_carleman_blocks
    from hhl.tornado.io import savemat_struct
    from hhl.tornado.marching import tornado_increment_sampling
    from hhl.tornado.perturbation import load_run

    report = check_tornado_carleman_blocks()
    setup, m = _long_setup()
    os.makedirs(EXTENDED, exist_ok=True)
    m.incrementSamples = tornado_increment_sampling(m)
    ctx = tornado_carleman_physical_context(m, setup.initialVelocity)
    old = SimpleNamespace(**vars(ctx))
    old.m = SimpleNamespace(**vars(m))
    old.m.incrementSamples = None
    X = 0.001 * np.random.default_rng(92).standard_normal((m.ny, 3))
    report.fineActionErrors = [
        np.linalg.norm(tornado_carleman_physical_action(old, X, k) - tornado_carleman_physical_action(ctx, X, k))
        / np.linalg.norm(tornado_carleman_physical_action(old, X, k))
        for k in ("linear", "quadratic")
    ]
    assert max(report.fineActionErrors) < 1e-11
    savemat_struct(os.path.join(EXTENDED, "block_action_checks.mat"), report=report)
    reference = load_run(LONG, "reference_N1_200to600.mat")
    for window, perturbed in ((0.05, False), (0.1, False), (0.05, True)):
        name = f"restarted_carleman_window{round(1000 * window):03d}ms_perturbed{int(perturbed)}"
        target = os.path.join(EXTENDED, f"{name}_210to300.mat")
        if os.path.isfile(target) and str(load_run(EXTENDED, os.path.basename(target)).status) == "complete":
            continue
        y0 = load_run(LONG, f"{name}.mat").final
        run_tornado_carleman_continuation(
            m, y0, 210, 300, window, perturbed, SimpleNamespace(outputFile=target), reference
        )


def cmd_analyze_extended(args):
    from hhl.tornado.studies import analyze_tornado_extended_errors

    _, m = _long_setup()
    analyze_tornado_extended_errors(m, LONG, EXTENDED)


def cmd_explicit_implicit_trial(args):
    import numpy as np
    from scipy.sparse import eye
    from scipy.sparse.linalg import spsolve

    from hhl.tornado.checks import check_tornado_implicit
    from hhl.tornado.core import tornado_operator
    from hhl.tornado.io import savemat_struct
    from hhl.tornado.marching import (
        ContinuationRateError,
        run_tornado_continuation,
        run_tornado_implicit,
        tornado_implicit_context,
        tornado_implicit_predictor,
    )

    os.makedirs(EXPLICIT_IMPLICIT, exist_ok=True)
    report = check_tornado_implicit()
    setup, m = _long_setup()
    y = setup.initialVelocity
    # Verify the full-grid scalar-block predictor before evolving any new case.
    ctx = tornado_implicit_context(m, y)
    H, b, _ = tornado_operator(m, y)
    a, _ = tornado_implicit_predictor(m, y, ctx, True)
    v = spsolve((eye(m.ny) - m.c.dt * H).tocsc(), y + m.c.dt * b)
    report.fullGridPredictorError = np.linalg.norm(a - v) / np.linalg.norm(v)
    assert report.fullGridPredictorError < 1e-11
    savemat_struct(os.path.join(EXPLICIT_IMPLICIT, "implicit_checks.mat"), report=report)
    cases = [(0.005, 1), (0.005, 5), (0.005, 10), (0.01, 1), (0.02, 1)]
    delta = setup.initialPerturbation.astype(float)
    for dt, N in cases:
        m.c.dt = dt
        for disturbed in (False, True):
            target = os.path.join(
                EXPLICIT_IMPLICIT, f"implicit_dt{round(dt * 1e6):06d}us_N{N:02d}_pert{int(disturbed)}.mat"
            )
            if not os.path.isfile(target):
                run_tornado_implicit(
                    m,
                    y + disturbed * delta,
                    200,
                    220,
                    N,
                    SimpleNamespace(snapshotSeconds=0.5, progressSeconds=5.0, outputFile=target),
                )
    for dt, N in cases:
        m.c.dt = dt
        for disturbed in (False, True):
            # Reuse the identical existing 0.005 s trajectories where available.
            if dt == 0.005:
                old = (
                    f"perturbed_N{N}_eps1e6_200to300.mat"
                    if disturbed
                    else "reference_N1_200to600.mat"
                    if N == 1
                    else f"unperturbed_N{N}_200to300.mat"
                )
                if os.path.isfile(os.path.join(LONG, old)):
                    continue
            target = os.path.join(
                EXPLICIT_IMPLICIT, f"explicit_dt{round(dt * 1e6):06d}us_N{N:02d}_pert{int(disturbed)}.mat"
            )
            if not os.path.isfile(target):
                try:
                    run_tornado_continuation(
                        m,
                        y + disturbed * delta,
                        200,
                        220,
                        N,
                        SimpleNamespace(snapshotSeconds=0.5, progressSeconds=5.0, outputFile=target),
                    )
                except ContinuationRateError:
                    print(f"Explicit dt={dt:g} hit its conservative rate safeguard; partial output retained.")
    print("Explicit/implicit paired trial complete.")


def cmd_explicit_implicit_references(args):
    from hhl.tornado.marching import run_tornado_continuation
    from hhl.tornado.perturbation import load_run

    setup, m = _long_setup()
    os.makedirs(EXPLICIT_IMPLICIT, exist_ok=True)
    for dt in (0.00125, 0.000625):
        m.c.dt = dt
        for disturbed in (False, True):
            target = os.path.join(EXPLICIT_IMPLICIT, f"reference_dt{round(dt * 1e6):06d}us_pert{int(disturbed)}.mat")
            if (
                os.path.isfile(target)
                and str(load_run(EXPLICIT_IMPLICIT, os.path.basename(target)).status) == "complete"
            ):
                continue
            run_tornado_continuation(
                m,
                setup.initialVelocity + disturbed * setup.initialPerturbation.astype(float),
                200,
                220,
                1,
                SimpleNamespace(snapshotSeconds=0.5, progressSeconds=5.0, outputFile=target),
            )
    print("Fine-time explicit reference pairs complete.")


def cmd_analyze_explicit_implicit(args):
    from hhl.tornado.studies import analyze_tornado_explicit_implicit, compare_tornado_implicit_conditioning

    setup, m = _long_setup()
    compare_tornado_implicit_conditioning(m, setup.initialVelocity, EXPLICIT_IMPLICIT)
    analyze_tornado_explicit_implicit(m, setup, EXPLICIT_IMPLICIT, LONG)


def cmd_full_scale(args):
    from hhl.tornado.full_scale import run_full_scale_half_udf

    run_full_scale_half_udf()


def cmd_full_scale_carleman(args):
    from hhl.tornado.full_scale import run_full_scale_carleman

    run_full_scale_carleman(setupFile=args.input)


def cmd_analyze_full_scale(args):
    from hhl.tornado.build import tornado_build
    from hhl.tornado.config import tornado_full_scale_config
    from hhl.tornado.full_scale import analyze_tornado_full_scale

    c = tornado_full_scale_config()
    analyze_tornado_full_scale(tornado_build(c), c.outputDir)


def cmd_full_scale_plots(args):
    """Redraw MATLAB's full-scale history figures from its bundled CSV tables, plus the 400 s fields."""
    from hhl.tornado.build import tornado_build
    from hhl.tornado.config import DATA_DIR, tornado_full_scale_config
    from hhl.tornado.core import tornado_marching_rhs, tornado_project
    from hhl.tornado.figures import plot_full_scale_fields, plot_full_scale_tables, plot_ground_mesh, plot_inlet_profile
    from hhl.tornado.io import loadmat_struct

    source = os.path.join(DATA_DIR, "full_scale_half_udf")
    out = _out("full_scale_half_udf", "figures_from_matlab_tables")
    os.makedirs(out, exist_ok=True)
    print(f"Tables from {os.path.normpath(source)}")
    plot_full_scale_tables(source, out)
    c = tornado_full_scale_config()
    m = tornado_build(c)
    plot_inlet_profile(c, out)
    plot_ground_mesh(c, out)
    setup = loadmat_struct(os.path.join(source, "experiment_setup.mat"), "study")
    y = setup.initialVelocity.astype(float)
    # Pressure of the 400 s state: the impulse of the next projected step, as the runs record it.
    rhs, _, _ = tornado_marching_rhs(m, y)
    _, impulse = tornado_project(m, y + c.dt * rhs)
    plot_full_scale_fields(m, y, c.rho * impulse / c.dt, setup, out, label="400 s")


def cmd_plots(args):
    from hhl.tornado import plots
    from hhl.tornado.build import tornado_build
    from hhl.tornado.io import load_results, loadmat_struct

    # This port's own 88x64 run also holds the N=5,10 frozen runs; the bundled MATLAB file has only N=1.
    own88 = os.path.join(_no_slip_dir(88, 64), "tornado_results.mat")
    source = args.input or (own88 if os.path.isfile(own88) else BUNDLED_88x64)
    results = load_results(source)
    m = tornado_build(results.config)
    out = os.path.join(OUTPUT_DIR, "figures")
    results.config.outputDir = out
    m.c.outputDir = out
    print(f"Flow figures from {os.path.normpath(source)}")
    plots.tornado_plot(m, results)
    plots.plot_flow_overview(m, results, out)
    plots.plot_swirl_evolution(m, results, out)
    plots.plot_time_history(results, out)

    # Matrix figures: prefer this port's exports, fall back to the bundled MATLAB ones.
    def pick(*parts):
        mine = os.path.join(OUTPUT_DIR, *parts)
        return mine if os.path.isfile(mine) else os.path.join(DATA_DIR, *parts)

    handoff = ("results_noslip_88x64_200s_dt005", "hhl_handoff")
    fullFile = pick(*handoff, "full_frozen_system.mat")
    tinyFile = pick(*handoff, "tiny_hhl_systems.mat")
    exactFile = pick("hhl_exact_coarse_source", "handoff", "exact_coarse_hhl.mat")
    print(
        f"Matrix figures from {os.path.normpath(os.path.dirname(fullFile))} and "
        f"{os.path.normpath(os.path.dirname(exactFile))}"
    )
    full = loadmat_struct(fullFile, "fullSystem")
    tiny = loadmat_struct(tinyFile, "tiny")
    exact = loadmat_struct(exactFile, "exact")
    for obj, keys in ((full, ("N", "ny", "np")), (exact, ("N", "p", "n"))):
        for k in keys:
            setattr(obj, k, int(getattr(obj, k)))
    plots.plot_matrix_structure(full, exact, out)
    plots.plot_matrix_conditioning(exact, tiny, out)


STUDY_CHAIN = [
    ("profile-inlet", "88x64 UDF marching, N=1,5,10 (~20 min)"),
    ("fine-grid-marching", "176x128 uniform UDF marching (~15 min)"),
    ("ground-refined-marching", "176x128 ground-refined UDF marching (~15 min)"),
    ("compare-fine-grid", "88x64 vs 176x128 comparison"),
    ("compare-ground-refined", "uniform vs ground-refined comparison"),
    ("check-flow-steadiness", "unsteadiness diagnostics"),
    ("inspect-circulation", "meridional streamfunction of the 88x64 run"),
    ("carleman-test", "dense Carleman orders 1-3 on 11x8 (~5 min)"),
    ("fine-carleman", "full-grid Carleman, 88x64 and 176x128 (~5 min)"),
    ("long-time-perturbation", "176x128 reference 200->600 s and paired disturbances (~1 hr)"),
    ("restarted-carleman", "own-state Carleman windows 200->210 s (~20 min)"),
    ("analyze-long-time-perturbation", "perturbation analysis and figures"),
    ("extended-frozen", "frozen and disturbed runs 300->600 s (~2 hr)"),
    ("extended-carleman", "Carleman runs 210->300 s (~1.5 hr)"),
    ("analyze-extended", "error-accumulation analysis and figures"),
    ("explicit-implicit-trial", "implicit and explicit runs 200->220 s (~40 min)"),
    ("explicit-implicit-references", "finer-dt explicit references (~30 min)"),
    ("analyze-explicit-implicit", "explicit/implicit analysis and figures"),
]
CHAIN_DIR = os.path.join(OUTPUT_DIR, ".study_chain")


def cmd_all_studies(args):
    """Run every simulator-scale study in order; safe to stop and run again.

    Finished stages are marked in output/tornado/.study_chain/ and skipped. Inside a stage,
    each long run saves itself about every 10 minutes and continues from there.
    Delete a stage's .done file to redo it.
    """
    import time

    os.makedirs(CHAIN_DIR, exist_ok=True)
    for k, (name, what) in enumerate(STUDY_CHAIN, start=1):
        marker = os.path.join(CHAIN_DIR, name + ".done")
        if os.path.isfile(marker):
            print(f"[{k}/{len(STUDY_CHAIN)}] {name}: already done", flush=True)
            continue
        print(f"\n[{k}/{len(STUDY_CHAIN)}] {name}: {what}", flush=True)
        clock = time.perf_counter()
        COMMANDS[name](SimpleNamespace(T=None, input=None, grid=None))
        with open(marker, "w") as fh:
            fh.write(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')} in {time.perf_counter() - clock:.0f} s\n")
        print(f"[{k}/{len(STUDY_CHAIN)}] {name}: done in {(time.perf_counter() - clock) / 60:.1f} min", flush=True)
    print("\nAll studies complete.")


def cmd_carleman_hhl_start(args):
    from hhl.tornado.carleman_hhl import start_here

    start_here()


def cmd_carleman_hhl_validate(args):
    from hhl.tornado.carleman_hhl import test_restart_interface, test_solver_interface, validate_package

    print("validate_package:", vars(validate_package()))
    print("test_solver_interface:", vars(test_solver_interface()))
    print("test_restart_interface:", vars(test_restart_interface()))
    print("Classical package checks passed. No HHL circuit was executed.")


def cmd_carleman_hhl_validate_full_grid(args):
    from hhl.tornado.carleman_hhl import validate_full_grid

    print("validate_full_grid:", vars(validate_full_grid()))
    print("Full-grid dimension and coefficient-access checks passed.")


def cmd_carleman_hhl_build_examples(args):
    from hhl.tornado.carleman_hhl import build_carleman_examples

    for path in build_carleman_examples():
        print("wrote", path)


def cmd_carleman_hhl_build_full_grid(args):
    from hhl.tornado.carleman_hhl import build_full_grid_data

    print("wrote", build_full_grid_data())


COMMANDS = {
    "start-here": cmd_start_here,
    "no-slip": cmd_no_slip,
    "88x64-hhl": cmd_88x64_hhl,
    "export-88x64": cmd_export_88x64,
    "export-exact-coarse": cmd_export_exact_coarse,
    "conditioning": cmd_conditioning,
    "no-slip-conditioning": cmd_no_slip_conditioning,
    "compare-grids": cmd_compare_grids,
    "checks": cmd_checks,
    "plots": cmd_plots,
    "validate": cmd_validate,
    "profile-inlet": cmd_profile_inlet,
    "fine-grid-marching": cmd_fine_grid_marching,
    "ground-refined-marching": cmd_ground_refined_marching,
    "compare-fine-grid": cmd_compare_fine_grid,
    "compare-ground-refined": cmd_compare_ground_refined,
    "check-flow-steadiness": cmd_check_flow_steadiness,
    "inspect-circulation": cmd_inspect_circulation,
    "carleman-test": cmd_carleman_test,
    "fine-carleman": cmd_fine_carleman,
    "rerun-saved-fine-carleman": cmd_rerun_saved_fine_carleman,
    "long-time-perturbation": cmd_long_time_perturbation,
    "restarted-carleman": cmd_restarted_carleman,
    "analyze-long-time-perturbation": cmd_analyze_long_time_perturbation,
    "extended-frozen": cmd_extended_frozen,
    "extended-carleman": cmd_extended_carleman,
    "analyze-extended": cmd_analyze_extended,
    "explicit-implicit-trial": cmd_explicit_implicit_trial,
    "explicit-implicit-references": cmd_explicit_implicit_references,
    "analyze-explicit-implicit": cmd_analyze_explicit_implicit,
    "full-scale": cmd_full_scale,
    "full-scale-carleman": cmd_full_scale_carleman,
    "analyze-full-scale": cmd_analyze_full_scale,
    "full-scale-plots": cmd_full_scale_plots,
    "all-studies": cmd_all_studies,
    "carleman-hhl-start": cmd_carleman_hhl_start,
    "carleman-hhl-validate": cmd_carleman_hhl_validate,
    "carleman-hhl-validate-full-grid": cmd_carleman_hhl_validate_full_grid,
    "carleman-hhl-build-examples": cmd_carleman_hhl_build_examples,
    "carleman-hhl-build-full-grid": cmd_carleman_hhl_build_full_grid,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--grid", nargs=2, type=int, metavar=("NZ", "NR"), help="override the grid")
    parser.add_argument("--T", type=float, help="override the simulated time (s)")
    parser.add_argument("--input", help="override the source tornado_results.mat")
    args = parser.parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
