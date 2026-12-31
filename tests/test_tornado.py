"""Tornado self-checks, and agreement with the MATLAB reference results in data/."""

import pytest

from hhl.tornado import carleman_hhl, checks, validate

# check_tornado_perturbation_growth is left out: it needs the output of the carleman-test study.
CHECKS = [
    checks.check_tornado,
    checks.check_tornado_conditioning,
    checks.check_tornado_no_slip,
    checks.check_tornado_marching_rhs,
    checks.check_tornado_inlet_profile,
    checks.check_tornado_graded_mesh,
    checks.check_tornado_continuation,
    checks.check_tornado_implicit,
    checks.check_tornado_full_scale,
    checks.check_tornado_carleman_lift,
    checks.check_tornado_carleman_factors,
    checks.check_tornado_carleman_blocks,
]


@pytest.mark.parametrize("check", CHECKS, ids=lambda f: f.__name__)
def test_self_check(check):
    check()


def test_matches_matlab_exports():
    assert validate.validate_88x64_package()


def test_matches_matlab_full_scale():
    assert validate.validate_full_scale(2.0)


@pytest.mark.parametrize(
    "check",
    [
        carleman_hhl.validate_package,
        carleman_hhl.test_solver_interface,
        carleman_hhl.test_restart_interface,
        carleman_hhl.validate_full_grid,
    ],
    ids=lambda f: f.__name__,
)
def test_carleman(check):
    check()
