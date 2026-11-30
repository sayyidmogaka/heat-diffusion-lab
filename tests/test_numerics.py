"""Independent analytical, physical-balance, and decomposition checks."""

import numpy as np
import pytest
from heat_diffusion.config import Config
from heat_diffusion.core import (diagnostics, exact_sine, face_rates, local_fields,
                                 solve_serial, time_plan, update_interior)
from heat_diffusion.partition import row_partition


def test_constant_coefficient_cfl_and_final_time():
    config = Config(n=17, conductivity=2, capacity=3)
    _, k = local_fields(config)
    rates = face_rates(config, k)
    maximum = float(np.max(sum(rates)))
    assert maximum == pytest.approx(4*2/3*16**2)
    dt, steps = time_plan(config, maximum)
    assert dt*maximum <= config.cfl_safety+1e-14
    assert dt*steps == pytest.approx(config.final_time)


def test_discrete_sine_eigenmode_matches_euler_amplification():
    config = Config(n=17, initial="sine")
    result = solve_serial(config)
    eigenvalue = 8*(config.n-1)**2*np.sin(np.pi/(2*(config.n-1)))**2
    expected = result.initial*(1-result.dt*eigenvalue)**result.steps
    np.testing.assert_allclose(result.temperature, expected, atol=2e-14)


def test_combined_space_time_convergence_against_continuum_solution():
    errors = []
    for n in (17, 33, 65):
        config = Config(n=n, initial="sine")
        result = solve_serial(config)
        errors.append(np.max(np.abs(result.temperature-exact_sine(config))))
    orders = np.log(np.asarray(errors[:-1])/errors[1:])/np.log(2)
    assert np.all((orders > 1.8) & (orders < 2.2))


def test_euler_temporal_order_against_semidiscrete_solution():
    values = []
    n = 17
    eigenvalue = 8*(n-1)**2*np.sin(np.pi/(2*(n-1)))**2
    for safety in (0.9, 0.45):
        config = Config(n=n, initial="sine", cfl_safety=safety)
        result = solve_serial(config)
        exact_discrete = result.initial*np.exp(-eigenvalue*config.final_time)
        values.append((result.dt, np.max(np.abs(result.temperature-exact_discrete))))
    order = np.log(values[0][1]/values[1][1])/np.log(values[0][0]/values[1][0])
    assert 0.9 < order < 1.1


@pytest.mark.parametrize("contrast", [0, 1.2, 3.0])
def test_maximum_principle_and_dirichlet_boundaries(contrast):
    config = Config(n=17, contrast=contrast)
    result = solve_serial(config)
    assert result.temperature.min() >= -1e-14
    assert result.temperature.max() <= result.initial.max()+1e-14
    assert np.all(result.temperature[[0,-1], :] == 0)
    assert np.all(result.temperature[:, [0,-1]] == 0)
    assert result.temperature.sum() <= result.initial.sum()+1e-12


def test_heat_change_equals_boundary_flux_for_heterogeneous_one_step():
    config = Config(n=17, contrast=1.2)
    old, k = local_fields(config)
    rates = face_rates(config, k)
    dt, _ = time_plan(config, float(np.max(sum(rates))))
    new = np.zeros_like(old)
    update_interior(old, new, rates, dt)
    left, right, down, up = rates
    boundary_loss = (np.sum(left[:,0]*old[1:-1,1]) + np.sum(right[:,-1]*old[1:-1,-2])
                     + np.sum(down[0,:]*old[1,1:-1]) + np.sum(up[-1,:]*old[-2,1:-1]))
    factor = config.capacity/(config.n-1)**2
    assert factor*(new.sum()-old.sum()) == pytest.approx(-dt*factor*boundary_loss, abs=1e-15)


def test_row_partition_covers_uneven_grid_without_overlap():
    spans = [row_partition(65, 4, rank) for rank in range(4)]
    assert [stop-start for start, stop in spans] == [16,16,16,15]
    assert [r for start, stop in spans for r in range(start, stop)] == list(range(1,64))


def test_emulated_stripes_equal_serial_not_an_mpi_runtime_test():
    config = Config(n=17, contrast=0.8, final_time=0.002)
    reference = solve_serial(config)
    global_old = reference.initial.copy()
    for _ in range(reference.steps):
        global_new = np.zeros_like(global_old)
        for rank in range(3):
            start, stop = row_partition(config.n, 3, rank)
            local_old = global_old[start-1:stop+1].copy()
            _, k = local_fields(config, start, stop)
            local_new = np.zeros_like(local_old)
            update_interior(local_old, local_new, face_rates(config, k), reference.dt)
            global_new[start:stop] = local_new[1:-1]
        global_old = global_new
    np.testing.assert_allclose(global_old, reference.temperature, atol=1e-15)


@pytest.mark.parametrize("kwargs", [{"n":3},{"cfl_safety":1.1},{"capacity":0},
                                   {"contrast":-1},{"initial":"unknown"}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
