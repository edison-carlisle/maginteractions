import numpy as np

from maginteractions import MagInteractions


def test_j_hessian_simple_cubic_nearest_neighbors():
    lattice_constant = 4.0  # Å
    exchange = -10.0  # K
    model = MagInteractions(lat_vecs=lattice_constant * np.eye(3),
                            basis_vecs=np.zeros((1, 3)), j_ij=[exchange], r_max=5.0)
    model.make_interaction_matrix()

    q = np.array([0.2, 0.4, 0.6])  # Å⁻¹
    # J(q) = 2J sum_i cos(a q_i). Allow for finite-difference truncation
    # and cancellation at the default step of 1e-4 Å⁻¹.
    expected = np.diag(-2 * exchange * lattice_constant**2 * np.cos(lattice_constant * q))
    actual = model.calculate_j_hessian(q)
    assert actual.shape == (3, 3)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)


def test_reciprocal_orf_satisfies_cubic_sum_rule():
    model = MagInteractions(lat_vecs=4.0 * np.eye(3), basis_vecs=np.zeros((1, 3)),
                            j_ij=[-10.0], temperatures=[10., 40.], r_max=5.)
    model.make_interaction_matrix()
    zone = model.brillouin_zone_spectrum()
    fields = model.calculate_orf_reciprocal_space(spectrum=zone)
    # Midpoints of all pairs of cube vertices give a 3 x 3 x 3 grid.
    assert zone.q_vecs.shape == (27, 3)
    spectrum = -20 * np.cos(4 * zone.q_vecs).sum(axis=1)
    assert fields.shape == (2,)
    assert np.isfinite(fields).all()
    denominators = 1 - model.calc_chi_0()[:, None] * (spectrum - fields[:, None])
    assert (denominators > 0).all()
    np.testing.assert_allclose(np.mean(1 / denominators, axis=1), 1, atol=1e-8, rtol=0)


def test_anisotropic_spectrum_preserves_site_component_order():
    model = MagInteractions(lat_vecs=4.0 * np.eye(3),
                            basis_vecs=np.array([[0., 0., 0.], [2., 0., 0.]]),
                            j_ij=[-3.], anisotropy=[1., 2., 4.], r_max=5.)
    model.make_interaction_matrix()
    spectrum = model.exchange_spectrum([0., 0., 0.], eigenvectors=True)
    values, vectors = spectrum.eigenvalues, spectrum.eigenvectors
    # At Gamma each site couples to its two neighbors on the other sublattice.
    matrix = np.kron(np.eye(2), np.diag([2., 4., 8.]))
    matrix += np.kron([[0., -6.], [-6., 0.]], np.eye(3))
    assert values.shape == (1, 6)
    assert vectors.shape == (1, 6, 6)
    u = vectors[0]
    np.testing.assert_allclose(u @ np.diag(values[0]) @ u.T, matrix, atol=1e-13)


def test_complex_exchange_phase_and_input_shape():
    model = MagInteractions(lat_vecs=4.0 * np.eye(3),
                            basis_vecs=np.array([[0., 0., 0.], [2., 0., 0.]]),
                            j_ij=[-3.], r_max=5.)
    model.make_interaction_matrix()
    q = np.array([np.pi / 8, 0., 0.])
    matrix = model.exchange_matrix(q)[0]
    # R=0 and R=+a both connect site 0 to site 1.
    np.testing.assert_allclose(matrix[0, 1], -3 * (1 - 1j), atol=1e-14)
    spectrum = model.exchange_spectrum(q, eigenvectors=True)
    u = spectrum.eigenvectors[0]
    np.testing.assert_allclose(u @ np.diag(spectrum.eigenvalues[0]) @ u.conj().T,
                               matrix, atol=1e-13)
    for invalid in (np.ones((3, 2)), [0., np.inf, 0.]):
        with np.testing.assert_raises(ValueError):
            model.exchange_matrix(invalid)


def test_real_orf_restores_damping_on_failure():
    from types import SimpleNamespace

    model = MagInteractions()
    for attrs in ({}, {"dampingMat": None}, {"dampingMat": np.eye(3)}):
        model.magstruc = SimpleNamespace(**attrs)
        with np.testing.assert_raises(AttributeError):
            model.calculate_orf_real_space(damping_matrix=np.eye(3), correlation_method="full")
        assert vars(model.magstruc).keys() == attrs.keys()
        if attrs:
            assert model.magstruc.dampingMat is attrs["dampingMat"]


def test_correlation_result_owns_fields_and_temperatures():
    model = MagInteractions(lat_vecs=4.0 * np.eye(3), basis_vecs=np.zeros((1, 3)),
                            j_ij=[-3.], temperatures=[100.], r_max=5.)
    model.make_interaction_matrix()
    model.r_nn_vec = np.array([4., 0., 0.])
    model.g_nn = 2.
    model.occ_avg = 1.
    q = np.full(3, np.pi / 4)
    fields = np.array([1.])
    result = model.calculate_correlations(q, orfs=fields)
    fields[0] = 2.
    assert result.orfs[0] == 1.
    assert not np.shares_memory(result.temperatures, model.temperatures)
    assert result.damping_matrices.shape == (1, 3, 3)
    assert np.isfinite(result.lmops).all()
    with np.testing.assert_raises(ValueError):
        model.calculate_correlations(q, orfs=fields, orf_method="real")
