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
    fields = model.calculate_orf_reciprocal_space()
    # Midpoints of all pairs of cube vertices give a 3 x 3 x 3 grid.
    assert model.q_vecs.shape == (27, 3)
    spectrum = -20 * np.cos(4 * model.q_vecs).sum(axis=1)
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
    values, vectors = model.calc_j_q([0., 0., 0.], return_eig_vecs=True)
    # At Gamma each site couples to its two neighbors on the other sublattice.
    matrix = np.kron(np.eye(2), np.diag([2., 4., 8.]))
    matrix += np.kron([[0., -6.], [-6., 0.]], np.eye(3))
    assert values.shape == (6, 1)
    assert vectors.shape == (6, 6, 1)
    u = vectors[:, :, 0].T
    np.testing.assert_allclose(u @ np.diag(values[:, 0]) @ u.T, matrix, atol=1e-13)
