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
