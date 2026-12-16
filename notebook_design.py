"""Temperature selection used in the exploratory sections of the material notebooks."""

from typing import Callable, Optional, Tuple
import warnings

import cvxpy as cp
import numpy as np
from scipy.optimize._numdiff import approx_derivative


def temperature_information(
    model: Callable, temperatures: np.ndarray, parameters: np.ndarray
) -> np.ndarray:
    """Return one unweighted Jacobian Gram matrix per temperature (K).

    For m temperatures and p parameters, the float array has shape (m, p, p).
    The model returns a vector of observables for an array of temperatures.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    parameters = np.asarray(parameters, dtype=float)
    for vector in (temperatures, parameters):
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("Temperatures and parameters must be nonempty finite vectors.")
    information = []
    for temperature in temperatures:

        def prediction(trial):
            return model(np.array([temperature]), trial)

        jac = np.atleast_2d(approx_derivative(prediction, parameters, method="3-point"))
        information.append(jac.T @ jac)
    return np.stack(information)


def design_weights(
    information: np.ndarray,
    target: np.ndarray,
    max_iters: int,
    initial: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, str]:
    """Minimize total nonnegative weight subject to the target information.

    information has shape (m, p, p) and target has shape (p, p). Return
    the m temperature weights, their sum, and the SCS solution status.
    """
    information = np.asarray(information, dtype=float)
    target = np.asarray(target, dtype=float)
    if information.ndim != 3 or information.shape[1:] != target.shape or not information.size:
        raise ValueError("The information matrices must match the target shape.")
    if target.ndim != 2 or target.shape[0] != target.shape[1]:
        raise ValueError("Expected a square information target.")
    if not np.isfinite(information).all() or not np.isfinite(target).all():
        raise ValueError("Information matrices must be finite.")
    symmetric = 0.5 * (information + information.transpose(0, 2, 1))
    target = 0.5 * (target + target.T)
    weights = cp.Variable(len(information), pos=True)
    if initial is not None:
        weights.value = initial
    weighted = cp.sum([weights[i] * matrix for i, matrix in enumerate(symmetric)])
    problem = cp.Problem(cp.Minimize(cp.sum(weights)), [weights >= 0, weighted - target >> 0])
    problem.solve(solver="SCS", eps=1e-10, max_iters=max_iters)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Temperature selection failed with status {problem.status}")
    if problem.status == "optimal_inaccurate":
        warnings.warn("SCS returned an inaccurate solution. Inspect the constraint residual.")
    print(f"Number of iterations: {problem.solver_stats.num_iters}")
    return weights.value, problem.value, problem.status
