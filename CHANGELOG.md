# Changes since master

Baseline commit `4fe4019`.

## Exchange and reaction fields

- Fourier sums reuse nonzero lattice translations. Anisotropic exchange uses site-major, component-minor matrix ordering.
- `exchange_matrix(q)` returns complex Fourier matrices in K. `exchange_spectrum(q, eigenvectors=True)` returns ascending energies of shape (q, mode) and complex eigenvector columns of shape (q, component, mode). Both accept finite Cartesian vectors in Å⁻¹. These replace `calc_j_q` and its transposed return arrays and mutable spectrum attributes.
- `brillouin_zone_spectrum()` exposes the equal-weight vertex-average sampling used by the reciprocal ORF. Pass this spectrum to `calculate_orf_reciprocal_space` to reuse it. The sum-rule normalization, sampling defaults and bounded least-squares solver carry over from master.
- `calculate_correlations(q, orf_method="real")` returns temperatures, fields, Cartesian damping matrices and local moments. Use `orf_method="reciprocal"` for the sum rule or pass `orfs=fields` for a specified field. This replaces `calculate_correlation_parameters` and its two ORF switches. Real-space results include the signed self-consistency residual per temperature in K, so a constrained least-squares solution at a bound can be identified.
- Real-space calculations restore the diffpy structure's original damping attribute after exceptions. Regression tests cover the cubic sum rule, anisotropic site ordering, complex Fourier phases, invalid q shapes and damping restoration.

## Notebooks

- The MnTe, ZnMnTe and NaMnO₂ workflows use the current diffpy environment, with explicit spectrum and correlation results. The MnO interactions workflow uses the same API. The separate MnO mPDF fit and its temperature scans are also tracked.
- Figure generation, fit inputs, temperature selection and the optional NaMnO₂ cost-surface cells remain available. The migration verification omits the optional cost surface.

### Environment comparison

The reciprocal fields at the original input parameters reproduced for all four materials. ZnMnTe's full fit reproduced at (−10.48216, −1.03939) K. MnO's coordination-shell fit also reproduced. Using the original fit settings in current diffpy gave MnTe (−39.83651, 3.36375, −3.77887) K at cost 77.76939, versus legacy cost 94.46589. Running the master module in current diffpy independently reproduced the newer fit. NaMnO₂'s full-fit cost changed from 28.19729 to 28.17536, with exchanges (−65.21352, −23.88754) K. The selected temperature pairs reproduced for all three design notebooks.
