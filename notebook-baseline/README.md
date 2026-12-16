# Notebook results before the readability revision

The starting revision is `7adcd36763d47d2fd2ad45be1fc3e414479b67ac`. It preserves the complete original notebooks, their stored text and interactive plot outputs, and the input tables and structures. For example, `git show 7adcd36:MnTe_Interactions.ipynb > /tmp/original-MnTe.ipynb` retrieves the original MnTe analysis. The five PNG files in `figures/` are byte-for-byte copies of the existing notebook exports made before editing.

| Material | Exchange parameters from stored notebook outputs (K) | Other stored fit results |
| --- | --- | --- |
| Zn₀.₅Mn₀.₅Te | No output cells were saved. Table I gives −10.5(1.0), −1.0(1). | Two exported figures are archived here. |
| MnTe | −35.36020820, −1.85841199, −6.83342849 | Weighted cost 94.46589464. A separate historical solution recorded in Markdown has cost 119.83503485. |
| NaMnO₂ | −65.42464409, −23.91616634 | Effective squared spin length 2.41767252, weighted cost 28.19728845. |

The temperature-design cells have no stored results in the three original notebooks. The NaMnO₂ cost-surface cells also have no stored results.

## Reproducing the comparison

Each material's compressed NumPy archive contains numeric values captured by running the starting revision in cell order. Keys combine the zero-based cell index in that revision and the variable name. A value is recorded the first time it appears or when it changes. For example, the following retrieves the Zn₀.₅Mn₀.₅Te full-data and selected-temperature solutions separately.

```python
import numpy as np

with np.load("notebook-baseline/ZnMnTe.npz", allow_pickle=False) as baseline:
    print(baseline["cell17_result_x"], baseline["cell17_result_cost"])
    print(baseline["cell28_result_x"], baseline["cell28_result_cost"])
```

The comparison used a separate working directory and fresh IPython kernel for each baseline, and a fresh Jupyter kernel for each revised notebook, the tracked input files from the starting revision, and one BLAS/OpenMP thread. Both runs used Matplotlib’s inline backend. The PNG comparison also checks the files that were already on disk before any execution. The environment was Python 3.7.12 (`diffpy`), NumPy 1.21.6, SciPy 1.7.3, Matplotlib 3.5.3, diffpy.structure 3.0.1, CVXPY 1.2.1 and SCS 3.2.0. The installed diffpy.mpdf reports an empty version field and commit `5daa862ecd218e771c1559c8863888236884a348` in its package metadata. The original notebooks record the grids, least-squares methods, starting values and solver settings.

All three notebooks completed every cell. The before/after comparison required equal array shapes, identical finiteness masks and exact equality of the model outputs. This included the exchange spectra, reaction fields, correlation lengths, local moments, mPDF profiles, full and reduced fit parameters, residuals, Jacobians, temperature-design weights and costs. All five PNG exports matched the archived files byte for byte, including the three Figure 1 exports. The NaMnO₂ cost surface also matched at every grid point, with a minimum of 28.47415529.

| Material | Full fit cost | Temperatures selected by the design (K) | Reduced-fit exchange constants (K) |
| --- | ---: | --- | --- |
| Zn₀.₅Mn₀.₅Te | 95.03434761 | 28, 100 | −10.15493262, −1.07667314 |
| MnTe | 94.46589464 | 310, 425 | −35.95874581, −0.91645956, −7.05182356 |
| NaMnO₂ | 28.19728845 | 42, 74 | −65.48623382, −23.85717932 |

The NaMnO₂ temperature-design diagnostic now evaluates the constraint slack with the solved weights. Its minimum eigenvalue is approximately 3.2 × 10⁻¹¹, compared with −0.17483 when evaluated at the original zero weights. The optimized weights, selected temperatures, and reduced-data fit are identical. The main length fit retains the original 42 K and 44 K observations, although Section III C describes a 45 K lower limit.
