The files in this repository are used in conjunction with diffpy.mpdf to analyze the exchange interactions of Zn0.5Mn0.5Te, MnTe, and NaMnO2 in real space.

## Running the notebooks

Launch Jupyter from the repository root in the `diffpy` conda environment and select **Python (diffpy)**. The three temperature-design workflows use CVXPY with SCS. To add the tested solver packages and register the kernel in an existing diffpy environment, run

```sh
conda activate diffpy
python -m pip install 'cvxpy==1.9.4' 'scs==3.4.0'
python -m ipykernel install --sys-prefix --name diffpy --display-name 'Python (diffpy)'
python -m jupyter lab
```

The migration used Python 3.11, NumPy 2.4.6, SciPy 1.17.1, diffpy.mpdf 1.1.0, diffpy.structure 3.3.1 and diffpy.srreal 1.4.0. See the [branch changelog](CHANGELOG.md) for API and numerical differences.
