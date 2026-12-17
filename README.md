<h1 align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PTB-MR/mrpro/refs/heads/main/docs/source/_static/logo_white.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/PTB-MR/mrpro/refs/heads/main/docs/source/_static/logo.svg">
  <img src="https://raw.githubusercontent.com/PTB-MR/mrpro/refs/heads/main/docs/source/_static/logo.svg" alt="MRpro logo" width="50%">
</picture>

</h1><br>

[![Python](https://img.shields.io/badge/python-3.10%20--%203.14-blue)](https://pypi.org/project/mrpro/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Coverage Bagde](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/ckolbPTB/48e334a10caf60e6708d7c712e56d241/raw/coverage.json)](https://github.com/PTB-MR/mrpro/actions?query=workflow%3A%22%22Report+PyTest%22%22)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14509598.svg)](https://doi.org/10.5281/zenodo.14509598)
[![Paper](https://img.shields.io/badge/Paper-NMR%20in%20Biomedicine-red)](https://doi.org/10.1002/nbm.70405)
[![FAIR checklist badge](https://fairsoftwarechecklist.net/badge.svg)](https://fairsoftwarechecklist.net/v0.2?f=31&a=32113&i=21322&r=133)

MR image reconstruction and processing package specifically developed for PyTorch.

- **Source code:** <https://github.com/PTB-MR/mrpro>
- **Documentation:** <https://ptb-mr.github.io/mrpro/>
- **Bug reports:** <https://github.com/PTB-MR/mrpro/issues>
- **Try it out:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PTB-MR/mrpro)

## Awards

- 2024 ISMRM QMRI Study Group Challenge, 2nd prize for Relaxometry ([T2*](https://github.com/PTB-MR/mrpro/blob/8d2133c4a7ce63ac490798c4eb5a70cc1c543646/examples/qmri_sg_challenge_2024_t2_star.ipynb) and [T1](https://github.com/PTB-MR/mrpro/blob/8d2133c4a7ce63ac490798c4eb5a70cc1c543646/examples/qmri_sg_challenge_2024_t1.ipynb))

## Main features

- **ISMRMRD support** MRpro supports [ismrmrd-format](https://ismrmrd.readthedocs.io/en/latest/) for MR raw data.
- **PyTorch** All data containers utilize PyTorch tensors to ensure easy integration in PyTorch-based network schemes.
- **Cartesian and non-Cartesian trajectories** MRpro can reconstruct data obtained with Cartesian and non-Cartesian (e.g. radial, spiral...) sapling schemes. MRpro automatically detects if FFT or nuFFT is required to reconstruct the k-space data.
- **Pulseq support** If the data acquisition was carried out using a [pulseq-based](http://pulseq.github.io/) sequence, the seq-file can be provided to MRpro and the used trajectory is automatically calculated.
- **Signal models** A range of different MR signal models are implemented (e.g. T1 recovery, WASABI).
- **Regularized image reconstruction** Regularized image reconstruction algorithms including Wavelet-based compressed sensing or total variation regularized image reconstruction are available.

## Examples

In the following, we show some code snippets to highlight the use of MRpro. Each code snippet only shows the main steps. A complete working notebook can be found in the provided link.

### Simple reconstruction

Read the data and trajectory and reconstruct an image by applying a density compensation function and then the adjoint of the Fourier operator and the adjoint of the coil sensitivity operator.

```python
# Read the trajectory from the ISMRMRD file
trajectory = mrpro.data.traj_calculators.KTrajectoryIsmrmrd()
# Load in the Data from the ISMRMRD file
kdata = mrpro.data.KData.from_file(data_file.name, trajectory)
# Perform the reconstruction
reconstruction = mrpro.algorithms.reconstruction.DirectReconstruction(kdata)
img = reconstruction(kdata)
```

Full example: <https://github.com/PTB-MR/mrpro/blob/main/examples/scripts/direct_reconstruction.py>

### Estimate quantitative parameters

Quantitative parameter maps can be obtained by creating a functional to be minimized and calling a non-linear solver such as ADAM.

```python
# Define signal model
model = MagnitudeOp() @ InversionRecovery(ti=idata_multi_ti.header.ti)
# Define loss function and combine with signal model
mse = MSE(idata_multi_ti.data.abs())
functional = mse @ model
[...]
# Run optimization
params_result = adam(functional, [m0_start, t1_start], n_iterations=n_iterations, learning_rate=learning_rate)
```

Full example: <https://github.com/PTB-MR/mrpro/blob/main/examples/scripts/qmri_sg_challenge_2024_t1.py>

### Pulseq support

The trajectory can be calculated directly from a provided pulseq-file.

```python
# Read raw data and calculate trajectory using KTrajectoryPulseq
kdata = KData.from_file(data_file.name, KTrajectoryPulseq(seq_path=seq_file.name))
```

Full example: <https://github.com/PTB-MR/mrpro/blob/main/examples/scripts/comparison_trajectory_calculators.py>

### If you find MRpro useful, please consider citing our work

F. F. Zimmermann\*, P. Schuenke\*, C. S. Aigner, B. A. Bernhardt, M. Guastini, J. Hammacher, H. Herthum, N. Jaitner, A. Kofler, L. Lunin, S. Martin, C. Redshaw Kranich, J. Schattenfroh, D. Schote, Y. Wu, and C. Kolbitsch, **"MRpro: open framework for model-based, learned, and quantitative MR imaging — application to low-field MRI"**, *NMR in Biomedicine*, 2026 (\*equal contribution). [![DOI](https://img.shields.io/badge/DOI-10.1002%2Fnbm.70405-blue)](https://doi.org/10.1002/nbm.70405) [![BibTeX](https://img.shields.io/badge/BibTeX-lightgrey)](https://raw.githubusercontent.com/PTB-MR/mrpro/main/mrpro.bib)

### Publications using MRpro

- S. Martin, J. Schattenfroh, P. Schuenke, F. F. Zimmermann, I. Sack, C. Kolbitsch, and A. Kofler, **"Physics-informed deep learning for shear wave speed estimation in MR elastography"**, *IEEE Transactions on Biomedical Engineering*, 2026. [![DOI](https://img.shields.io/badge/DOI-10.1109%2FTBME.2026.3666306-blue)](https://doi.org/10.1109/TBME.2026.3666306) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/Stef-Martin/E2E-MRE/tree/main)

- M. Guastini, J. Schulz-Menger, T. Schaeffter, S. Hufnagel, A. Kofler, and C. Kolbitsch, **"Zero-shot unsupervised motion estimation for motion-corrected cardiac T1 mapping"**, *IEEE Transactions on Biomedical Engineering*, 2026. [![DOI](https://img.shields.io/badge/DOI-10.1109%2FTBME.2025.3624279-blue)](https://doi.org/10.1109/TBME.2025.3624279)

- F. F. Zimmermann, **"Augment to augment: diverse augmentations enable competitive ultra-low-field MRI enhancement"**, *Enhancing Ultra-Low-Field MRI with Paired High-Field MRI Comparisons for Brain Imaging (ULF-EnC 2025)*, 2026. [![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--23344--8__4-blue)](https://doi.org/10.1007/978-3-032-23344-8_4)

- P. Schuenke, C. Redshaw Kranich, M. Lutz, J. Schattenfroh, M. Anders, P. Reisdorf, J. Schulz-Menger, I. Sack, J. Hamilton, N. Seiberlich, and C. Kolbitsch, **"Open-source cardiac magnetic resonance fingerprinting"**, *Magnetic Resonance Materials in Physics, Biology and Medicine*, 2025. [![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs10334--025--01269--9-blue)](https://doi.org/10.1007/s10334-025-01269-9) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/PTB-MR/cMRF)

- A. Kofler, L. Calatroni, C. Kolbitsch, and K. Papafitsoros, **"Learning spatially adaptive $\ell_{1}$-norms weights for convolutional synthesis regularization"**, *2025 33rd European Signal Processing Conference (EUSIPCO)*, 2025. [![DOI](https://img.shields.io/badge/DOI-10.23919%2FEUSIPCO63237.2025.11226665-blue)](https://doi.org/10.23919/EUSIPCO63237.2025.11226665) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/koflera/LearningL1NormsWeights4Synthesis)

- T. T. Vu, A. Kofler, and K. Papafitsoros, **"Deep unrolling for learning optimal spatially varying regularisation parameters for total generalised variation"**, *International Conference on Scale Space and Variational Methods in Computer Vision (SSVM)*, 2025. [![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--031--92366--1__22-blue)](https://doi.org/10.1007/978-3-031-92366-1_22) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/trung-vt/LearningRegularizationParametersForTGV) <!-- # noqa: typos -->

- J. Hammacher, C. Kolbitsch, and P. Schuenke, **"Pure steady-state CEST"**, *Magnetic Resonance Imaging*, 2025. [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.mri.2025.110506-blue)](https://doi.org/10.1016/j.mri.2025.110506)

- J. I. Tamir, M. Blumenthal, J. Wang, T. Oved, E. Shimron, and M. Zaiss, **"MRI acquisition and reconstruction cookbook: recipes for reproducibility, served with real-world flavour"**, *Magnetic Resonance Materials in Physics, Biology and Medicine*, 2025. [![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs10334--025--01236--4-blue)](https://doi.org/10.1007/s10334-025-01236-4) <!-- # noqa: typos -->


## Contributing

We are looking forward to your contributions via "fork and pull requests". If you would like to fix a bug or add a new feature:

1. Create your own copy of MRpro (i.e. create a fork via GitHub)
2. Clone your forked copy of the MRpro repository
3. Create/select a python environment (e.g. ``` conda create -n mrpro python=3.12 ```)
4. Install MRpro in editable mode with developer dependencies: ``` pip install -e ".[dev]" ```
5. Setup pre-commit hook: ``` pre-commit install ```
6. Create a new branch
7. Implement your changes to MRpro
8. Commit and push them to GitHub
9. Open a pull request via GitHub

You can find more information on "fork and pull requests" on the [GitHub documentation](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project)

Please also look at our [contributor guide](https://ptb-mr.github.io/mrpro/contributor_guide.html) for more information on the repository structure, naming conventions, and other useful information.

> [!NOTE]  
> There are a few things which cannot be modified as "fork and pull requests" such as modifications of the docker images. If you think something needs to be changed there, please open up an issue first.

## Acknowledgments
This work was supported by project 22HLT02 A4IM, which has received funding from the European Partnership on Metrology, co-financed from the European Union’s Horizon Europe Research and Innovation Programme and by the Participating States; and by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – Project number: 372486779 – SFB 1340, subproject C03.
