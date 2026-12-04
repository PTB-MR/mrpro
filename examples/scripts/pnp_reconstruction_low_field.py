# %% [markdown]
# # Plug-and-Play (PnP) Reconstruction of low-field MRI data

# %% [markdown]
# ### Image reconstruction
# Here, we use the Plug-and-Play (PnP) priors for model based reconstruction
# [[Venkatakrishnan, Bouman \& Wohlberg, IEEE GlobalSIP 2013](https://doi.org/10.1109/GlobalSIP.2013.6737048)].
#
# Let $y$ denote the k-space data of the image $x_{\mathrm{true}}$ sampled with an acquisition model $A$
# (Fourier transform, coil sensitivity maps, ...), i.e the forward problem is given as
#
# $ y = Ax_{\mathrm{true}} + n, $
#
# where $n$ describes complex Gaussian noise.
#
# The formulation of a regularized image reconstruction with the general regulariser $\beta s(v)$ is
#
# $ min_{x}  \frac{1}{2}||Ax - y||_2^2 + \beta s(x) $
#
# which can be rewritten using variable splitting to
#
# $ min_{x, v}  \frac{1}{2}||Ax - y||_2^2 + \beta s(v) \quad $ such that $ \quad x= v$.
#
# The augmented Lagrangian is then
#
# $ \mathcal{F}(x,v,u) = \frac{1}{2}||Ax - y||_2^2 +  \beta s(v) + \frac{\lambda}{2}||x-v+u||_2^2 -
#  \frac{\lambda}{2}||u||_2^2 \quad \quad \quad (1)$
#
# for the variables $x$ and $v$ and the scaled dual variable $u$. An ADMM algorithm can then be used to solve this in three
# steps:
#
# $x_{k+1} = \argmin_x  \frac{1}{2}||Ax - y||_2^2 + \frac{\lambda}{2}||x-v+u||_2^2 \quad \quad \quad (2a)$
#
# $v_{k+1} = \argmin_v \beta s(v) + \frac{\lambda}{2}||x-v+u||_2^2  \quad \quad \quad (2b)$
#
# $u_{k+1} = u_k + (x_{k+1} - v_{k+1})  \quad \quad \quad (2c)$
#
# Here we replace the proximal step of the regulariser in (2b) with an arbitrary denoiser $H$:
#
# $v_{k+1} = H(x_{k+1} + u_k)$
#
# The denoiser only has to be a function that maps an image tensor to a tensor of the same shape. In this example, we
# use a convolutional synthesis dictionary denoiser.
#
# For filters $d_1, \ldots, d_K$ and coefficient maps $s = [s_1, \ldots, s_K]$ the synthesis operator is
#
# $ D s = \sum_{k=1}^K d_k \ast s_k. $
#
# Each coefficient map $s_k$ is convolved with its own filter and the results are summed to form an image. If the
# coefficient maps are *sparse*, the image is a sparse combination of shifted filters. The adjoint $D^H$ correlates an
# image with every filter and therefore maps an image to $K$ coefficient maps.
#
# Given a noisy image $y$, first we split off a smooth low-pass part
#
# $ x_{\mathrm{low}} = \arg\min_x \frac{1}{2}\|x - y\|_2^2 + \frac{\beta}{2}\|\nabla x\|_2^2, \quad \quad \quad (3)$
#
# then find a sparse code for the remaining high-pass part with FISTA
#
# $ s^\ast = \arg\min_s \frac{1}{2}\|Ds - (y - x_{\mathrm{low}})\|_2^2 + \lambda\|s\|_1, \quad \quad \quad (4)$
#
# and return $x^\ast = D s^\ast + x_{\mathrm{low}}$.

# %% [markdown]
# ## Load data
# We use the same 50 mT low-field data (Leiden University Medical Center) as in the PnP low-field example.

# %% tags=["hide-cell"]  mystnb={"code_prompt_show": "Show download details"}
# Download raw data from Zenodo
import os
import tempfile
import zipfile
from pathlib import Path

import zenodo_get

tmp = tempfile.TemporaryDirectory()  # RAII, automatically cleaned up
data_folder = Path(tmp.name)
zenodo_get.download(
    record='19661402',
    retry_attempts=5,
    output_dir=data_folder,
    file_glob=('LLR.zip',),
    access_token=os.environ.get('ZENODO_TOKEN'),
)
with zipfile.ZipFile(data_folder / Path('LLR.zip'), 'r') as zip_ref:
    zip_ref.extractall(data_folder)

# %%
from pathlib import Path

data_folder = Path('/Users/kolbit01/Downloads/Nature Format v4/noise_corr_off/poisson_disk/vol_9003/')

# %%
import mrpro

kdata = mrpro.data.KData.from_file(
    data_folder / 'IR_T1w_TSE_underS_R1p7.h5', mrpro.data.traj_calculators.KTrajectoryCartesian()
)

# %% [markdown]
# ### Comparison reconstructions
# Before running the TV-minimization reconstruction, we first run a direct (adjoint) reconstruction
# using `~mrpro.algorithms.reconstruction.DirectReconstruction` (see <project:direct_reconstruction.ipynb>)
# of both the 24 spokes and 402 spokes data to have a reference for comparison.

# %%
recon = mrpro.algorithms.reconstruction.DirectReconstruction(kdata)
img_direct = recon(kdata)

# %% [markdown]
# ## The convolutional synthesis dictionary operator
# We first look at the operator on its own. As filters we use a 2D DCT basis with a kernel size of 9x9. The first DCT
# filter is constant (it only represents the mean value), so we remove it. The remaining 80 filters are all
# zero-mean, i.e. they describe *local image structure and texture*.

# %%
# create DCT filters and remove the first constant filter
import mrpro

kernel = mrpro.utils.filters.dct_filters(kernel_size=(9, 9))[1:]  # results in (80, 9, 9) filters
print(f'Kernel shape: {tuple(kernel.shape)}')

# plot the first 16 filters
fig, axes = plt.subplots(4, 4, figsize=(5, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(kernel[i], cmap='gray')
    ax.axis('off')
fig.suptitle('First 16 (non-constant) DCT filters')
plt.show()

# %% [markdown]
# The operator maps coefficient maps of shape `(n_filters, *batch, *spatial)` to an image of shape `(*batch, *spatial)`.
# The number of spatial dimensions is given by the number of dimensions of a single filter, here two (y, x). We use
# `pad_mode='circular'`, which is also what the denoiser uses internally.

# %%
conv_synthesis_op = mrpro.operators.ConvSynthesisDictionaryOp(kernel, pad_mode='circular')

n_filters = kernel.shape[0]
ncoils, nz, ny, nx = 1, 1, 160, 160

sparse_coefficient_maps = torch.rand(n_filters, ncoils, nz, ny, nx, dtype=torch.complex64)

(image,) = conv_synthesis_op(sparse_coefficient_maps)
print(f'Coefficient maps: {tuple(sparse_coefficient_maps.shape)} -> image: {tuple(image.shape)}')


# %% [markdown]
# ## Image-based denoising with the convolutional synthesis dictionary
# `conv_synthesis_dictionary_denoising` can be applied directly to an `IData` (or a plain `torch.Tensor`).
# The 2D kernel is applied to the last two dimensions (y, x) of the image, all other dimensions (here including the
# slice dimension z) are treated as batch dimensions.
#
# There are two parameters to tune:
# - `low_pass_parameter` ($\beta$): the larger it is, the smoother the low-pass part and the more image content
#   is left for the dictionary to represent.
# - `regularization_weight` ($\lambda$): the larger it is, the sparser the coefficient maps and thus the
#   stronger the denoising.
#
# The values below are starting points and depend on the scaling of your image, so you will likely want to tune them.

# %% This is beta in (3) and lambda in (4)
low_pass_parameter = 5.0
regularization_weight = 0.02

img_csd_denoised = mrpro.algorithms.denoiser.conv_synthesis_dictionary_denoising(
    img_direct,
    kernel=kernel,
    low_pass_parameter=low_pass_parameter,
    regularization_weight=regularization_weight,
    max_iterations_pgd=64,
)

# %% [markdown]
# ## Plug-and-Play (PnP) reconstruction with the dictionary denoiser
# The `PlugAndPlayPriorsReconstruction` expects the denoiser as a callable that maps an image **tensor** to a tensor of
# the same shape. We therefore wrap `conv_synthesis_dictionary_denoising` in a small function that fixes the kernel and
# the hyperparameters. Passing a `torch.Tensor` returns a `torch.Tensor`.


# %%
def csd_denoiser(image: torch.Tensor) -> torch.Tensor:
    """Convolutional synthesis dictionary denoiser used as the prior in the PnP reconstruction."""
    return mrpro.algorithms.denoiser.conv_synthesis_dictionary_denoising(
        image,
        kernel=kernel,
        low_pass_parameter=low_pass_parameter,
        regularization_weight=regularization_weight,
        max_iterations_pgd=12,  # fewer FISTA iterations per ADMM step to keep the runtime moderate
    )


pnp_recon_csd = mrpro.algorithms.reconstruction.PlugAndPlayPriorsReconstruction(
    kdata=kdata,
    denoiser=csd_denoiser,
    admm_regularization_strength=0.02,
    max_iterations=6,
    max_iterations_cg=10,
    tolerance=1e-6,
    tolerance_cg=1e-6,
)
img_pnp_csd = pnp_recon_csd(kdata)


# %% [markdown]
# ## Compare the results

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show plotting details"}
import matplotlib.pyplot as plt
import torch


def show_images(*images: torch.Tensor, titles: list[str] | None = None) -> None:
    """Plot images."""
    n_images = len(images)
    _, axes = plt.subplots(1, n_images, squeeze=False, figsize=(n_images * 3, 3))
    for i in range(n_images):
        axes[0][i].imshow(images[i], cmap='gray')
        axes[0][i].axis('off')
        if titles:
            axes[0][i].set_title(titles[i])
    plt.show()


# %%
slice_pos = 2 * img_direct.shape[-3] // 3
show_images(
    img_direct.rss().squeeze()[slice_pos],
    img_csd_denoised.rss().squeeze()[slice_pos],
    img_pnp_csd.rss().squeeze()[slice_pos],
    titles=[
        'Direct',
        'CSD denoising',
        'PnP Reconstruction (CSD)',
    ],
)
