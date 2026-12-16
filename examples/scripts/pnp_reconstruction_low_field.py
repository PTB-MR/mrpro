# %% [markdown]
# # Plug-and-Play (PnP) Reconstruction of low-field MRI data

# %% [markdown]
# ## Image reconstruction
# Here, we use the Plug-and-Play (PnP) priors for model based reconstruction
# [[Venkatakrishnan, Bouman \& Wohlberg, IEEE GlobalSIP 2013](https://doi.org/10.1109/GlobalSIP.2013.6737048)].
#
# We consider a Low Field (LF) MR image reconstruction problem in which only the central region of k-space has been
# acquired. Consider the linear model
#
# $$y = Ax_{\mathrm{true}} + n,$$
#
# where $x_{\mathrm{true}}$ is the unknown high-resolution image, $y$ denotes the acquired single-coil 2D Cartesian
# k-space data, and $n$ represents measurement noise. In this example, $A=MF$, where $F$ is the Fourier transform on the
# target grid and $M$ restricts the result to the acquired central k-space region.
#
# The formulation of a regularized image reconstruction with the general regulariser $\beta s(v)$ is
#
# $ \min_{x}  \frac{1}{2}||Ax - y||_2^2 + \beta s(x) $
#
# which can be rewritten using variable splitting to
#
# $ \min_{x, v}  \frac{1}{2}||Ax - y||_2^2 + \beta s(v) \quad $ such that $ \quad x= v$.
#
# The augmented Lagrangian is then
#
# $ \mathcal{F}(x,v,u) = \frac{1}{2}||Ax - y||_2^2 +  \beta s(v) + \frac{\lambda}{2}||x-v+u||_2^2 -
#  \frac{\lambda}{2}||u||_2^2 \quad \quad \quad (1)$
#
# for the variables $x$ and $v$ and the scaled dual variable $u$. An ADMM algorithm can then be used to minimize the
# augmented Lagrangian in three steps
# three steps:
#
# $x_{k+1} = \arg\min_x  \frac{1}{2}||Ax - y||_2^2 + \frac{\lambda}{2}||x-v_k+u_k||_2^2 \quad \quad \quad (2a)$
#
# $v_{k+1} = \arg\min_v \beta s(v) + \frac{\lambda}{2}||x_{k+1}-v+u_k||_2^2  \quad \quad \quad (2b)$
#
# $u_{k+1} = u_k + (x_{k+1} - v_{k+1}).  \quad \quad \quad (2c)$
#
# The denoising step in (2b) therefore reads:
# $v_{k+1} = H(x_{k+1} + u_k).$
# In PnP methods, the idea is to identify the step in (2b) as a Gaussian denoising problem of the quantity $x+u$
# regularized by the functional $\beta s$. One then replaces the proximal step $\mathrm{prox}_{\beta s}(x_{k+1}+u_k)$
# with the application of an arbitrary denoiser $H(x_{k+1}+u_k)$. By doing so, one can circumvent explicitly specifying
# the regularizational functional $s$. Therefore, PnP methods are a form of implicit regularization.
#
#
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
# Given a noisy image $x_{\mathrm{noisy}}$, first we split off a smooth low-pass part
#
# $ x_{\mathrm{low}} = \arg\min_x \frac{1}{2}\|x - x_{\mathrm{noisy}}\|_2^2 + \frac{\gamma}{2}\|\nabla x\|_2^2,
# \quad \quad \quad (3)$
#
# then find a sparse code for the remaining high-pass part with FISTA
#
# $ s^\ast = \arg\min_s \frac{1}{2}\|Ds - (x_{\mathrm{noisy}} - x_{\mathrm{low}})\|_2^2 + \alpha\|s\|_1,
# \quad \quad \quad (4)$
#
# and return $x^\ast = D s^\ast + x_{\mathrm{low}}$.

# %% [markdown]
# ## Load data
# We use data acquired at a 50 mT low-field MR scanner (Leiden University Medical Center).

# %% tags=["hide-cell"]  mystnb={"code_prompt_show": "Show download details"}
# Download raw data from Zenodo
import tempfile
from pathlib import Path

import mrpro
import zenodo_get

tmp = tempfile.TemporaryDirectory()
data_folder = Path(tmp.name)
zenodo_get.download(record='15348115', retry_attempts=5, output_dir=data_folder, file_glob=('t2_data_2d.mrd',))
kdata = mrpro.data.KData.from_file(data_folder / 't2_data_2d.mrd', mrpro.data.traj_calculators.KTrajectoryCartesian())

# To increase the reconstructed resolution we adapt the encoding matrix and recon matrix size by a factor 2.
kdata.header.encoding_matrix.x = 240
kdata.header.encoding_matrix.y = 200
kdata.header.recon_matrix.x = 240
kdata.header.recon_matrix.y = 200

# %% [markdown]
# ### Comparison reconstructions
# Before running the PnP reconstruction, we first run a direct (adjoint) reconstruction
# using `~mrpro.algorithms.reconstruction.DirectReconstruction` (see <project:direct_reconstruction.ipynb>)
#

# %%
recon = mrpro.algorithms.reconstruction.DirectReconstruction(kdata)
img_direct = recon(kdata)

# %% [markdown]
# ## Set up the convolutional synthesis dictionary operator
# As filters for the convolutional synthesis operator $D$, we use a 2D DCT basis with a kernel size of 9x9. The first
# DCT filter is constant (it only represents the mean value), so we remove it. The remaining 80 filters are all
# zero-mean, i.e. they describe local image structure and texture.

# %%
# create DCT filters
kernel = mrpro.utils.filters.dct_filters(kernel_size=(9, 9))
# Remove the first constant filter
kernel = kernel[1:]

conv_synthesis_op = mrpro.operators.ConvSynthesisDictionaryOp(kernel, pad_mode='circular')

# %% [markdown]
# ## Set up the denoising algorithm using the convolutional synthesis dictionary operator
# There are two parameters to tune:
# - `low_pass_parameter` ($\gamma$ in Eq. (3)): the larger it is, the smoother the low-pass part and the more image
# content is left for the dictionary to represent.
# - `regularization_weight` ($\alpha$ in Eq. (4)): the larger it is, the sparser the coefficient maps and thus the
#   stronger the denoising. Note that a too large $\alpha>0$ will push the coefficients to be exactly zero, so that the
# denoising effect is purely coming from the image smoothing performed in Eg. (3).

# %%
import torch

low_pass_parameter = 4.0
regularization_weight = 0.1


def csd_denoiser(image: torch.Tensor) -> torch.Tensor:
    """Apply the convolutional synthesis dictionary denoiser."""
    return mrpro.algorithms.denoiser.conv_synthesis_dictionary_denoising(
        image,
        kernel=kernel,
        low_pass_parameter=low_pass_parameter,
        regularization_weight=regularization_weight,
        max_iterations_pgd=64,
    )


# %% [markdown]
# ## Image-based denoising with the dictionary denoiser
# First, we only apply the convolutional synthesis-based denoising algorithm to the adjoint image. This method reduces
# the noise but yields an image that possibly lacks data consistence, which we will address by employing the denoiser
# in the PnP algorithm.

# %%
img_csd_denoised = csd_denoiser(img_direct.data)


# %% [markdown]
# ## Plug-and-Play (PnP) reconstruction with the dictionary denoiser
# Now, we run the PnP for a maximal number of 64 iterations, which will denote the number of times Eqs (2a), (2b) and
# (2c) are run. We need to set a regularization strength $\lambda>0$ for the PnP algorithm, which we choose to be
# $\lambda=0.4$.  Eq (2a) is internally solved with a conjugate gradient method, Eq (2b) is replaced by the
# convolutional synthesis denoiser described above and Eq (2c) is simple arithmetic.
# %%
pnp_recon_csd = mrpro.algorithms.reconstruction.PlugAndPlayPriorsReconstruction(
    kdata=kdata, denoiser=csd_denoiser, admm_regularization_strength=0.4, max_iterations=64
)
img_pnp_csd = pnp_recon_csd(kdata)

# %% [markdown]
# ## Compare the results
# If we compare the direct reconstruction, the denoised image and the PnP reconstruction, we can see that the PnP
# reconstruction yields a sharper image than the denoised image, while still being consistent with the acquired data.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show plotting details"}
import matplotlib.pyplot as plt
import numpy as np


def show_images(*images: torch.Tensor, titles: list[str] | None = None) -> None:
    """Plot images."""
    n_images = len(images)
    _, axes = plt.subplots(1, n_images, squeeze=False, figsize=(n_images * 3, 3))
    for i in range(n_images):
        axes[0][i].imshow(np.rot90(images[i].numpy(), -1), cmap='gray', vmin=0, vmax=0.12)
        axes[0][i].axis('off')
        if titles:
            axes[0][i].set_title(titles[i])
    plt.show()


# %%
show_images(
    img_direct.rss().squeeze(),
    img_csd_denoised.abs().squeeze(),
    img_pnp_csd.rss().squeeze(),
    titles=['Direct', 'Denoising', 'PnP Reconstruction'],
)

# %% [markdown]
# ## Next steps
# Here we used a convolutional synthesis dictionary denoiser, but any denoiser can be used in the PnP framework.
# Try using your favorite state-of-the-art off-the shelf Gaussian denoiser, e.g. some convolutional neural network
# (CNN) trained on low-field MR images.
