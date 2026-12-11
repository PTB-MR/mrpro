# %% [markdown]
# # Dictionary learning-based MRI reconstruction
#
# In this example, we demonstrate how Dictionary Learning-based image reconstruction can be implemented.
#
# We consider a Low Field (LF) MR image reconstruction problem in which only the central region of k-space has been
# acquired. Consider the linear model
#
# $$y = Ax_{\mathrm{true}} + n,$$
#
# where $x_{\mathrm{true}}$ is the unknown high-resolution image, $y$ denotes the acquired single-coil 2D Cartesian
# k-space data, and $n$ represents measurement noise. In this example, $A=MF$, where $F$ is the Fourier transform on the
#  target grid and $M$ restricts the result to the acquired central k-space region.
#
# The adjoint reconstruction $A^Hy$ corresponds to zero-filling the unmeasured Fourier coefficients before applying the
# inverse Fourier transform. Although it is defined on the desired high-resolution grid, it does not recover the missing
# high-frequency information. We therefore introduce a learned prior.

# %% [markdown]
# ## Dictionary learning-based reconstruction
#
# Dictionary Learning-based reconstruction can be formulated by the following optimization problem
#
# $$\min_{x,D,\{\gamma\}_j}  \frac{1}{2}\|Ax-y\|_2^2 + \frac{\lambda}{2}\sum_j \|R_jx - D\gamma_j\|_2^2 +
# \alpha\sum_j\|\gamma_j\|_1 \quad \text{s.t.} \quad \forall k:  \|d_k\|_2=1, \quad (1)  $$
#
# whose solution can be approached by alternating minimization over the three variables $x$, $D$, and ${\{\gamma\}_j}$.
# The first term enforces consistency with the acquired measurements, the second term enforces that the patches of the
# image can be well approximated by the dictionary, and the third term enforces sparsity of the patch representations.
# The unit-norm constraint on the dictionary atoms removes the scaling ambiguity between dictionary atoms and their
# coefficients.
# Note that one can also enforce sparsity of the coefficients by constraining the number of nonzero entries in each
# coefficient vector, i.e., $ \|\gamma_j\|_0 \leq S$ instead of using the $\ell_1$-norm penalty, see e.g.
# [[Ravishankar \\& Bresler, IEEE TMI 2010](https://doi.org/10.1109/TMI.2010.2090538)].

# The corresponding sub-problems to (1) are
#
# $$\min_{D, \{\gamma\}_j} \frac{1}{2}\sum_j \|R_jx - D\gamma_j\|_2^2 + \frac{\alpha}{\lambda}\sum_j\|\gamma_j\|_1,
# \quad \text{s.t. } \quad \forall k:  \|d_k\|_2=1, \qquad (2)$$
# $$\min_{x} \frac{1}{2}\|Ax-y\|_2^2 + \frac{\lambda}{2}\sum_j\|R_jx - D\gamma_j\|_2^2. \qquad (3)$$
#
# which can be solved by alternating minimization, i.e. by keeping one variable fixed and updating the other. Problem
# (2) is the Dictionary Learning problem, while (3) is the regularized image reconstruction problem.
#
# Note that
# problem (2) is itself solved by alternating minimization, i.e. by alternating a projected gradient descent to update
# the dictionary $D$ and a proximal gradient descent to update the sparse codes $\{\gamma_j\}_j$. Problem (3) is
# solved by a conjugate gradient method to increase data consistency of the intermediate image estimates.

# We apply the algorithm to reconstruct a low-resolution T2-weighted image of a human brain acquired at 0.50T with an
# OSI$^2$ ONE scanner (Leiden University Medical Center).
#
# If a GPU is available, the script will run on it to speed up the computations. Otherwise, it will run on the CPU.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show download and dataset details"}
import tempfile
from pathlib import Path

import zenodo_get

tmp = tempfile.TemporaryDirectory()
data_folder = Path(tmp.name)
zenodo_get.download(record='15348115', retry_attempts=5, output_dir=data_folder, file_glob=('t2_data_2d.mrd',))

# %%
import mrpro
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

kdata = mrpro.data.KData.from_file(
    data_folder / 't2_data_2d.mrd', mrpro.data.traj_calculators.KTrajectoryCartesian()
).to(device)

# %% [markdown]
# ## Initial reconstruction and target resolution
#
# First, we reconstruct the image at the acquired resolution using
# `~mrpro.algorithms.reconstruction.DirectReconstruction` (see <project:direct_reconstruction.ipynb>).

# %%
direct_reconstruction_low_res = mrpro.algorithms.reconstruction.DirectReconstruction(kdata).to(device)
low_resolution = direct_reconstruction_low_res(kdata)

# %% [markdown]
# We then double the matrix size in both spatial directions while retaining the original Cartesian sampling coordinates.
# We normalize both the image and the measurements by the same factor to make the regularization parameters easier to
# interpret.
# `~mrpro.operators.FourierOp` now maps the larger image to the acquired k-space grid; its adjoint provides our
# initial estimate.

# %%
# To increase the reconstructed resolution we adapt the encoding matrix and recon matrix size by a factor 2.
kdata.header.encoding_matrix.x = 240
kdata.header.encoding_matrix.y = 200
kdata.header.recon_matrix.x = 240
kdata.header.recon_matrix.y = 200

direct_reconstruction_high_res = mrpro.algorithms.reconstruction.DirectReconstruction(kdata).to(device)
adjoint_image_recon = direct_reconstruction_high_res(kdata)
scale = adjoint_image_recon.data.abs().max().clamp_min(1e-12)
kdata.data = kdata.data / scale
adjoint_image_recon.data = adjoint_image_recon.data / scale
adjoint_image = adjoint_image_recon.data

fourier_op = direct_reconstruction_high_res.fourier_op

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show image plotting details"}

import math

import matplotlib.pyplot as plt
import torch


def show_images(*images: torch.Tensor, titles: list[str], vmax: float, cmap: str = 'gray') -> None:
    """Display magnitude images using a common intensity scale."""
    fig, axes = plt.subplots(1, len(images), squeeze=False, figsize=(4 * len(images), 4))
    for ax, image, title in zip(axes.flat, images, titles, strict=True):
        ax.imshow(image.detach().cpu().abs().squeeze().rot90(-1), cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.axis('off')
    fig.subplots_adjust(
        left=0,
        right=1,
        bottom=0,
        top=0.92,
        wspace=-0.3,
        hspace=0,
    )
    plt.show()


# %%
vmax = 0.6 * adjoint_image.abs().max().item()
show_images(
    low_resolution.data / (2 * scale),
    adjoint_image,
    titles=['Acquired resolution', 'Zero-filled reconstruction'],
    vmax=vmax,
)

# %% [markdown]
# ## Sparse representations of image patches
#
# The idea behind dictionary learning-based reconstruction is that small image patches can be represented as sparse
# linear combinations of a few atoms from a dictionary. By restricting each patch to only use a small number of atoms,
# we hope that the learned dictionary captures recurring local structures in the image, such as edges and textures,
# while discarding noise and artifacts by not being able to approximate these.
#
# For example, consider the basis functions of the 2D discrete cosine transform (DCT). The following figure shows 36 of
# the atoms of the 2D DCT dictionary.


# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show dictionary plotting details"}


def show_dictionary(
    dictionary: torch.Tensor,
    title: str,
    n_show: int | None = None,
) -> None:
    """Display real-valued dictionary atoms with a common symmetric scale."""
    atoms = dictionary.detach().cpu()
    n_atoms = atoms.shape[0]
    n_cols = min(14, math.ceil(math.sqrt(n_atoms)))
    n_rows = math.ceil(n_atoms / n_cols)

    limit = 0.8 * atoms.abs().max().item()

    if n_show is not None:
        if not 1 <= n_show <= min(n_rows, n_cols):
            raise ValueError('n_show must be within the dictionary grid dimensions.')

        indices = (torch.arange(n_show)[:, None] * n_cols + torch.arange(n_show)[None, :]).flatten()

        atoms = atoms[indices]
        n_rows = n_cols = n_show
        n_atoms = atoms.shape[0]

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        squeeze=False,
        figsize=(n_cols * 0.3, n_rows * 0.3),
    )

    for i, ax in enumerate(axes.flat):
        if i < n_atoms:
            ax.imshow(atoms[i], cmap='gray', vmin=-limit, vmax=limit)
        ax.axis('off')

    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout(pad=0.2)
    plt.show()


# %%
patch_size = (10, 10)
dct_dictionary = mrpro.utils.filters.dct_filters(patch_size).to(device)
show_dictionary(dct_dictionary, '2D DCT dictionary', n_show=6)

# %% [markdown]
# For example, a linear combination (with randomly chosen coefficients) of the first `n_nonzero=8` atoms of the DCT
# dictionary would look like this:


# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show sparse approximation image details"}
def show_dct_linear_combination(random_dct_approximation_patch: torch.Tensor, coefficients: torch.Tensor) -> None:
    """Display patch approximation with some DCT atoms with random coefficients."""
    fig, ax = plt.subplots(1, 2, figsize=(6, 2))
    ax[0].matshow(random_dct_approximation_patch.detach().cpu(), cmap='gray')
    ax[0].set_title('Random combination of \n DCT atoms', y=0.98)
    ax[0].axis('off')
    ax[1].plot(coefficients.detach().cpu())
    ax[1].set(xlabel='Coefficient index', ylabel='Coefficient magnitude')
    ax[1].set_title('Random (sorted) \n DCT coefficients')
    fig.tight_layout(pad=0.2)
    plt.show()


# %%
rng = mrpro.utils.RandomGenerator(seed=2026)
n_nonzero = 8
coefficients = torch.zeros(dct_dictionary.shape[0], device=dct_dictionary.device)
coefficients[torch.randperm(len(coefficients)).to(device)[:n_nonzero]] = rng.randn_tensor(
    size=(n_nonzero,), dtype=torch.float32
).to(device)
coefficients, indices = torch.sort(coefficients.abs(), descending=True)

synthesis_dct_dictionary_op = mrpro.operators.SynthesisDictionaryOp(dct_dictionary, dim=(-2, -1)).to(device)

(random_dct_approximation_patch,) = synthesis_dct_dictionary_op(coefficients)
show_dct_linear_combination(random_dct_approximation_patch, coefficients)

# %% [markdown]
# In the previous image, we combined a few atoms of the 2D DCT dictionary using a chosen sparse coefficient vector. In
# practice, however, we encounter the opposite situation. We have a (possibly noisy) patch and want to approximate it
# using the dictionary. Identifying which of the coefficients must be non zero for each of the image patches is the
# task of sparse coding, which we will see next.

# Also, instead of representing the image patches using a pre-defined dictionary like the shown DCT dictionary, we will
# learn the dictionary during the reconstruction.
# Here, we use $K=2 \cdot d$ atoms of size $10\times 10$. Since $K>d$, the dictionary is overcomplete, and allows for
# sparser representations.
#
# Let $R_j$ be the operator that extracts the $j$-th patch. For a patch of size $d_y\times d_x$, let $d:=d_y\cdot d_x$
# denote the number of pixels of the patch flattened to a column vector.
#
# A synthesis dictionary $D=[d_1,\ldots,d_K]\in\mathbb R^{d\times K}$ can be seen as collection of flattened basis
# functions (stored as as columns), and aims at representing a patch as a linear combination of these:
#
# $$R_jx \approx D\gamma_j=\sum_{k=1}^K \gamma_{jk}d_k,$$

# where $\gamma_j:=[\gamma_{j1},\ldots,\gamma_{jK}]^T$ is the vector of coefficients for the $j$-th patch. Sparse
# representations are obtained by enforcing that most coefficients are (near to) zero, for which we will use an
# $\ell_1$-norm penalty.
# Typically, we subtract the patch mean before sparse coding and add it back afterwards.  This allows the dictionary to
# focus on local variations rather than absolute intensities.

# %%
stride = (1, 1)
n_atoms = 2 * int(patch_size[0] * patch_size[1])
patch_op = mrpro.operators.PatchOp(
    patch_size=patch_size, stride=stride, dim=(-2, -1), domain_size=tuple(adjoint_image.shape[-2:])
).to(device)
(patches,) = patch_op(adjoint_image)
# %% [markdown]
# ## Initializing the dictionary
#
# We initialize the dictionary using randomly selected, centered real-valued image patches. Every atom is normalized to
# unit Euclidean norm. This removes the scaling ambiguity between dictionary atoms and their coefficients: without a
# norm constraint, increasing the dictionary magnitude could arbitraril reduce the sparsity penalty without changing the
# synthesized patches.
#
# `mrpro.operators.SynthesisDictionaryOp` stores atoms in a tensor of shape `(n_atoms, *patch_size)` and synthesizes
# patches from their coefficients.
# Passing a `torch.nn.Parameter` allows us to optimize the dictionary using PyTorch's automatic differentiation and
# optimizers.


# %%
@torch.no_grad()
def project_dictionary_(dictionary: torch.Tensor) -> None:
    """Project each nonzero atom onto the unit sphere in place."""
    norms = torch.linalg.vector_norm(dictionary, dim=(-2, -1), keepdim=True)
    dictionary.div_(norms.clamp_min(1e-12))


initial_atoms = torch.cat([patches.real, patches.imag], dim=0).reshape(-1, *patch_size)
initial_atoms = initial_atoms - initial_atoms.mean(dim=(-2, -1), keepdim=True)
valid_atoms = initial_atoms[initial_atoms.norm(dim=(-2, -1)) > 1e-8]
indices = rng.randperm(len(valid_atoms)).to(valid_atoms.device)[:n_atoms]
if len(indices) != n_atoms:
    raise ValueError('Not enough nonzero patches to initialize the dictionary.')
initial_dictionary = valid_atoms[indices].clone()
project_dictionary_(initial_dictionary)

dictionary_parameter = torch.nn.Parameter(initial_dictionary.clone(), requires_grad=True)
synthesis_dictionary_op = mrpro.operators.SynthesisDictionaryOp(dictionary_parameter, dim=(-2, -1)).to(device)
dictionary = next(synthesis_dictionary_op.parameters())
learning_rate = 1e-2
optimizer = torch.optim.SGD(synthesis_dictionary_op.parameters(), lr=learning_rate)


# %% [markdown]
# ## Learning a dictionary from image patches
#
# For a fixed image, we consider the dictionary learning problem
#
# $$\min_{D,\{\gamma_j\}_j}\frac12\sum_j\|R_jx-D\gamma_j\|_2^2
# +\frac{\alpha}{\lambda} \sum_j\|\gamma_j\|_1 \quad \text{s.t.} \quad \forall k: \, \|d_k\|_2=1.$$
#
# Here, $\alpha/\lambda$ controls the sparsity of the patch representations. The problem is nonconvex jointly in $D$
# and $\{\gamma_j\}_j$. We alternate between two simpler subproblems, keeping one variable fixed while updating the
# other.
#
# ### Sparse codes update by accelerated proximal gradient descent (FISTA)
#
# For a fixed dictionary, the sparse coding problem is a sum of separable convex problems:
#
# $$\min_{\{\gamma_j\}_j} \sum_j \Big( f_j(\gamma_j)+ g_j(\gamma_j)\Big),$$
#
# with
# $f_j(\gamma_j)=\frac12\|R_jx-D\gamma_j\|_2^2,\qquad g_j(\gamma_j)=\frac{\alpha}{\lambda}\|\gamma_j\|_1.$
#
# We solve the resulting problem using the proximal gradient descent `mrpro.algorithms.optimizers.pgd` with accelerated,
# convergent-iterates updates and a step size based on the dictionary operator norm.
# %%
@torch.no_grad()
def sparse_coding(
    centered_patches: torch.Tensor,
    synthesis_op: mrpro.operators.LinearOperator,
    regularization_weight: float,
    max_iterations: int,
) -> tuple[torch.Tensor, float]:
    """Compute sparse coefficients for a fixed dictionary."""
    (initial_coefficients,) = synthesis_op.H(centered_patches)
    f = (
        0.5
        * mrpro.operators.functionals.L2NormSquared(
            target=centered_patches,
            divide_by_n=False,
        )
        @ synthesis_op
    )
    l1 = mrpro.operators.functionals.L1NormViewAsReal(divide_by_n=False)
    g = regularization_weight * l1
    op_norm = synthesis_op.operator_norm(
        initial_value=torch.randn_like(initial_coefficients),
        dim=None,
    )
    stepsize = 0.97 / op_norm.item() ** 2
    (coefficients,) = mrpro.algorithms.optimizers.pgd(
        f=f,
        g=g,
        initial_value=initial_coefficients,
        stepsize=stepsize,
        max_iterations=max_iterations,
        backtrack_factor=1,
        convergent_iterates_variant=True,
    )
    return coefficients, l1(coefficients)[0].item()


# %% [markdown]
# ### Dictionary update by projected gradient descent
#
# Keeping the coefficients fixed and the image fixed, the dictionary can be updated using projected gradient descent
# to minimize the problem
#
# $$\min_{D}\sum_j \frac12\|R_j x-D\gamma_j\|_2^2 \quad \text{s.t.} \quad \forall k: \quad \|d_k\|_2=1.$$
#
# We use PyTorch's SGD optimizer for the gradient step and normalize each atom immediately afterwards by projecting the
# dictionary onto the unit sphere. The loss is monitored to ensure that the dictionary update is effective.
#
# For efficiency, dictionary learning uses a random subset of all the available patches.


# %%
def update_dictionary(
    centered_patches: torch.Tensor,
    coefficients: torch.Tensor,
    max_iterations: int = 100,
    tolerance: float = 1e-4,
) -> list[float]:
    """Update dictionary atoms while keeping the coefficients fixed."""
    functional = 0.5 * mrpro.operators.functionals.L2NormSquared(
        target=centered_patches,
        divide_by_n=False,
    )
    losses = []
    for _ in range(max_iterations):
        previous_dictionary = dictionary.detach().clone()
        optimizer.zero_grad()
        (approximated_patches,) = synthesis_dictionary_op(coefficients)
        (loss,) = functional(approximated_patches)
        loss.backward()
        optimizer.step()
        project_dictionary_(dictionary)
        losses.append(loss.item())
        with torch.no_grad():
            relative_change = (dictionary - previous_dictionary).norm() / previous_dictionary.norm().clamp_min(1e-12)
        if relative_change.item() <= tolerance:
            break
    return losses


# %% [markdown]
# ### From sparse patches to an image
#
# Once the dictionary has been updated, we finally compute the sparse representations of all patches by solving the
# sparse coding problem one last time for all image patches with the updated dictionary.
#
# This essentially corresponds to a patch-wise denoising step, for which `MRpro` provides a ready-to-use algorithm, see
# `mrpro.algorithm.denoiser.patch_based_denoising.py` for more details.


# %%
@torch.no_grad()
def approximate_image(image: torch.Tensor, regularization_weight: float, n_iterations: int) -> torch.Tensor:
    """Sparsely approximate all patches and average overlapping estimates."""
    return mrpro.algorithms.denoiser.patch_based_denoising(
        image,
        synthesis_dct_dictionary_op,
        patch_dim=(-2, -1),
        patch_size=patch_size,
        stride=stride,
        regularization_weight=regularization_weight,
        max_iterations=n_iterations,
    )


# %% [markdown]
# ### Increasing data consistency with the measured k-space data
#
# The dictionary-based approximation is not necessarily consistent with the measurements. We therefore update the image
# by solving
#
# $$\min_x\frac12\|Ax-y\|_2^2 + \frac{\lambda}{2}\sum_j \|R_j x-D\gamma_j\|_2^2.$$
#
# After some calculations, one can show that the first-order optimality condition yields the linear system
#
# $$\big(A^HA+\lambda I\big)x=A^Hy+ \lambda \sum_j R_j^T D \gamma_j,$$
#
# where $\sum_j R_j^T D \gamma_j$ corresponds to the image that is reassembled from the sparse approximation of all
# patches using the trained dictionary.
#
# For $\lambda>0$, the system operator is Hermitian positive definite. We can therefore solve it using a conjugate
# gradient method ()`mrpro.algorithms.optimizers.cg`).

# %%
regularization_weight = 2.0
sparsity_weight = 0.1
system_op = fourier_op.H @ fourier_op + regularization_weight * mrpro.operators.IdentityOp().to(device)


@torch.no_grad()
def data_consistency(denoised_image: torch.Tensor, regularization_weight: float) -> torch.Tensor:
    """Solve the quadratic image reconstruction subproblem."""
    (image,) = mrpro.algorithms.optimizers.cg(
        system_op,
        right_hand_side=adjoint_image + regularization_weight * denoised_image,
        initial_value=denoised_image,
        max_iterations=16,
    )
    return image


# %% [markdown]
# ## Putting everything together
#
# Starting from the zero-filled reconstruction, each outer iteration consists of the following three steps:
#
# 1. Adapt the dictionary to a random subset of patches from the current image estimate.
# 2. Compute the sparse representation of all patches.
# 3. Aggregate the sparsely approximated patches into a denoised image and update the image by increasing consistency
# with the acquired measurements.
#
# The dictionary and image estimates are carried over to the next iteration. The iteration counts below are on purpose
# smaller than those of a full reconstruction experiment to make the example easier to run. Increasing them may
# improve the solution of the individual subproblems at additional cost.

# %%
n_outer_iterations = 6
n_dictionary_learning_iterations = 24
n_projected_gradient_descent_iterations = 256
n_sparse_coding_iterations_rand_patches = 96
n_sparse_coding_iterations_all_patches = 192
n_random_patches = 16000

image = adjoint_image.clone()
patch_losses = []
l1_losses = []

relative_changes = []

for outer_iteration in range(n_outer_iterations):
    (patches,) = patch_op(image)
    optimizer.param_groups[0]['lr'] = learning_rate * 0.8**outer_iteration
    indices = rng.randperm(patches.shape[0]).to(device=patches.device)[:n_random_patches]
    selected = patches[indices]
    centered = selected - selected.mean(dim=(-2, -1), keepdim=True)
    for _ in range(n_dictionary_learning_iterations):
        coefficients, l1_loss = sparse_coding(
            centered,
            synthesis_dictionary_op,
            sparsity_weight / regularization_weight,
            n_sparse_coding_iterations_rand_patches,
        )
        patch_losses.extend(update_dictionary(centered, coefficients, n_projected_gradient_descent_iterations))
        l1_losses.append(l1_loss)

    denoised_image = approximate_image(
        image, sparsity_weight / regularization_weight, n_sparse_coding_iterations_all_patches
    )
    new_image = data_consistency(denoised_image, regularization_weight)
    relative_change = (new_image - image).norm() / image.norm().clamp_min(1e-12)
    image = new_image
    relative_changes.append(relative_change.item())
    print(f'Iteration {outer_iteration + 1:2d}, relative image change = {relative_change.item():.3e}')

# %% [markdown]
# ## Reconstruction results
#
# We show the zero-filled reconstruction, the dictionary learning-based reconstruction and, for the sake of
# comparison, a total variation regularized reconstruction, which is explained in more detail in
# <project:tv_minimization_reconstruction_pdhg.ipynb>.
#
# Since no fully sampled high-resolution reference is available in this example, apparent sharpening must not be
# interpreted as verified recovery of anatomical detail. The unmeasured Fourier coefficients are inferred from the
# prior.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show TV reconstruction details"}
regularization_tv = 1e-1
f_1 = mrpro.operators.functionals.L2NormSquared(target=kdata.data)
f_2 = regularization_tv * mrpro.operators.functionals.L1NormViewAsReal()
f = mrpro.operators.ProximableFunctionalSeparableSum(f_1, f_2)
nabla = mrpro.operators.FiniteDifferenceOp(dim=(-2, -1), mode='forward').to(device)
stacked_operator = mrpro.operators.LinearOperatorMatrix(((fourier_op,), (nabla,)))
g = mrpro.operators.functionals.ZeroFunctional()

(tv_reconstruction,) = mrpro.algorithms.optimizers.pdhg(
    f=f, g=g, operator=stacked_operator, initial_values=(adjoint_image,), max_iterations=128
)
# %%
show_images(
    adjoint_image,
    tv_reconstruction,
    image,
    titles=['Zero-filled', 'TV reconstruction', 'Dictionary learning-based \n reconstruction'],
    vmax=vmax,
)

# %% [markdown]
# ### Inspecting the learned dictionary
#
# Comparing the initial and learned atoms provides insight into how the representation adapted to the image. Atoms may
# capture local edges, textures, or other recurring spatial structures. The following figures show 64 atoms of the
# initial and the learned dictionary, respectively.

# %%
show_dictionary(initial_dictionary, 'Initial dictionary', n_show=8)
show_dictionary(dictionary, 'Learned dictionary', n_show=8)

# %% [markdown]
# ### Monitoring the optimization
#
# The following figure shows the patch approximation loss over the dictionary update steps, the sparsity of the obtained
# sparse codes measured by means of their $\ell_1$-norm during the sparse coding updates and the relative change of
# the images over the outer iterations.
#
# Note that since a new subset of patches is drawn at each dictionary learning iteration, the losses are not directly
# comparable across subsets and need not decrease monotonically.
# The relative image change provides some insight, but does not establish convergence of the overall algorithm.


# %%
# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show metrics tracking details"}
def show_losses() -> None:
    """Show metrics that were tracked during the reconstruction."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    label_size = 22
    tick_size = 18
    axes[0].plot(patch_losses, linewidth=2)
    axes[0].set_xlabel('Dictionary update steps', fontsize=label_size)
    axes[0].set_ylabel('Patch approximation loss', fontsize=label_size)
    axes[1].plot(l1_losses, linewidth=2)
    axes[1].set_xlabel('Sparse coding update steps', fontsize=label_size)
    axes[1].set_ylabel(r'$\ell_1$ coefficients loss', fontsize=label_size)
    iterations = range(1, n_outer_iterations + 1)
    axes[2].plot(iterations, relative_changes, linewidth=2)
    axes[2].set_xlabel('Outer iterations', fontsize=label_size)
    axes[2].set_ylabel('Relative image change', fontsize=label_size)
    for ax in axes:
        ax.grid(alpha=0.4)
        ax.tick_params(axis='both', labelsize=tick_size)
    fig.subplots_adjust(wspace=0.6)
    plt.show()


# %%
show_losses()

# %% [markdown]
# Since during the reconstruction, we also learned a sparse representation of the image patches, we test whether
# the $\ell_1$-norm of the coefficients at the end of the reconstruction is smaller than the one at the beginning of
# the reconstruction.
assert l1_losses[0] > l1_losses[-1]


# %% [markdown]
# ## Next Steps
#
# This example demonstrates how `MRpro`'s operator abstraction can be used to construct a dictionary learning-based
# reconstruction algorithm from reusable components. Patch extraction and aggregation are implemented using
# `mrprop.operators.PatchOp`, sparse synthesis using `mrprop.operators.SynthesisDictionaryOp`,
# sparse coding using `mrpro.algorithms.optimizers.pgd`, dictionary adaptation using PyTorch and
# a projection, and data consistency using `mrpro.operators.FourierOp` and `mrpro.algorithms.optimizers.cg`.
#
# Possible extensions include different patch sizes, complex-valued dictionaries, and multi-coil forward models.
#
# Try also out to change the different parameters, such as the number of outer iterations, the size of the patches,
# or the number of dictionary atoms.
