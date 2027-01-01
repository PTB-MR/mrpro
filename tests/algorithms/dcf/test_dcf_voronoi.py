"""Tests for algorithms to calculate the DCF with voronoi."""

import math
from itertools import product

import numpy as np
import pytest
import torch
from einops import repeat
from mrpro.algorithms.dcf import dcf_1d, dcf_2d3d_voronoi, dcf_voronoi
from mrpro.algorithms.dcf.dcf_voronoi import _region_volumes
from mrpro.data import KTrajectory
from scipy.spatial import ConvexHull, Voronoi


def example_traj_rad_2d(n_kr, n_ka, phi0=0.0, broadcast=True):
    """Create 2D radial trajectory with uniform angular gap."""
    krad = repeat(
        torch.linspace(-n_kr // 2, n_kr // 2 - 1, n_kr) / n_kr,
        'k0 -> other coils k2 k1 k0',
        other=1,
        coils=1,
        k2=1,
        k1=1,
    )
    kang = repeat(
        torch.linspace(0, n_ka - 1, n_ka) * (torch.pi / n_ka) + phi0,
        'k1 -> other coils k2 k1 k0',
        other=1,
        coils=1,
        k2=1,
        k0=1,
    )
    kz = torch.zeros(1, 1, 1, 1, 1)
    ky = torch.sin(kang) * krad
    kx = torch.cos(kang) * krad
    trajectory = KTrajectory(kz, ky, kx, repeat_detection_tolerance=1e-8 if broadcast else None)
    return trajectory


@pytest.mark.parametrize(
    ('n_kr', 'n_ka', 'phi0', 'broadcast'),
    [
        (20, 20, 0, True),
        (20, 1, 0, True),
        (20, 20, torch.pi / 4, True),
        (20, 1, torch.pi / 4, True),
        (20, 1, 0, False),
    ],
)
def test_dcf_rad_traj_voronoi(n_kr, n_ka, phi0, broadcast):
    """Compare voronoi-based dcf calculation for 2D radial trajectory to
    analytical solution."""
    # 2D radial trajectory
    traj = example_traj_rad_2d(n_kr, n_ka, phi0, broadcast)
    trajectory = traj.as_tensor()

    if n_ka > 1:  # only for for multiple spokes, analytical dcf is defined
        dcf = dcf_2d3d_voronoi(trajectory[1:3, 0, 0, ...])
        krad_idx = torch.linspace(-n_kr // 2, n_kr // 2 - 1, n_kr)
        dcf_analytical = torch.pi / n_ka * torch.abs(krad_idx) * (1 / n_kr) ** 2
        dcf_analytical[krad_idx == 0] = 2 * torch.pi / n_ka * 1 / 8 * (1 / n_kr) ** 2
        dcf_analytical = torch.repeat_interleave(repeat(dcf_analytical, 'k0->k2 k1 k0', k1=1, k2=1), n_ka, dim=-2)
        # Do not test outer points because they have to be approximated and cannot be calculated
        # accurately using voronoi
        torch.testing.assert_close(dcf_analytical[:, :, 1:-1], dcf[:, :, 1:-1])
    else:
        dcf = dcf_1d(trajectory[0, ...])
        dcf_ptp = dcf.max() - dcf.min()
        assert dcf_ptp / dcf.max() < 0.1, 'DCF for a single spoke should be constant-ish'
        assert dcf.sum() > 1e-3, 'DCF sum should not be zero'
        assert dcf.shape == traj.shape, 'DCF shape should match broadcasted trajectory shape'


@pytest.mark.parametrize(('n_k2', 'n_k1', 'n_k0'), [(4, 6, 8), (1, 2, 2)])
def test_dcf_3d_cart_traj_broadcast_voronoi(n_k2, n_k1, n_k0):
    """Compare voronoi-based dcf calculation for broadcasted 3D regular
    Cartesian trajectory to analytical solution which is 1 for each k-space
    point."""
    # 3D trajectory with points on Cartesian grid with step size of 1
    kx = repeat(
        torch.linspace(-n_k0 // 2, n_k0 // 2 - 1, n_k0), 'k0 -> other coils k2 k1 k0', other=1, coils=1, k2=1, k1=1
    )
    ky = repeat(
        torch.linspace(-n_k1 // 2, n_k1 // 2 - 1, n_k1), 'k1 -> other  coils k2 k1 k0', other=1, coils=1, k2=1, k0=1
    )
    kz = repeat(
        torch.linspace(-n_k2 // 2, n_k2 // 2 - 1, n_k2), 'k2 -> other  coils k2 k1 k0', other=1, coils=1, k1=1, k0=1
    )
    trajectory = KTrajectory(kx, ky, kz)

    # Analytical dcf
    dcf_analytical = torch.ones((1, 1, n_k2, n_k1, n_k0))
    # calculate dcf
    dcf = dcf_2d3d_voronoi(trajectory.as_tensor())
    # Do not test outer points because they have to be approximated and cannot be calculated
    # accurately using voronoi.
    torch.testing.assert_close(dcf[..., 1:-1, 1:-1, 1:-1], dcf_analytical[..., 1:-1, 1:-1, 1:-1])


@pytest.mark.parametrize(('n_k2', 'n_k1', 'n_k0'), [(4, 6, 8), (1, 2, 2)])
def test_dcf_3d_cart_full_traj_voronoi(n_k2, n_k1, n_k0):
    """Compare voronoi-based dcf calculation for full 3D regular Cartesian
    trajectory to analytical solution which is 1 for each k-space point."""
    # 3D trajectory with points on Cartesian grid with step size of 1
    ky, kz, kx = torch.meshgrid(
        torch.linspace(-n_k1 // 2, n_k1 // 2 - 1, n_k1),
        torch.linspace(-n_k2 // 2, n_k2 // 2 - 1, n_k2),
        torch.linspace(-n_k0 // 2, n_k0 // 2 - 1, n_k0),
        indexing='xy',
    )
    trajectory = KTrajectory(
        repeat(kz, '... -> other coils ...', other=1, coils=1),
        repeat(ky, '... -> other coils ...', other=1, coils=1),
        repeat(kx, '... -> other coils ...', other=1, coils=1),
        repeat_detection_tolerance=None,
    )
    # Analytical dcf
    dcf_analytical = torch.ones((1, 1, n_k2, n_k1, n_k0))
    dcf = dcf_2d3d_voronoi(trajectory.as_tensor())
    # Do not test outer points because they have to be approximated and cannot be calculated
    # accurately using voronoi
    torch.testing.assert_close(dcf[:, 1:-1, 1:-1, 1:-1], dcf_analytical[:, 1:-1, 1:-1, 1:-1])


@pytest.mark.parametrize(
    ('n_k2', 'n_k1', 'n_k0', 'k2_steps', 'k1_steps', 'k0_steps'),
    [(4, 6, 8, (1.0, 0.5, 0.25), (1.0, 0.5), (1.0,))],
)
def test_dcf_3d_cart_nonuniform_traj_voronoi(n_k2, n_k1, n_k0, k2_steps, k1_steps, k0_steps):
    """Compare voronoi-based dcf calculation for 3D nonuniform Cartesian
    trajectory to analytical solution which is 1 for each k-space point."""

    def k_range(n: int, *steps: float):
        """Create a tensor with n values, steps apart."""
        r = torch.tensor(steps).repeat(math.ceil(n / len(steps))).ravel()[:n]
        r = torch.cumsum(r, 0)
        r -= r.mean()
        return r

    k0_range = k_range(n_k0, *k0_steps)
    k1_range = k_range(n_k1, *k1_steps)
    k2_range = k_range(n_k2, *k2_steps)

    ky_full, kz_full, kx_full = torch.meshgrid(k1_range, k2_range, k0_range, indexing='xy')
    trajectory_full = KTrajectory(
        repeat(kz_full, '... -> other  coils ...', other=1, coils=1),
        repeat(ky_full, '... -> other  coils ...', other=1, coils=1),
        repeat(kx_full, '... -> other  coils ...', other=1, coils=1),
        repeat_detection_tolerance=None,
    )

    kx_broadcast = repeat(k0_range, 'k0 -> k2 k1 k0', k2=1, k1=1)
    ky_broadcast = repeat(k1_range, 'k1 -> k2 k1 k0', k2=1, k0=1)
    kz_broadcast = repeat(k2_range, 'k2 -> k2 k1 k0', k1=1, k0=1)
    trajectory_broadcast = KTrajectory(
        repeat(kz_broadcast, '... -> other  coils ...', other=1, coils=1),
        repeat(ky_broadcast, '... -> other  coils ...', other=1, coils=1),
        repeat(kx_broadcast, '... -> other  coils ...', other=1, coils=1),
        repeat_detection_tolerance=None,
    )

    # Sanity check inputs
    torch.testing.assert_close(trajectory_full.as_tensor(), trajectory_broadcast.as_tensor())
    assert trajectory_full.shape == (1, 1, len(k2_range), len(k1_range), len(k0_range))
    torch.testing.assert_close(kx_full[0, 0, :], k0_range)  # kx changes along k0
    torch.testing.assert_close(ky_full[0, :, 0], k1_range)  # ky changes along k1
    torch.testing.assert_close(kz_full[:, 0, 0], k2_range)  # kz changes along k2

    dcf_full = dcf_2d3d_voronoi(trajectory_full.as_tensor()[1:3, 0, ...])
    dcf_broadcast = dcf_2d3d_voronoi(trajectory_broadcast.as_tensor()[1:3, 0, ...])

    # Do not test outer points because they have to be approximated and cannot be calculated
    # accurately using voronoi
    torch.testing.assert_close(dcf_full[1:-1, 1:-1, 1:-1], dcf_broadcast[1:-1, 1:-1, 1:-1])


def cell_volumes(vdiagram: Voronoi, n_samples: int) -> np.ndarray:
    """Volumes of the cells of the first samples."""
    return _region_volumes(vdiagram, n_samples)[vdiagram.point_region[:n_samples]]


def bounded_voronoi(points: np.ndarray) -> Voronoi:
    """Voronoi diagram of points with distant corner points appended, such that the cells of all points are bounded."""
    corners = np.array(list(product([-1, 1], repeat=points.shape[1]))) * np.abs(points).max() * 10
    return Voronoi(np.concatenate((points, corners)))


def example_points(kind: str, dim: int) -> np.ndarray:
    """Create unique sample positions `(points, dim)`."""
    if kind == 'random':
        return np.random.default_rng(0).uniform(-0.5, 0.5, (300, dim))
    if kind == 'cartesian':  # degenerate: more than dim + 1 samples share a voronoi vertex
        return np.stack(np.meshgrid(*[np.arange(-3.0, 4.0)] * dim, indexing='ij'), -1).reshape(-1, dim)
    # radial with strongly varying cell sizes
    if dim == 2:
        angle = np.arange(20) * np.pi / 20
        spokes = np.stack([np.sin(angle), np.cos(angle)], -1)
    else:
        z = 1 - (2 * np.arange(30) + 1) / 30
        angle = np.arange(30) * np.pi * (3 - 5**0.5)
        spokes = np.stack([z, np.sqrt(1 - z**2) * np.sin(angle), np.sqrt(1 - z**2) * np.cos(angle)], -1)
    points = spokes[:, None] * np.linspace(-0.5, 0.5, 20, endpoint=False)[:, None]
    return np.unique(points.reshape(-1, dim).round(15), axis=0)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['random', 'cartesian', 'radial'])
def test_cell_volumes_convex_hull(kind: str, dim: int) -> None:
    """Compare the volumes of all cells to the volumes of their convex hulls."""
    points = example_points(kind, dim)
    vdiagram = bounded_voronoi(points)
    regions = [vdiagram.regions[r] for r in vdiagram.point_region[: len(points)]]
    expected = np.array([ConvexHull(vdiagram.vertices[region]).volume for region in regions])
    volumes = cell_volumes(vdiagram, len(points))
    assert volumes.shape == (len(points),)
    np.testing.assert_allclose(volumes, expected, rtol=1e-6)


@pytest.mark.parametrize('spacing', [(0.5, 2.0), (0.5, 2.0, 3.0)])
def test_cell_volumes_anisotropic_grid(spacing: tuple[float, ...]) -> None:
    """The volume of inner cells of a regular grid is the product of the grid spacings."""
    points = example_points('cartesian', len(spacing))
    inner = (np.abs(points) < 3).all(axis=-1)
    volumes = cell_volumes(bounded_voronoi(points * spacing), len(points))
    np.testing.assert_allclose(volumes[inner], np.prod(spacing))


def test_cell_volumes_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The volumes do not depend on the number of ridges processed at once."""
    points = example_points('random', 3)
    vdiagram = bounded_voronoi(points)
    expected = cell_volumes(vdiagram, len(points))
    monkeypatch.setattr(dcf_voronoi, 'RIDGE_CHUNK_SIZE', 7)
    np.testing.assert_allclose(cell_volumes(vdiagram, len(points)), expected, rtol=1e-12)


@pytest.mark.parametrize('dim', [2, 3])
def test_dcf_voronoi_nearly_identical_samples(dim: int) -> None:
    """Samples merged by Qhull share the weight of a single sample and none of them is dropped."""
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.5, 0.5, (dim, 1, 1, 500))
    nearly_identical = points + 1e-14 * rng.choice([-1, 1], points.shape)
    single = dcf_2d3d_voronoi(torch.tensor(points))
    dcf = dcf_2d3d_voronoi(torch.tensor(np.concatenate((points, nearly_identical), axis=2)))
    assert (dcf > 0).all()
    torch.testing.assert_close(dcf.sum(-2, keepdim=True), single, rtol=1e-2, atol=0)


def test_dcf_voronoi_full_circle_radial() -> None:
    """Opposing spokes of a full circle radial trajectory overlap up to rounding errors."""
    angle = torch.arange(20, dtype=torch.float64)[:, None] * 2 * torch.pi / 20
    radius = torch.linspace(-0.5, 0.5, 33, dtype=torch.float64)
    traj = torch.stack((angle.sin() * radius, angle.cos() * radius))[:, None]
    dcf = dcf_2d3d_voronoi(traj)
    half_circle = dcf_2d3d_voronoi(traj[:, :, :10])
    assert (dcf > 0).all()
    torch.testing.assert_close(dcf[:, :10] + dcf[:, 10:].flip(-1), half_circle, rtol=1e-3, atol=0)


def test_dcf_voronoi_nearly_identical_edge_sample() -> None:
    """A sample repeated up to rounding errors is considered once in the outlier detection."""
    grid = torch.cartesian_prod(*[torch.arange(-7, 8, dtype=torch.float64)] * 2)
    repeated = torch.cat((grid, grid[:1]))
    nearly_repeated = torch.cat((grid, grid[:1] + 1e-14))
    expected = dcf_2d3d_voronoi(repeated.T[:, None, None])
    torch.testing.assert_close(expected.sum(), torch.tensor(15.0**2))
    torch.testing.assert_close(dcf_2d3d_voronoi(nearly_repeated.T[:, None, None]), expected)


@pytest.mark.parametrize('dim', [2, 3])
def test_dcf_voronoi_mixed_repeats(dim: int) -> None:
    """Repeats of some of the samples have the same effect if they are exact or differ by rounding errors."""
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.5, 0.5, (dim, 1, 1, 500))
    repeats = points[..., rng.integers(0, 100, 300)]
    noise = 1e-14 * rng.choice([-1, 1], repeats.shape)
    exact = dcf_2d3d_voronoi(torch.tensor(np.concatenate((points, repeats), axis=-1)))
    nearly = dcf_2d3d_voronoi(torch.tensor(np.concatenate((points, repeats + noise), axis=-1)))
    torch.testing.assert_close(nearly, exact, rtol=1e-5, atol=0)
