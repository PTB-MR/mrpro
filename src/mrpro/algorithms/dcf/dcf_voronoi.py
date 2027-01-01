"""1D, 2D and 3D density compensation function calculation with voronoi method."""

from itertools import chain, compress, product

import numpy as np
import torch
from scipy.spatial import Voronoi

UNIQUE_ROUNDING_DECIMALS = 15
RIDGE_CHUNK_SIZE = 2**15


def _region_volumes(vdiagram: Voronoi, n_samples: int) -> np.ndarray:
    """Calculate the area (2D) or volume (3D) of the Voronoi regions of the first `n_samples` samples.

    A cell is the union of pyramids with the sample as apex and the ridges of the cell as bases. Each ridge lies on the
    perpendicular bisector of the two samples it separates. It thus contributes `ridge area * distance / (2 * dim)` to
    both cells, and no convex hulls are required.

    Parameters
    ----------
    vdiagram
        2D or 3D Voronoi diagram
    n_samples
        number of samples to consider. The regions of these samples have to be bounded.

    Returns
    -------
        area or volume of each region in `vdiagram.regions`. Only valid for regions of the considered samples.
    """
    dim = vdiagram.points.shape[1]
    # Qhull merges almost identical samples into one region, but only one of them is part of ridge_points.
    # Thus, the volumes are accumulated for each region and not for each sample.
    volumes = np.zeros(len(vdiagram.regions))
    for i in range(0, len(vdiagram.ridge_points), RIDGE_CHUNK_SIZE):  # reduces peak memory
        ridge_points = vdiagram.ridge_points[i : i + RIDGE_CHUNK_SIZE]
        ridge_vertices = vdiagram.ridge_vertices[i : i + RIDGE_CHUNK_SIZE]
        keep = (ridge_points < n_samples).any(axis=1)  # ridges between two ignored samples can be unbounded
        if not keep.all():
            ridge_points = ridge_points[keep]
            ridge_vertices = list(compress(ridge_vertices, keep))
        if not ridge_vertices:
            continue
        vertices = vdiagram.vertices[np.fromiter(chain.from_iterable(ridge_vertices), dtype=np.int64)]

        if dim == 2:  # each ridge is a line
            ridge_area = np.linalg.norm(vertices[1::2] - vertices[::2], axis=-1)
        else:
            # Ridges have different numbers of (ordered) vertices
            n_vertices = np.fromiter(map(len, ridge_vertices), dtype=np.int64, count=len(ridge_vertices))
            start = np.cumsum(n_vertices) - n_vertices
            # Triangle fan around the first vertex of each ridge. The first edge of each ridge is zero, thus the cross
            # products between the last edge of a ridge and the first edge of the next ridge vanish.
            edges = vertices - np.repeat(vertices[start], n_vertices, axis=0)
            cross = np.zeros_like(edges)
            cross[:-1] = np.cross(edges[:-1], edges[1:])
            ridge_area = np.linalg.norm(np.add.reduceat(cross, start, axis=0), axis=-1) / 2

        distance = np.linalg.norm(np.diff(vdiagram.points[ridge_points], axis=1)[:, 0], axis=-1)
        contribution = np.repeat(ridge_area * distance / (2 * dim), 2)
        regions = vdiagram.point_region[ridge_points.ravel()]
        volumes += np.bincount(regions, weights=contribution, minlength=len(volumes))

    return volumes


def _replace_outliers(volumes: np.ndarray) -> np.ndarray:
    """Replace the volumes of cells at the edge of k-space by a reasonable value.

    Outliers are defined as values larger than 1.5 * inter quartile range of the values.
    Outliers are set to the average of the 1% largest values of the remaining values.
    """
    q1, q3 = np.percentile(volumes, [25, 75])
    is_outlier = volumes > q3 + 1.5 * (q3 - q1)
    remaining = np.sort(volumes[~is_outlier])
    return np.where(is_outlier, np.average(remaining[int(0.99 * len(remaining)) :]), volumes)


def dcf_1d(traj: torch.Tensor) -> torch.Tensor:
    """Calculate sample density compensation function for 1D trajectory.

    This function operates on a single `other` sample.
    See also `~mrpro.data.DcfData` and `~mrpro.utils.smap`.

    Parameters
    ----------
    traj
        k-space positions, 1D tensor

    Returns
    -------
        density compensation values
    """
    traj_sorted, inverse, counts = torch.unique(
        torch.round(traj, decimals=UNIQUE_ROUNDING_DECIMALS),
        sorted=True,
        return_inverse=True,
        return_counts=True,
    )

    # For a sorted trajectory: x0 x1 x2 ... xN
    # we assign the point at x1 the area (x1 - x0) / 2  + (x2 - x1) / 2,
    # this is done by central differences (-1,0,1).
    # For the edges, we append/prepend the values afterwards, such that:
    # we assign the point at x0 the area (x1 - x0) / 2 + (x1 - x0) / 2, and
    # we assign the point at xN the area (xN - xN-1) / 2 + (xN - xN-1) / 2.

    kernel = torch.tensor([-1 / 2, 0, 1 / 2], dtype=torch.float32, device=traj.device).reshape(1, 1, 3)

    if (elements := len(traj_sorted)) >= 3:
        central_diff = torch.nn.functional.conv1d(traj_sorted[None, None, :], kernel)[0, 0]
        first = traj_sorted[1] - traj_sorted[0]
        last = traj_sorted[-1] - traj_sorted[-2]
        central_diff = torch.cat((first[None], central_diff, last[None]), -1)
    elif elements == 2:
        diff = traj_sorted[1] - traj_sorted[0]
        central_diff = torch.cat((diff[None], diff[None]), -1)
    else:
        central_diff = torch.ones_like(traj_sorted)

    # Repeated points are reduced by the number of repeats
    dcf = torch.nan_to_num(central_diff / counts)[inverse]
    return dcf


def dcf_2d3d_voronoi(traj: torch.Tensor) -> torch.Tensor:
    """Calculate sample density compensation function using Voronoi method.

    This function computes the DCF by determining the area around each point in k-space using the Voronoi tessellation.
    Points at the edge of k-space are detected as outliers and are assigned the area of the 1% largest DCF values.

    The Voronoi tessellation assigns each point in k-space a region based on the proximity to its nearest neighbors. The
    DCF is then given by the area or volume of these regions.

    This function operates on a single `other` sample.
    See also `~mrpro.data.DcfData` and `~mrpro.utils.smap`.

    Parameters
    ----------
    traj
        k-space positions `(2 or 3, k2, k1, k0)`

    Returns
    -------
        density compensation values `(1, k2, k1, k0)`
    """
    # 2D and 3D trajectories supported
    dim = traj.shape[0]
    if dim not in (2, 3):
        raise ValueError(f'Only 2D or 3D trajectories supported, not {dim}D.')

    # Calculate dcf only for unique k-space positions
    traj_dim = traj.shape
    traj_numpy = np.round(traj.cpu().numpy(), decimals=UNIQUE_ROUNDING_DECIMALS)
    traj_numpy = traj_numpy.reshape(dim, -1)
    traj_unique, inverse, counts = np.unique(traj_numpy, return_inverse=True, return_counts=True, axis=1)

    # Especially in 3D, errors in the calculation of the convex hull can occur for edge points. To avoid this,
    # the corner points of a cube bounding box are added here. The bounding box is chosen very large to ensure these
    # edge points of the trajectory can still be accurately detected in the outlier detection further down.
    furthest_corner = np.max(np.abs(traj_unique))
    corner_points = np.array(list(product([-1, 1], repeat=dim))) * furthest_corner * 10
    traj_extended = np.concatenate((traj_unique, corner_points.transpose()), axis=1)

    # Carry out voronoi tessellation
    vdiagram = Voronoi(traj_extended.transpose())
    volumes = _region_volumes(vdiagram, traj_unique.shape[1])

    # Almost identical samples can share a region. Treat these the same as repeated samples: each region is considered
    # once in the outlier detection and its volume is split between all of its samples.
    regions = vdiagram.point_region[: traj_unique.shape[1]]  # Ignore corner points
    counts_region = np.bincount(regions, weights=counts, minlength=len(volumes))
    occupied = counts_region > 0
    volumes[occupied] = _replace_outliers(volumes[occupied]) / counts_region[occupied]

    # Sort dcf values back into the original order (i.e. before calling unique)
    dcf = np.reshape(volumes[regions][inverse], traj_dim[1:])

    return torch.tensor(dcf, dtype=torch.float32, device=traj.device)
