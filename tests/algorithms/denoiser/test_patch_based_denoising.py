"""Tests for patch-based dictionary denoising."""

import itertools

import pytest
import torch
from mrpro.algorithms.denoiser import patch_based_denoising
from mrpro.data import IData
from mrpro.operators import FastFourierOp, SynthesisDictionaryOp
from mrpro.utils import RandomGenerator
from tests.helper import relative_image_difference


@pytest.mark.parametrize('tensor_input', [True, False], ids=['tensor', 'idata'])
def test_fft_dictionary_no_regularization_is_identity(idata_single_coil: IData, tensor_input: bool) -> None:
    """Without regularization, a unitary dictionary (FFT) returns the input image."""
    rng = RandomGenerator(seed=0)
    noisy = IData(idata_single_coil.data + rng.rand_like(idata_single_coil.data), idata_single_coil.header)
    dictionary_op = FastFourierOp(dim=(-2, -1)).H
    if tensor_input:
        denoised = patch_based_denoising(
            noisy.data,
            dictionary_op,
            patch_dim=(-2, -1),
            patch_size=(8, 8),
            regularization_weight=0.0,
        )
    else:
        denoised = patch_based_denoising(
            noisy,
            dictionary_op,
            patch_dim=(-2, -1),
            patch_size=(8, 8),
            regularization_weight=0.0,
        ).data
    torch.testing.assert_close(denoised, noisy.data)


@pytest.mark.parametrize('tensor_input', [True, False], ids=['tensor', 'idata'])
def test_fft_dictionary_denoising(idata_single_coil: IData, tensor_input: bool) -> None:
    """With regularization, sparsity in the FFT dictionary reduces the noise."""
    rng = RandomGenerator(seed=0)
    noisy = IData(idata_single_coil.data + rng.rand_like(idata_single_coil.data), idata_single_coil.header)
    dictionary_op = FastFourierOp(dim=(-2, -1)).H
    if tensor_input:
        denoised = patch_based_denoising(
            noisy.data,
            dictionary_op,
            patch_dim=(-2, -1),
            patch_size=(8, 8),
            regularization_weight=0.1,
        )
    else:
        denoised = patch_based_denoising(
            noisy,
            dictionary_op,
            patch_dim=(-2, -1),
            patch_size=(8, 8),
            regularization_weight=0.1,
        ).data
    assert relative_image_difference(denoised, idata_single_coil.data) < relative_image_difference(
        noisy.data, idata_single_coil.data
    )


@pytest.mark.parametrize(
    ('image_size', 'patch_size', 'stride'),
    [
        ((30, 30), (8, 8), (6, 6)),
        ((37, 51), (7, 5), (3, 4)),
        ((20, 20), (8, 8), None),
    ],
)
def test_padding_prevents_nan_at_uncovered_pixels(
    image_size: tuple[int, int], patch_size: tuple[int, int], stride: tuple[int, int] | None
) -> None:
    """Padding works for different image size, patch size and stride combinations.

    Without padding, pixels not in any patch are 0 in the output image and in the overlap map, giving 0/0 = NaN.
    """
    rng = RandomGenerator(seed=0)
    image = rng.complex64_tensor((1, 1, 1, *image_size))
    dictionary_op = FastFourierOp(dim=(-2, -1)).H
    denoised = patch_based_denoising(
        image,
        dictionary_op,
        patch_dim=(-2, -1),
        patch_size=patch_size,
        stride=stride,
        regularization_weight=0.0,
    )
    assert not denoised.isnan().any()
    torch.testing.assert_close(denoised, image)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ('image_device', 'dictionary_device'),
    list(itertools.product(('cpu', 'cuda'), repeat=2)),
)
def test_different_device_combinations(idata_single_coil: IData, image_device: str, dictionary_device: str) -> None:
    """Test that the noisy image determines the device to run the algorithm on."""
    rng = RandomGenerator(seed=0)
    noisy = IData(idata_single_coil.data + rng.rand_like(idata_single_coil.data), idata_single_coil.header).to(
        image_device
    )

    dictionary = rng.complex64_tensor(size=(16, 8, 8))
    dictionary_op = SynthesisDictionaryOp(dictionary, dim=(-2, -1)).to(dictionary_device)

    denoised = patch_based_denoising(
        noisy,
        dictionary_op,
        patch_dim=(-2, -1),
        patch_size=(8, 8),
        stride=(6, 6),
        regularization_weight=0.0,
        max_iterations=1,
    )

    if noisy.is_cuda:
        assert denoised.is_cuda
    else:
        assert not denoised.is_cuda
