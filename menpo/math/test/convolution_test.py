import numpy as np
import pytest

from menpo.math import log_gabor


def test_log_gabor_2d():
    image = np.random.RandomState(0).rand(16, 16)
    complex_conv, bandpass, S = log_gabor(image, num_scales=2, num_orientations=3)
    assert complex_conv.shape == (2, 3, 16, 16)
    assert np.iscomplexobj(complex_conv) and np.iscomplexobj(bandpass)
    assert np.all(np.isfinite(complex_conv))
    assert S.shape == (16, 16)


def test_log_gabor_3d():
    # np.complex, used to allocate the results, was removed in NumPy 1.24
    image = np.random.RandomState(0).rand(8, 8, 8)
    complex_conv, bandpass, S = log_gabor(
        image, num_scales=2, num_theta_orientations=2, num_phi_orientations=2
    )
    assert complex_conv.shape == (2, 2, 2, 8, 8, 8)
    assert np.all(np.isfinite(complex_conv))


def test_log_gabor_needs_2d_or_3d_arrays():
    with pytest.raises(ValueError):
        log_gabor(np.zeros(5))


def _radial_log_gabor(shape, wavelength, center_sigma=0.65):
    # the radial filter of one scale, on the frequencies of numpy.fft.fftn
    grid = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    radius = np.sqrt(sum(g**2 for g in grid))
    radius.flat[0] = 1.0
    f = np.exp(-(np.log(radius * wavelength) ** 2) / (2 * np.log(center_sigma) ** 2))
    f /= 1.0 + (radius / 0.45) ** 30
    f.flat[0] = 0.0
    return f


@pytest.mark.parametrize("shape", [(16, 16), (17, 15), (8, 8, 8), (9, 8, 7)])
def test_log_gabor_bandpass_is_the_radial_filter_on_the_fft_frequencies(shape):
    image = np.random.RandomState(1).rand(*shape) + 10
    kwargs = (
        {"num_orientations": 2}
        if len(shape) == 2
        else {"num_theta_orientations": 2, "num_phi_orientations": 2}
    )
    complex_conv, bandpass, _ = log_gabor(image, num_scales=2, **kwargs)
    image_fft = np.fft.fftn(image)
    for s, wavelength in enumerate((3, 6)):
        expected = np.fft.ifftn(image_fft * _radial_log_gabor(shape, wavelength))
        # a real, symmetric filter of a real image is real
        assert np.abs(bandpass[s].imag).max() < 1e-12
        np.testing.assert_allclose(bandpass[s], expected, atol=1e-12)
        # the filter removes the mean
        assert abs(bandpass[s].mean()) < 1e-12
    # each oriented filter is a real filter in the frequency domain, applied
    # with the forward and inverse transform of the same dimension
    for conv in complex_conv.reshape((-1,) + shape):
        transfer = np.fft.fftn(conv) / image_fft
        assert np.abs(transfer.imag).max() < 1e-10
        assert transfer.real.min() > -1e-10
