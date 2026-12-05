"""Receive-field intensity correction: what it flattens, what it keeps and when it stands aside."""

import sys
from types import SimpleNamespace

import ismrmrd.xsd
import numpy as np
import pytest

from pulserver.recon import ReconResult, _correct
from pulserver.recon._correct import INTENSITY_CORRECTION, IntensityCorrection, _stated

pytest.importorskip("SimpleITK")
pytest.importorskip("bartorch.tools")

HEADER_XML = """<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
  <experimentalConditions><H1resonanceFrequency_Hz>63500000</H1resonanceFrequency_Hz></experimentalConditions>
  <encoding>
    <encodedSpace><matrixSize><x>16</x><y>16</y><z>1</z></matrixSize><fieldOfView_mm><x>240</x><y>240</y><z>5</z></fieldOfView_mm></encodedSpace>
    <reconSpace><matrixSize><x>16</x><y>16</y><z>1</z></matrixSize><fieldOfView_mm><x>240</x><y>240</y><z>5</z></fieldOfView_mm></reconSpace>
    <encodingLimits/>
    <trajectory>cartesian</trajectory>
  </encoding>{parameters}
</ismrmrdHeader>
"""


def header(value=None):
    """A header stating ``IntensityCorrection`` as ``value``, or not at all."""
    parameters = (
        ""
        if value is None
        else (
            "\n  <userParameters><userParameterString>"
            f"<name>{INTENSITY_CORRECTION}</name><value>{value}</value>"
            "</userParameterString></userParameters>"
        )
    )
    return ismrmrd.xsd.CreateFromDocument(HEADER_XML.format(parameters=parameters))


def unit(**counters):
    return SimpleNamespace(counters=counters)


def shaded_cylinder(n=32):
    """A uniform cylinder ``(n, n, n)``, its shading centre-bright, and its mask."""
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n),) * 3, indexing="ij")
    inside = (x**2 + y**2 < 0.7) & (np.abs(z) < 0.8)
    shading = np.exp(-0.8 * (x**2 + y**2 + z**2))
    return inside * shading, inside


def spread(image, inside):
    """Coefficient of variation of ``image`` over ``inside``."""
    return float(np.std(image[inside]) / np.mean(image[inside]))


def test_a_shaded_uniform_object_is_flattened_and_keeps_its_mean():
    image, inside = shaded_cylinder()

    corrected = IntensityCorrection()(
        ReconResult(image.astype(np.float32)), unit()
    ).data

    assert spread(corrected, inside) < 0.25 * spread(image, inside)
    assert np.mean(corrected[inside]) == pytest.approx(np.mean(image[inside]), rel=0.1)


def vials_in_a_bath(n=96, depth=48):
    """Four vials of different intensity in a uniform bath, ``(depth, n, n)``, unshaded, and the mask of each vial's core and of the bath."""
    z, y, x = np.meshgrid(
        np.arange(depth) - depth / 2, *(np.arange(n) - n / 2,) * 2, indexing="ij"
    )
    radius = n / 32
    bath = (y**2 + x**2 < (14 * radius) ** 2) & (np.abs(z) < 0.45 * depth)
    image = np.where(bath, 0.7, 0.0)
    cores = []
    for (cy, cx), value in zip(
        [(-8, -8), (-8, 8), (8, -8), (8, 8)], [1.0, 0.5, 0.8, 0.3], strict=True
    ):
        vial = (
            (y - cy * radius) ** 2 + (x - cx * radius) ** 2 < (3 * radius) ** 2
        ) & bath
        image[vial] = value
        cores.append(
            ((y - cy * radius) ** 2 + (x - cx * radius) ** 2 < (2 * radius) ** 2)
            & (np.abs(z) < depth / 3)
        )
    rest = bath & ~np.any(cores, axis=0) & (np.abs(z) < depth / 3)
    noise = 0.005 * np.random.default_rng(0).standard_normal(image.shape)
    return np.abs(image + noise).astype(np.float32), cores, rest


def test_separate_compartments_keep_their_intensity_ratios_at_two_fitting_levels():
    image, cores, bath = vials_in_a_bath()

    corrected = IntensityCorrection(levels=2)(ReconResult(image), unit()).data

    for core in cores:
        before = image[core].mean() / image[bath].mean()
        after = corrected[core].mean() / corrected[bath].mean()
        assert after == pytest.approx(before, rel=0.03)


def test_the_magnitude_is_divided_and_the_real_and_imaginary_images_are_sent_as_reconstructed():
    magnitude, inside = shaded_cylinder()
    x = np.linspace(-1, 1, magnitude.shape[-1])
    image = (magnitude * np.exp(1j * 2.0 * x)).astype(np.complex64)
    results = [
        ReconResult(np.abs(image)),
        ReconResult(image.real, series_index=1, image_type="real"),
        ReconResult(image.imag, series_index=2, image_type="imaginary"),
    ]

    out = IntensityCorrection()(results, unit())

    assert spread(out[0].data, inside) < 0.25 * spread(np.abs(image), inside)
    assert out[0].attributes["ImageProcessingHistory"][-1] == "N4"
    assert out[1] is results[1] and out[2] is results[2]


def test_later_contrasts_and_repetitions_of_a_slice_share_its_first_field():
    image, inside = shaded_cylinder()
    correction = IntensityCorrection()
    first = correction(ReconResult(image.astype(np.float32)), unit(slice=0)).data
    later = correction(
        ReconResult(0.5 * image.astype(np.float32)), unit(slice=0, repetition=3)
    ).data

    np.testing.assert_allclose(later[inside], 0.5 * first[inside], rtol=1e-5)
    assert len(correction.fields) == 1
    correction(ReconResult(image.astype(np.float32)), unit(slice=1))
    assert len(correction.fields) == 2


def test_a_plane_is_corrected_in_two_dimensions():
    image, inside = shaded_cylinder()
    plane = image[16:17].astype(np.float32)

    corrected = IntensityCorrection()(ReconResult(plane), unit()).data

    assert corrected.shape == plane.shape
    assert spread(corrected, inside[16:17]) < 0.5 * spread(plane, inside[16:17])


def test_each_band_of_a_multiband_unit_takes_a_field_of_its_own():
    """Two planes far apart stacked as one unit: fitted as a volume of two voxels' depth, N4 failed and no band was corrected."""
    image, _ = shaded_cylinder()
    bands = np.stack([image[10], 0.5 * image[22] ** 2]).astype(np.float32)

    out = IntensityCorrection()(ReconResult(bands), unit(slice=0), by_plane=True)

    assert out.attributes["ImageProcessingHistory"][-1] == "N4"
    for band in range(2):
        field = _correct.receive_field(bands[band])
        np.testing.assert_allclose(out.data[band], bands[band] / field, rtol=1e-5)


@pytest.mark.parametrize(
    "result",
    [
        ReconResult(np.ones((2, 3, 4, 5), np.float32)),
        ReconResult(np.ones((8, 8), np.float32), image_type="phase"),
        ReconResult(np.zeros((32, 32), np.float32)),
        None,
    ],
    ids=["four-dimensional", "phase-only", "empty", "no-image"],
)
def test_what_cannot_be_corrected_is_returned_as_it_stands(result):
    assert IntensityCorrection()(result, unit()) is result


def test_without_simpleitk_the_images_are_sent_uncorrected_and_the_log_says_why(
    monkeypatch, caplog
):
    monkeypatch.setitem(sys.modules, "SimpleITK", None)
    result = ReconResult(shaded_cylinder()[0].astype(np.float32))

    with caplog.at_level("WARNING", logger="pulserver.recon"):
        assert IntensityCorrection()(result, unit()) is result
    assert "not intensity corrected" in caplog.text


def test_a_failing_estimate_sends_the_images_uncorrected_and_the_log_says_why(
    monkeypatch, caplog
):
    def failing(magnitude, levels):
        raise RuntimeError("N4 diverged")

    monkeypatch.setattr(_correct, "receive_field", failing)
    result = ReconResult(shaded_cylinder()[0].astype(np.float32))

    with caplog.at_level("ERROR", logger="pulserver.recon"):
        assert IntensityCorrection()(result, unit()) is result
    assert "N4 diverged" in caplog.text


@pytest.mark.parametrize(
    ("value", "default", "stated"),
    [
        (None, True, True),
        (None, False, False),
        ("0", True, False),
        ("0.0", True, False),
        ("1", False, True),
        ("on", False, True),
        ("Off", True, False),
        ("false", True, False),
        ("no", True, False),
        ("yes", False, True),
        ("maybe", True, True),
    ],
)
def test_the_recon_parameter_overrides_the_plugins_default(value, default, stated):
    assert _stated(header(value), INTENSITY_CORRECTION, default) is stated


@pytest.mark.parametrize(
    ("value", "levels"),
    [
        (None, 4),
        ("2", 2),
        ("3.0", 3),
        ("0", 1),
        ("7", 4),
        ("2.7", 4),
        ("inf", 4),
        ("1e400", 4),
        ("many", 4),
    ],
)
def test_the_fitting_levels_are_those_the_header_states_else_four(value, levels):
    from types import SimpleNamespace

    from pulserver.recon import Corrections

    strings = (
        []
        if value is None
        else [SimpleNamespace(name="IntensityCorrectionLevels", value=value)]
    )
    head = SimpleNamespace(
        userParameters=SimpleNamespace(
            userParameterLong=[], userParameterDouble=[], userParameterString=strings
        )
    )

    assert Corrections(head).intensity.levels == levels


def vials_in_air(n=64):
    """Seven small vials of different intensity in air, ``(n, n, n)``."""
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n),) * 3, indexing="ij")
    image = np.zeros((n, n, n), np.float32)
    for index, angle in enumerate(2 * np.pi * np.arange(7) / 7):
        vial = (x - 0.5 * np.cos(angle)) ** 2 + (y - 0.5 * np.sin(angle)) ** 2 < 0.01
        image[vial & (np.abs(z) < 0.5)] = 0.3 + 0.1 * index
    return image


def shaded_object(n=96, fov_mm=320.0):
    """A centre-bright ellipsoid of 120 x 120 x 100 mm in a ``fov_mm`` field of view, ``(n, n, n)``: a few per cent of the image."""
    axis = (np.arange(n) - n / 2) * fov_mm / n
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    inside = (x / 60) ** 2 + (y / 60) ** 2 + (z / 50) ** 2 < 1
    shading = np.exp(-((x / 45) ** 2 + (y / 45) ** 2 + (z / 45) ** 2))
    return (inside * (0.3 + shading)).astype(np.float32), inside


def test_vials_in_air_are_sent_uncorrected():
    image = vials_in_air()
    result = ReconResult(image)

    assert IntensityCorrection()(result, unit()) is result


def test_a_shaded_object_a_few_per_cent_of_a_wide_field_of_view_is_corrected():
    image, inside = shaded_object()
    assert 0.01 < inside.mean() < 0.05

    corrected = IntensityCorrection()(ReconResult(image), unit())

    assert corrected.attributes["ImageProcessingHistory"][-1] == "N4"
    assert spread(corrected.data, inside) < 0.5 * spread(image, inside)


def test_a_prescribed_field_divides_every_image_of_its_slice_in_place_of_n4():
    image = np.zeros((48, 48), dtype=np.float32)
    image[8:40, 8:40] = 1.0
    image[20:28, 20:28] = 0.05
    field = np.linspace(0.5, 1.5, 48, dtype=np.float32)[None, :].repeat(48, axis=0)
    correction = IntensityCorrection()
    correction.prescribe(3, field)

    for counters in ({"slice": 3, "set": 0}, {"slice": 3, "set": 1}):
        result = correction(ReconResult(image * field), unit(**counters))
        np.testing.assert_allclose(result.data, image, rtol=1e-5, atol=1e-6)
    other = correction(ReconResult(image * field), unit(slice=4, set=0))
    assert not np.allclose(other.data, image, atol=1e-3)


def test_a_body_coil_image_gives_an_array_receive_field_steeper_than_n4_finds():
    """A close array's field rises several fold to the edge of the head; N4 in the array image alone mistakes that for anatomy."""
    y, x = np.mgrid[-1:1:96j, -1:1:96j]
    head = (x**2 + y**2) < 0.8**2
    anatomy = np.where(
        head, 1.0 + 0.5 * ((np.hypot(x, y) < 0.25) | (abs(x) < 0.05)), 0.0
    )
    field = 1.0 + 4.0 * (x**2 + y**2)
    array = anatomy * field

    measured = _correct.body_coil_receive_field(array, anatomy)
    alone = _correct.receive_field(array, _correct.CALIBRATION_FIELD_LEVELS)

    inside = head & (np.hypot(x, y) < 0.7)

    def flatness(estimate):
        flattened = array[inside] / estimate[inside] / anatomy[inside]
        return flattened.std() / flattened.mean()

    assert flatness(measured) < 0.1
    assert flatness(measured) < 0.5 * flatness(alone)


def test_a_body_coil_field_follows_a_steep_array_field_across_a_dark_skull_and_a_bright_scalp():
    """A helmet's field rises about sevenfold from the brain's centre to the scalp, and a calibration resolves the skull and scalp coarsely: the ratio's edges must not pull the field inside the brain."""
    import torch
    from bartorch import fft

    rng = np.random.default_rng(0)
    y, x = np.mgrid[-1:1:128j, -1:1:128j]
    r = np.hypot(x, y)
    anatomy = np.select([r < 0.6, r < 0.68, r < 0.78], [1.0, 0.05, 2.5], 0.0)
    anatomy = anatomy * (1.0 + 0.3 * (abs(x) < 0.05))

    def calibration(image):
        kspace = fft(torch.from_numpy(image.astype(np.complex64)), (0, 1))
        kspace[:40] = 0
        kspace[88:] = 0
        return fft(kspace, (0, 1), inverse=True).abs().numpy()

    field = 0.4 + 4.0 * r**2
    array = calibration(anatomy * field) + 0.01 * rng.standard_normal(r.shape)
    body = calibration(anatomy) + 0.01 * rng.standard_normal(r.shape)

    measured = _correct.body_coil_receive_field(array, body)

    brain = r < 0.55
    flattened = array[brain] / measured[brain] / calibration(anatomy)[brain]
    assert flattened.std() / flattened.mean() < 0.1
