"""Image-local DICOM parameters for a mixed-contrast MRD stream."""

import ismrmrd
import numpy as np
import pytest

from pulserver.recon._runtime.mrd2dicom import MrdDicomBuilder


def _builder():
    xsd = ismrmrd.xsd
    header = xsd.ismrmrdHeader(
        experimentalConditions=xsd.experimentalConditionsType(
            H1resonanceFrequency_Hz=127_732_000
        ),
        sequenceParameters=xsd.sequenceParametersType(
            TR=[3850.0], TE=[67.2], TI=[580.0], flipAngle_deg=[90.0]
        ),
        userParameters=xsd.userParametersType(
            userParameterString=[
                xsd.userParameterStringType(
                    name="diffusion_table", value="0 0 0 0\n1 0 0 1000"
                )
            ]
        ),
    )
    return MrdDicomBuilder(header)


def _image(series, repetition, meta):
    image = ismrmrd.Image.from_array(
        np.ones((8, 8), np.float32), field_of_view=(240, 240, 4)
    )
    image.image_series_index = series
    image.repetition = repetition
    image.read_dir[:] = (1, 0, 0)
    image.phase_dir[:] = (0, 1, 0)
    image.slice_dir[:] = (0, 0, 1)
    image.attribute_string = ismrmrd.Meta(meta).serialize()
    return image


def test_image_parameters_override_header_and_diffusion_series_conventions():
    builder = _builder()
    trace = builder(
        _image(
            2,
            0,
            {
                "DiffusionDirectionality": "ISOTROPIC",
                "DiffusionBValue": "1000",
                "OmitSequenceParameters": ["InversionTime"],
            },
        )
    ).dset
    assert trace.DiffusionBValue == 1000
    assert trace.DiffusionDirectionality == "ISOTROPIC"
    assert "DiffusionGradientOrientation" not in trace
    assert "InversionTime" not in trace

    # Series 3 conventionally means trace; an explicit ADC/structural image
    # must not acquire a diffusion shell or the scan-wide inversion time.
    structural = builder(
        _image(
            3,
            1,
            {
                "DiffusionDirectionality": "NONE",
                "RepetitionTime": "1062",
                "EchoTime": "25",
                "OmitSequenceParameters": ["InversionTime"],
                "FlipAngle": "30",
            },
        )
    ).dset
    assert structural.RepetitionTime == 1062
    assert structural.EchoTime == 25
    assert structural.FlipAngle == 30
    for keyword in (
        "InversionTime",
        "DiffusionBValue",
        "DiffusionDirectionality",
        "DiffusionGradientOrientation",
    ):
        assert keyword not in structural


def test_unspecified_image_metadata_preserves_existing_defaults():
    builder = _builder()
    expected = builder(_image(3, 1, {})).dset
    assert expected.DiffusionDirectionality == "ISOTROPIC"
    assert expected.DiffusionBValue == 1000
    assert expected.RepetitionTime == 3850
    assert expected.EchoTime == 67.2
    assert expected.InversionTime == 580
    assert expected.FlipAngle == 90
    directional = builder(_image(2, 1, {})).dset
    assert directional.DiffusionGradientOrientation == [1, 0, 0]
    assert directional.DiffusionDirectionality == "DIRECTIONAL"


def test_invalid_explicit_diffusion_metadata_fails():
    with pytest.raises(ValueError, match="nonnegative b-value"):
        _builder()(_image(2, 0, {"DiffusionDirectionality": "ISOTROPIC"}))


def test_explicit_directional_gradient_is_already_in_patient_frame():
    ds = _builder()(
        _image(
            2,
            0,
            {
                "DiffusionDirectionality": "DIRECTIONAL",
                "DiffusionBValue": "1000",
                "DiffusionGradientOrientation": ["0", "1", "0"],
            },
        )
    ).dset
    assert ds.DiffusionDirectionality == "DIRECTIONAL"
    assert ds.DiffusionGradientOrientation == [0, 1, 0]
