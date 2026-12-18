"""Public plugin return types and calibration helpers."""

import pypulseqpp as pp

from pulserver import protocol as protocol_api
from pulserver import recon
from pulserver.design import Float, SequencePlugin, load_sequence_plugin


def test_the_protocol_listing_and_validation_have_public_types():
    class Delay(SequencePlugin):
        protocol = {
            protocol_api.UIParam.TE: Float(
                "te", default=8.0, unit="ms", scale=1e-3, range_min=1.0, range_max=80.0
            )
        }

        def generate(self, system, request):
            sequence = pp.Sequence(system)
            sequence.add_block(pp.make_delay(request.arguments["te"]))
            return sequence

    plugin = Delay()
    key = protocol_api.UIParam.TE
    entry = plugin.listing()[key]
    assert isinstance(entry, protocol_api.Parameter)
    assert isinstance(entry.kind, protocol_api.Kind)
    assert isinstance(entry.mode, protocol_api.InputMode)
    result = plugin.validate(pp.Opts(), {key: 5000})
    assert isinstance(result, protocol_api.Validation)
    assert isinstance(result.display, protocol_api.Display)
    assert result.valid


def test_a_sequence_plugin_can_be_loaded_from_a_string_path_and_return_a_tuple(
    tmp_path,
):
    source = tmp_path / "delay.py"
    source.write_text(
        """import pypulseqpp as pp
from pulserver.design import SequencePlugin


class Delay(SequencePlugin):
    def generate(self, system, request):
        prescan = pp.Sequence(system)
        main = pp.Sequence(system)
        for sequence in (prescan, main):
            sequence.add_block(pp.make_delay(0.01))
        return prescan, main
"""
    )
    plugin = load_sequence_plugin(str(source))
    validation, paths = plugin.design(pp.Opts(), {}, tmp_path)
    assert isinstance(validation, protocol_api.Validation)
    assert validation.valid
    assert len(paths) == 2


def test_calibration_records_and_stack_estimation_are_public():
    context = recon.ReconContext.offline()
    assert "CoilSensitivities" in recon.__all__
    assert isinstance(recon.CoilSensitivities, type)
    assert recon.volume_coil_maps(context, [], estimate=None) is None
