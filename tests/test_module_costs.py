import logging

import pypulseqpp as pp
import pytest
from _host import LIMITS

from pulserver import _plugins
from pulserver.design import _costs, load_sequence_plugin
from pulserver.host import _service as service

COSTS_LOGGER = "pulserver.design._costs"


def _logged_costs(caplog, plugin, values):
    design = service.design_system(LIMITS)
    scanner = load_sequence_plugin(_plugins.SEQUENCES / f"{plugin}.py")
    with caplog.at_level(logging.INFO, logger=COSTS_LOGGER):
        validation, _, _ = scanner._evaluated(design, values)
    assert validation.valid, validation.info
    lines = [r.getMessage().split() for r in caplog.records if r.name == COSTS_LOGGER]
    return {(line[3], line[4]): dict(f.split("=") for f in line[5:]) for line in lines}


def test_an_evaluation_logs_no_module_costs_unless_asked(caplog, monkeypatch):
    monkeypatch.delenv(_costs.VARIABLE, raising=False)
    assert _logged_costs(caplog, "gre2d", {"nx": 64, "ny": 64}) == {}


def test_an_evaluation_logs_the_rf_and_each_subsequence_by_module_role(
    caplog, monkeypatch
):
    monkeypatch.setenv(_costs.VARIABLE, "1")
    costs = _logged_costs(caplog, "gre2d", {"nx": 64, "ny": 64})
    assert set(costs) == {
        ("rf", "SpatialSelectiveExcitation"),
        ("main", "SpatialSelectiveExcitation"),
        ("main", "LineReadout2D"),
    }
    assert float(costs["rf", "SpatialSelectiveExcitation"]["rf_energy"]) > 0
    readout = [
        float(g) for g in costs["main", "LineReadout2D"]["grad_energy"].split(",")
    ]
    assert readout[0] > 0


def test_a_prescan_subsequence_is_costed_on_its_own(caplog, monkeypatch):
    monkeypatch.setenv(_costs.VARIABLE, "1")
    costs = _logged_costs(caplog, "epi2d", {})
    names = {name for name, _ in costs}
    assert {"rf", "main", "calibration"} <= names
    calibration = costs["calibration", "EpiReadout2D"]
    main = costs["main", "EpiReadout2D"]
    assert float(calibration["period"]) < float(main["period"])


def test_the_heaviest_repetition_is_the_one_of_most_gradient_energy():
    system = pp.Opts()
    sequence = pp.Sequence(system)
    for area in (100, 1000, 500):
        sequence.add_block(
            pp.make_trapezoid("x", area=area, duration=2e-3, system=system)
        )
        sequence.add_block(pp.make_delay(1e-3))
    costs = _costs._heaviest(sequence, [])
    heaviest = pp.module_costs(sequence, [], block_range=(3, 4))
    assert costs[None].grad_energy == pytest.approx(heaviest[None].grad_energy)


def test_the_rf_of_a_role_counts_every_instance_of_the_layout(caplog, monkeypatch):
    """An inversion shot plays one inversion and an excitation per line: the excitations add up."""
    monkeypatch.setenv(_costs.VARIABLE, "1")
    costs = _logged_costs(caplog, "mprage3d", {"nx": 64, "ny": 64, "nslices": 32})
    inversion = costs["rf", "InversionPreparation"]
    excitation = costs["rf", "SpatialSelectiveExcitation"]
    assert float(inversion["rf_time"]) == 1
    assert float(excitation["rf_time"]) > 1
