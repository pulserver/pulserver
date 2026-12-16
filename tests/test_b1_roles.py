import numpy as np
import pypulseqpp as pp
import pytest
from pypulseqpp import sequences

from pulserver import _plugins
from pulserver.design import load_sequence_plugin
from pulserver.host import _b1_roles
from pulserver.host import _service as service
from pulserver.protocol import TEPreset, TRPreset, UIParam
from pulserver.protocol._wire import PROTOCOL_BEGIN, PROTOCOL_END

COIL = {
    "B0": 7.0,
    "max_grad": 100.0,
    "grad_unit": "mT/m",
    "max_slew": 200.0,
    "slew_unit": "T/m/s",
    "rf_raster_time": 2e-6,
    "grad_raster_time": 4e-6,
    "adc_raster_time": 2e-6,
    "block_duration_raster": 4e-6,
    "max_b1": 25.0,
    "b1_unit": "uT",
    "rf_dead_time": 100e-6,
    "rf_ringdown_time": 30e-6,
    "adc_dead_time": 20e-6,
}
SHORTEST = {UIParam.TE: TEPreset.MINIMUM, UIParam.TR: TRPreset.MINIMUM}
SPIN_ECHO = _b1_roles.Plan(
    slack={"SpatialSelectiveExcitation": 8.0},
    critical=("SpatialSelectiveRefocusing",),
    share=0.2,
    rest_peak=24.0,
)
FAT_SAT_ONLY = _b1_roles.Plan({"FatSaturation": 8.0}, (), 1.0)


@pytest.mark.parametrize("plan", [SPIN_ECHO, FAT_SAT_ONLY])
def test_every_role_peak_falls_with_the_scan_wide_peak_to_the_floor_of_its_own(plan):
    path = [_b1_roles.caps(plan, b1, 25.0, 0.5) for b1 in np.linspace(25.0, 12.5, 51)]
    slack = np.asarray([[caps[role] for role in plan.slack] for caps, _ in path])
    rest = np.asarray([cap for _, cap in path])
    assert np.all(np.diff(slack, axis=0) <= 1e-12)
    assert np.all(np.diff(rest) <= 1e-12)
    assert slack[0] == pytest.approx(list(plan.slack.values()))
    assert slack[-1] == pytest.approx([0.5 * p for p in plan.slack.values()])
    assert rest[-1] == pytest.approx(12.5)


def test_the_slack_roles_reach_their_floor_before_the_critical_roles_move():
    full, floor = 25.0, 0.5
    turn = full - SPIN_ECHO.share * (1 - floor) * full
    slack, rest = _b1_roles.caps(SPIN_ECHO, turn, full, floor)
    assert slack["SpatialSelectiveExcitation"] == pytest.approx(4.0)
    assert rest == pytest.approx(SPIN_ECHO.rest_peak)
    slack, rest = _b1_roles.caps(SPIN_ECHO, 20.0, full, floor)
    assert slack["SpatialSelectiveExcitation"] == pytest.approx(4.0)
    assert 12.5 < rest < SPIN_ECHO.rest_peak


def test_with_only_slack_roles_the_rest_takes_the_scan_wide_peak_b1():
    slack, rest = _b1_roles.caps(FAT_SAT_ONLY, 18.75, 25.0, 0.5)
    assert slack == pytest.approx({"FatSaturation": 6.0})
    assert rest == 18.75


@pytest.mark.parametrize("b1", [24.75, 22.0, 18.0, 12.5])
def test_the_rest_is_never_capped_below_the_scan_wide_peak_b1(b1):
    """Its cap also bounds prescan pulses the evaluation does not play."""
    quiet_rest = _b1_roles.Plan(
        {"FatSaturation": 3.06},
        ("SpatialSelectiveExcitation",),
        share=0.59,
        rest_peak=6.66,
    )
    for plan in (quiet_rest, SPIN_ECHO):
        _, rest = _b1_roles.caps(plan, b1, 25.0, 0.5)
        assert rest >= b1


@pytest.mark.parametrize(
    "limits",
    [
        {**COIL, "design_max_b1": 20.0},
        {**COIL, "design_max_b1": 25.0, "design_b1_by_role": 0.5},
        {**COIL, "design_b1_by_role": 0.5},
    ],
)
def test_the_peak_b1_stays_scan_wide_without_the_switch_or_a_derated_peak(limits):
    def planned():
        raise AssertionError("no plan is needed")

    assert _b1_roles.split(limits, planned) == limits


def test_a_hand_written_role_ceiling_below_the_split_is_kept():
    limits = {
        **COIL,
        "design_max_b1": 22.0,
        "design_b1_by_role": 0.5,
        "design_module_SpatialSelectiveExcitation_max_b1": 10.0,
    }
    split = _b1_roles.split(limits, lambda: SPIN_ECHO)
    assert split["design_module_SpatialSelectiveExcitation_max_b1"] == pytest.approx(
        _b1_roles.caps(SPIN_ECHO, 22.0, 25.0, 0.5)[0]["SpatialSelectiveExcitation"]
    )
    assert split["design_max_b1"] == pytest.approx(
        _b1_roles.caps(SPIN_ECHO, 22.0, 25.0, 0.5)[1]
    )
    kept = {**limits, "design_module_SpatialSelectiveExcitation_max_b1": 2.0}
    split = _b1_roles.split(kept, lambda: SPIN_ECHO)
    assert split["design_module_SpatialSelectiveExcitation_max_b1"] == 2.0


def test_the_floor_of_the_split_must_lie_in_the_unit_interval():
    with pytest.raises(ValueError, match="design_b1_by_role"):
        service.split_limits({**COIL, "design_b1_by_role": 1.5})


TYPED = {UIParam.TE: 60000, UIParam.TR: 3000000}


def _plan(plugin, request=SHORTEST):
    scanner = load_sequence_plugin(_plugins.SEQUENCES / f"{plugin}.py")
    limits = {**COIL, "design_b1_by_role": 0.5}
    return scanner, _b1_roles.plan(scanner, limits, request, None, False)


def _rf_peaks(scanner, limits, request):
    with sequences.record_modules() as modules:
        validation, _, _ = scanner._evaluated(service.design_system(limits), request)
    assert validation.valid, validation.info
    peaks = {}
    for module in modules:
        borrowed = {id(event) for event in module._borrowed}
        for event in module._played.values():
            if getattr(event, "type", None) == "rf" and id(event) not in borrowed:
                peak = np.abs(event.signal).max() / pp.Opts().gamma * 1e6
                peaks[module.role] = max(peaks.get(module.role, 0.0), peak)
    return validation, peaks


def test_an_epi_at_a_typed_tr_lengthens_its_fat_saturation_before_its_excitation():
    request = {UIParam.TE: TEPreset.MINIMUM, UIParam.TR: 3000000}
    scanner, plan = _plan("epi2d", request)
    assert set(plan.slack) == {"FatSaturation"}
    assert plan.critical == ("SpatialSelectiveExcitation",)
    limits = {**COIL, "design_b1_by_role": 0.5, "design_max_b1": 23.0}
    wide, wide_peaks = _rf_peaks(scanner, {**COIL, "design_max_b1": 23.0}, request)
    split, split_peaks = _rf_peaks(
        scanner, _b1_roles.split(limits, lambda: plan), request
    )
    assert split_peaks["FatSaturation"] < wide_peaks["FatSaturation"]
    assert split_peaks["SpatialSelectiveExcitation"] == pytest.approx(
        wide_peaks["SpatialSelectiveExcitation"]
    )
    for key in (UIParam.TE, UIParam.TR):
        assert split.values[key] == pytest.approx(wide.values[key])


def test_pulses_that_set_the_shortest_te_are_critical_and_keep_the_peak_scan_wide():
    _, plan = _plan("se2d")
    assert not plan.slack
    assert set(plan.critical) == {
        "SpatialSelectiveExcitation",
        "SpatialSelectiveRefocusing",
    }
    limits = {**COIL, "design_b1_by_role": 0.5, "design_max_b1": 20.0}
    assert _b1_roles.split(limits, lambda: plan) == limits


def test_a_spin_echo_at_a_typed_te_lowers_every_pulse_by_its_own_share():
    scanner, plan = _plan("se2d", TYPED)
    assert set(plan.slack) == {
        "SpatialSelectiveExcitation",
        "SpatialSelectiveRefocusing",
    }
    limits = {**COIL, "design_b1_by_role": 0.5, "design_max_b1": 23.0}
    wide, wide_peaks = _rf_peaks(scanner, {**COIL, "design_max_b1": 23.0}, TYPED)
    split, split_peaks = _rf_peaks(
        scanner, _b1_roles.split(limits, lambda: plan), TYPED
    )
    excitation = "SpatialSelectiveExcitation"
    assert split_peaks[excitation] < wide_peaks[excitation]
    for key in (UIParam.TE, UIParam.TR):
        assert split.values[key] == pytest.approx(wide.values[key], rel=1e-3)


def test_a_design_call_splits_a_derated_peak_b1_once_per_request(monkeypatch):
    variant = service._variant(_plugins.SEQUENCES, "se2d")
    planned = []
    real = _b1_roles.plan
    monkeypatch.setattr(
        _b1_roles, "plan", lambda *args: planned.append(1) or real(*args)
    )
    monkeypatch.setattr(service, "_PLANS", {})
    limits = {**COIL, "design_b1_by_role": 0.5}
    for b1 in (23.0, 20.0):
        split = service._by_role(variant, {**limits, "design_max_b1": b1}, TYPED, None)
        assert split["design_module_SpatialSelectiveExcitation_max_b1"] < 8.6
    assert len(planned) == 1
    assert service._by_role(variant, COIL, TYPED, None) == COIL


def test_a_validation_of_an_edited_request_takes_the_last_plan_of_its_variant(
    monkeypatch,
):
    variant = service._variant(_plugins.SEQUENCES, "se2d")
    planned = []
    real = _b1_roles.plan
    monkeypatch.setattr(
        _b1_roles, "plan", lambda *args: planned.append(1) or real(*args)
    )
    monkeypatch.setattr(service, "_PLANS", {})
    monkeypatch.setattr(service, "_LAST_PLANS", {})
    limits = {**COIL, "design_b1_by_role": 0.5, "design_max_b1": 23.0}
    edited = {**TYPED, UIParam.TE: 70000}
    first = service._by_role(variant, limits, TYPED, None, fresh=False)
    assert service._by_role(variant, limits, edited, None, fresh=False) == first
    assert len(planned) == 1
    service._by_role(variant, limits, edited, None)
    assert len(planned) == 2


def test_a_role_that_moves_any_reported_timing_but_the_scan_time_is_critical():
    class Reported:
        def __init__(self, te, ti=900000, ta=60e6):
            self.values = {UIParam.TE: te, UIParam.TR: 2500000, UIParam.PREP_TIME: ti}
            if ta is not None:
                self.values[UIParam.TA] = ta

    reference = _b1_roles._reported(Reported(4000))
    assert not _b1_roles._moved(reference, _b1_roles._reported(Reported(4002, ta=90e6)))
    assert _b1_roles._moved(reference, _b1_roles._reported(Reported(4000, ti=905000)))
    assert _b1_roles._moved(reference, _b1_roles._reported(Reported(4400, ta=None)))


def test_a_role_plan_reaches_the_later_calls_of_a_warm_server(monkeypatch):
    from pulserver.host import _memo

    variant = service._variant(_plugins.SEQUENCES, "se2d")
    planned = []
    real = _b1_roles.plan
    monkeypatch.setattr(
        _b1_roles, "plan", lambda *args: planned.append(1) or real(*args)
    )
    limits = {**COIL, "design_b1_by_role": 0.5, "design_max_b1": 23.0}
    edited = {**TYPED, UIParam.TE: 70000}
    _memo.start()
    try:
        calls = []
        for request, fresh in ((TYPED, True), (TYPED, True), (edited, False)):
            # Each call in a child of its own: nothing in memory carries over.
            monkeypatch.setattr(service, "_PLANS", {})
            monkeypatch.setattr(service, "_LAST_PLANS", {})
            calls.append(service._by_role(variant, limits, request, None, fresh=fresh))
    finally:
        _memo.stop()
    assert len(planned) == 1
    assert calls[0] == calls[1] == calls[2]
    assert calls[0]["design_module_SpatialSelectiveExcitation_max_b1"] < 8.6


def test_a_warming_validation_plans_its_own_request_over_the_last_plan(monkeypatch):
    variant = service._variant(_plugins.SEQUENCES, "se2d")
    planned = []
    real = _b1_roles.plan
    monkeypatch.setattr(
        _b1_roles, "plan", lambda *args: planned.append(args[2]) or real(*args)
    )
    monkeypatch.setattr(service, "_PLANS", {})
    monkeypatch.setattr(service, "_LAST_PLANS", {})
    limits = {**COIL, "design_b1_by_role": 0.5, "design_max_b1": 23.0}
    service._by_role(variant, limits, SHORTEST, None)
    service._by_role(variant, limits, TYPED, None, fresh=False)
    assert planned == [SHORTEST]
    lines = [f"{key.value}: {value}" for key, value in TYPED.items()]
    block = "\n".join([PROTOCOL_BEGIN, *lines, PROTOCOL_END]) + "\n"
    reply = service.validate(
        _plugins.SEQUENCES, "se2d", {**limits, "plan_b1_roles": 1}, block
    )
    assert reply.startswith("VALID"), reply
    assert len(planned) == 2
