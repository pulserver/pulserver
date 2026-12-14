"""The limits a design call carries: scanner limits, conversion options and check limits."""

import cmath
import json
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest
from _host import LIMITS, SMALL, SMALLER, generate, value_block
from conftest import segments_off_their_instances
from pypulseqpp import safety

from pulserver import _plugins, ir
from pulserver.host import DesignStore, call
from pulserver.host._blocks import format_import
from pulserver.host._limits import check_limits, design_system, split_limits
from pulserver.mrd import read_chain
from pulserver.protocol import FOV_ROTATION, prescribed_rotation

SCANNER = {
    "max_grad": 40.0,
    "grad_unit": "mT/m",
    "max_slew": 150.0,
    "slew_unit": "T/m/s",
    "B0": 3.0,
}
SAFE = {
    "a1": 0.4,
    "a2": 0.1,
    "a3": 0.5,
    "tau1": 0.2,
    "tau2": 0.03,
    "tau3": 3.0,
    "stim_limit": 30.0,
    "g_scale": 0.35,
}


def _safe_model():
    return {f"pns_{axis}_{name}": v for axis in "xyz" for name, v in SAFE.items()}


def _rotation_entries(matrix, digits=6):
    return {
        name: float(f"{value:.{digits}g}")
        for name, value in zip(FOV_ROTATION, np.ravel(matrix), strict=True)
    }


def test_the_check_limits_are_read_apart_from_the_scanner_limits():
    limits = {
        **SCANNER,
        "pns_chronaxie": 360e-6,
        "pns_rheobase": 20.0,
        "pns_alpha": 0.324,
        "pns_limit": 0.8,
        "forbidden_band_10": "all 590 650",
        "forbidden_band_2": "x 1100 1200 5.5",
        "vop_file": "/data/vops.mat",
        "vop_drive_per_hz": "0.01 0.02",
        "vop_default_shim": "1 0 0.5 1.5",
        "vop_coil": "Head8Tx/8/0x1a2b3c4d",
        "vop_head_limit": "3.2",
        "vop_local_limit": "10",
        "adc_gap_us": 16,
        "ir_wave_max_samples": 262144,
        "ir_wave_raster_us": 4,
    }
    system, _, checked = split_limits(limits)
    assert system.max_grad == pytest.approx(40e-3 * system.gamma)
    assert checked == ir.CheckLimits(
        pns=safety.ChronaxieModel(360e-6, 20.0, 0.324),
        pns_limit=0.8,
        bands=(
            safety.ForbiddenBand("x", 1100.0, 1200.0, 5.5),
            safety.ForbiddenBand(None, 590.0, 650.0, 0.0),
        ),
        vops=Path("/data/vops.mat"),
        drive_per_hz=(0.01, 0.02),
        default_shim=(1 + 0j, cmath.rect(0.5, 1.5)),
        vop_coil="Head8Tx/8/0x1a2b3c4d",
        vop_head_limit=3.2,
        vop_local_limit=10.0,
        adc_gap=16e-6,
        wave_memory=262144 * 4e-6,
    )


def test_a_rheobase_per_axis_reaches_the_model_axis_by_axis():
    """A gradient coil whose axes stimulate differently says so per axis.

    Folded to one value the check costs every axis as the one that stimulates
    most, and refuses sequences the hardware plays.
    """
    _, _, checked = split_limits(
        {
            **SCANNER,
            "pns_chronaxie": 360e-6,
            "pns_rheobase": "20.0 22.5 18.0",
            "pns_alpha": "0.324 0.33 0.31",
        }
    )
    assert checked.pns == safety.ChronaxieModel(
        360e-6, (20.0, 22.5, 18.0), (0.324, 0.33, 0.31)
    )


def test_a_vop_file_alone_is_read_with_a_unit_drive_and_equal_weights():
    assert check_limits({"vop_file": "/data/vops.mat"}) == ir.CheckLimits(
        vops=Path("/data/vops.mat")
    )


def test_a_design_under_a_vop_file_carries_its_sar_ratios_in_the_cache(tmp_path):
    vops = tmp_path / "vops.npz"
    np.savez(vops, vops=np.ones((1, 1, 1)), global_matrix=np.full((1, 1), 0.5))
    system = pp.Opts(**SCANNER)
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(flip_angle=np.pi / 2, duration=1e-3, system=system)
    for _ in range(10):
        seq.add_block(rf)
        seq.add_block(pp.make_delay(9e-3))
    path = tmp_path / "sequence.seq"
    seq.write(path)
    store = DesignStore(tmp_path / "designs", "scan")
    status, reply = call(
        "import",
        limits={
            **SCANNER,
            "vop_file": str(vops),
            "vop_head_limit": 5.0,
            "vop_local_limit": 10.0,
        },
        block=format_import(path),
        store=store,
    )
    assert status == 0, reply
    stored = store.directory(reply.split()[1]) / "sequence.seq"
    (loaded,) = ir.summary(stored, system, cache_ext=".pseg")["subsequences"]
    # A 90 degree, 1 ms hard pulse deposits a quarter of the reference's
    # energy, whose local term the limits put at 1.
    assert loaded["vop_sar_ratio"] == pytest.approx(0.25)
    assert loaded["vop_global_sar_ratio"] == pytest.approx(0.25)


def test_an_acoustic_file_is_read_with_its_interval_in_seconds():
    limits = {"acoustic_file": "/data/coil.h5", "acoustic_interval_us": 30}
    assert check_limits(limits) == ir.CheckLimits(
        acoustic=Path("/data/coil.h5"), acoustic_interval=30e-6
    )


def _acoustic_file(path, gain_per_g_per_cm):
    import h5py

    with h5py.File(path, "w") as held:
        for axis in "XYZ":
            gain = gain_per_g_per_cm if axis == "Y" else 0.0
            held[f"{axis}_AXIS_TRANSFER_FUNCTION"] = np.stack(
                [np.full(8192, gain), np.zeros(8192)]
            )
    return path


def _lobes(tmp_path):
    system = pp.Opts(**SCANNER)
    seq = pp.Sequence(system)
    for sign in (1, -1) * 40:
        seq.add_block(
            pp.make_trapezoid(
                "x",
                amplitude=sign * 15e-3 * system.gamma,
                flat_time=3e-4,
                system=system,
            )
        )
    path = tmp_path / "sequence.seq"
    seq.write(path)
    return path


#: A quarter turn about z: logical x plays on physical y.
QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_a_design_under_an_acoustic_file_carries_its_levels_in_the_prescription_frame(
    tmp_path,
):
    response = _acoustic_file(tmp_path / "coil.h5", 0.01)
    path = _lobes(tmp_path)
    acoustic = {"acoustic_file": str(response), "acoustic_interval_us": 30}
    store = DesignStore(tmp_path / "designs", "scan")
    status, reply = call(
        "import",
        limits={**SCANNER, **acoustic},
        block=format_import(path, fov_rotation=QUARTER),
        store=store,
    )
    assert status == 0, reply
    stored = store.directory(reply.split()[1]) / "sequence.seq"
    system, _, checked = split_limits({**SCANNER, **acoustic})
    (loaded,) = ir.summary(stored, system, cache_ext=".pseg")["subsequences"]
    (expected,) = ir.spl_levels(path, system, checked, rotation=QUARTER)
    assert loaded["spl_peak_db"] == pytest.approx(expected.peak_db, abs=1e-4)
    assert loaded["spl_average_dba"] == pytest.approx(expected.average_dba, abs=1e-4)
    assert expected.peak_db > 0.0


def test_an_import_takes_the_sound_pressure_levels_once(tmp_path, monkeypatch):
    calls = []
    original = safety.check_spl
    monkeypatch.setattr(
        safety, "check_spl", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    response = _acoustic_file(tmp_path / "coil.h5", 0.01)
    status, reply = call(
        "import",
        limits={**SCANNER, "acoustic_file": str(response), "acoustic_interval_us": 30},
        block=format_import(_lobes(tmp_path), fov_rotation=QUARTER),
        store=DesignStore(tmp_path / "designs", "scan"),
    )
    assert status == 0, reply
    assert len(calls) == 1


def test_a_design_too_loud_under_an_acoustic_file_is_refused(tmp_path):
    response = _acoustic_file(tmp_path / "coil.h5", 100.0)
    store = DesignStore(tmp_path / "designs", "scan")
    status, reply = call(
        "import",
        limits={**SCANNER, "acoustic_file": str(response), "acoustic_interval_us": 30},
        block=format_import(_lobes(tmp_path), fov_rotation=QUARTER),
        store=store,
    )
    assert status != 0
    assert "sound pressure level" in reply


WAVE_MEMORY = {
    "ir_wave_max_samples": 4096,
    "ir_wave_raster_us": 4.0,
    "ir_wave_load_us_per_sample": 0.01,
    "ir_wave_headroom": 0.25,
    "ir_wave_slots": 3,
}


def test_the_waveform_memory_is_read_into_the_conversion_options():
    _, options, _ = split_limits({**SCANNER, **WAVE_MEMORY})
    assert options["wave_budget"] == ir.WaveBudget(4096, 4.0, 0.01, 0.25, 3)


SEGMENTS = {
    "segment_gap_us": 100,
    "segment_tail_us": 4,
    "segment_min_wait_us": 500,
    "segment_raster_us": 4,
}


def test_the_sequencer_timing_is_read_into_the_check_limits_and_the_conversion():
    _, options, checked = split_limits({**SCANNER, **SEGMENTS})
    assert checked.sequencer_timing == ir.SequencerTiming(100, 4, 500, 4)
    assert options["timing"] == checked.sequencer_timing
    _, options, checked = split_limits(SCANNER)
    assert checked.sequencer_timing is None
    assert "timing" not in options


def test_a_digital_outputs_busy_time_is_read_into_the_timing_and_is_none_when_left_out():
    _, _, checked = split_limits(
        {**SCANNER, **SEGMENTS, "segment_trigger_tail_us": 160}
    )
    assert checked.sequencer_timing.trigger_tail_us == 160
    _, _, checked = split_limits({**SCANNER, **SEGMENTS})
    assert checked.sequencer_timing.trigger_tail_us == 0


def test_a_sequencer_timing_without_its_gap_is_refused():
    with pytest.raises(ValueError, match="segment_gap_us"):
        split_limits({**SCANNER, "segment_tail_us": 4})


#: A sequencer that ends a segment early inside its quiet tail, the playout
#: clear of SSP events 248 us after an RF pulse and 250 us after a readout.
ENDS_EARLY = {
    **SEGMENTS,
    "segment_rf_tail_us": 248,
    "segment_adc_tail_us": 250,
    "segment_quiet_margin_us": 4,
}


def test_a_sequencer_that_ends_segments_early_asks_the_design_for_their_quiet_tail():
    design = design_system({**SCANNER, **ENDS_EARLY})
    assert (
        design.segment_dead_time + design.segment_ringdown_time,
        design.rf_ssp_clearance,
        design.adc_ssp_clearance,
    ) == (
        pytest.approx(108e-6),
        pytest.approx(248e-6),
        pytest.approx(250e-6),
    )
    quiet = design_system({**SCANNER, **SEGMENTS})
    assert quiet.segment_dead_time + quiet.segment_ringdown_time == 0.0


@pytest.mark.parametrize(
    "name",
    [
        "gre3d",
        "bssfp2d",
        "epi2d",
    ],
)
def test_a_shipped_sequence_at_its_shortest_tr_keeps_its_files_time_under_a_sequencer_gap(
    name, tmp_path
):
    """Its repetitions follow each other at once, each ending on the quiet tail."""
    limits = {
        **LIMITS,
        "rf_raster_time": 2e-6,
        "grad_raster_time": 4e-6,
        "adc_raster_time": 2e-6,
        "block_duration_raster": 4e-6,
        **ENDS_EARLY,
    }
    small = {**SMALL, **SMALLER.get(name, {})}
    store = DesignStore(tmp_path / "designs", "scan")
    design = generate(
        store,
        name,
        {key: value for key, value in small.items() if value is not None},
        limits=limits,
        plugins=_plugins.SEQUENCES,
    )
    manifest = json.loads((store.directory(design) / "manifest.json").read_text())
    assert manifest["played_time_s"] == manifest["blocks_time_s"] > 0.0
    assert segments_off_their_instances(store.directory(design) / "sequence.seq") == []


@pytest.mark.parametrize("nslices", [3, 8])
def test_a_shipped_cine_of_several_slices_converts_and_plays_its_files_time(
    nslices, tmp_path
):
    """Each slice is a prescan and a cine whose flip angle ramps up, so every cine's RF amplitude varies."""
    limits = {
        **LIMITS,
        "rf_raster_time": 2e-6,
        "grad_raster_time": 4e-6,
        "adc_raster_time": 2e-6,
        "block_duration_raster": 4e-6,
        **ENDS_EARLY,
    }
    store = DesignStore(tmp_path / "designs", "scan")
    design = generate(
        store,
        "bssfp2d",
        {**SMALL, **SMALLER["bssfp2d"], "nslices": nslices, "TR": -1},
        limits=limits,
        plugins=_plugins.SEQUENCES,
    )
    directory = store.directory(design)
    manifest = json.loads((directory / "manifest.json").read_text())
    chain = [sequence for _, sequence in read_chain(directory / "sequence.seq")]

    assert manifest["played_time_s"] == manifest["blocks_time_s"] > 0.0
    assert len(ir.heaviest_repetitions(chain, design_system(limits))) == len(chain)
    assert len(chain) == 2 * nslices


@pytest.mark.parametrize(
    "name, prescription",
    [
        ("fse3d", {"nslices": 8}),
        ("se2d", SMALL),
        ("mprage3d", {**SMALL, "nslices": 8}),
    ],
    ids=["fse3d", "se2d", "mprage3d"],
)
def test_a_shipped_sequence_at_its_shortest_tr_plays_each_segment_for_what_its_file_states(
    name, prescription, tmp_path
):
    """Each pure delay of a segment is defined at the length it waits, the closing one included."""
    limits = {
        **LIMITS,
        "rf_raster_time": 2e-6,
        "grad_raster_time": 4e-6,
        "adc_raster_time": 2e-6,
        "block_duration_raster": 4e-6,
        "design_rf_dead_time": 100e-6,
        **ENDS_EARLY,
    }
    store = DesignStore(tmp_path / "designs", "scan")
    design = generate(
        store,
        name,
        {**prescription, "TR": -1},
        limits=limits,
        plugins=_plugins.SEQUENCES,
    )
    directory = store.directory(design)
    manifest = json.loads((directory / "manifest.json").read_text())

    assert segments_off_their_instances(directory / "sequence.seq") == []
    assert manifest["played_time_s"] == manifest["blocks_time_s"] > 0.0


#: A sequencer that ends a segment early inside its quiet tail, the playout
#: busy 156 us after an RF pulse, 250 us after a readout and 164 us after a
#: digital output, for a site that follows motion-correction poses: the
#: conversion cuts its segments where ``NAV`` changes.
NAVIGATED = {
    **SEGMENTS,
    "segment_rf_tail_us": 156,
    "segment_adc_tail_us": 250,
    "segment_trigger_tail_us": 164,
    "segment_quiet_margin_us": 4,
    "pmc_enable": 1,
}


@pytest.mark.skipif(
    not hasattr(pp.sequences.SpiralNavigator, "train"),
    reason="this pypulseqpp's navigators end on two pure delays in a row",
)
@pytest.mark.parametrize("tr", [-1, None], ids=["shortest", "listed"])
@pytest.mark.parametrize(
    "prescription", [{"nx": 32, "ny": 32}, {}], ids=["small", "listed"]
)
def test_a_navigated_3d_fse_plays_one_segment_per_train_and_its_files_time(
    tr, prescription, tmp_path
):
    """The train ends on its quiet time before the navigators, which play as one segment and end on one wait."""
    limits = {
        **LIMITS,
        "rf_raster_time": 2e-6,
        "grad_raster_time": 4e-6,
        "adc_raster_time": 2e-6,
        "block_duration_raster": 4e-6,
        "design_rf_dead_time": 328e-6,
        "design_max_grad_any_rotation": LIMITS["max_grad"] / np.sqrt(3.0),
        "design_max_slew_any_rotation": LIMITS["max_slew"] / np.sqrt(3.0),
        **NAVIGATED,
    }
    store = DesignStore(tmp_path / "designs", "scan")
    request = {"user36_value": 1, **prescription}
    if tr is not None:
        request["TR"] = tr
    design = generate(
        store, "fse3d", request, limits=limits, plugins=_plugins.SEQUENCES
    )
    directory = store.directory(design)
    manifest = json.loads((directory / "manifest.json").read_text())
    system, _, _ = split_limits(limits)
    segments = ir.summary(directory / "sequence.seq", system)["segments"]
    played = [g for g in segments if not g["pure_delay"]]

    assert manifest["played_time_s"] == manifest["blocks_time_s"] > 0.0
    assert segments_off_their_instances(directory / "sequence.seq") == []
    assert sorted(g["is_nav"] for g in played) == [0, 1]


def test_a_shipped_epi_marking_its_volumes_keeps_its_files_time_under_an_output_busy_time(
    tmp_path,
):
    """Its output plays with the excitation, which the train of the same segment follows."""
    limits = {
        **LIMITS,
        "rf_raster_time": 2e-6,
        "grad_raster_time": 4e-6,
        "adc_raster_time": 2e-6,
        "block_duration_raster": 4e-6,
        **ENDS_EARLY,
        "segment_trigger_tail_us": 200,
    }
    store = DesignStore(tmp_path / "designs", "scan")
    design = generate(
        store,
        "epi2d",
        {**SMALL, **SMALLER.get("epi2d", {}), "user35_value": 1},
        limits=limits,
        plugins=_plugins.SEQUENCES,
    )
    directory = store.directory(design)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["played_time_s"] == manifest["blocks_time_s"] > 0.0
    assert (ir.play(directory / "sequence.seq")["trigger_channel"] >= 0).any()


def test_a_design_under_a_sequencer_timing_records_that_it_plays_its_files_time(
    tmp_path,
):
    store = DesignStore(tmp_path / "designs", "scan")
    design = generate(store, "gre2d", {}, limits={**LIMITS, **SEGMENTS})
    manifest = json.loads((store.directory(design) / "manifest.json").read_text())
    assert manifest["played_time_s"] == manifest["blocks_time_s"] > 0.0


@pytest.mark.parametrize("missing", ["ir_wave_max_samples", "ir_wave_raster_us"])
def test_a_waveform_memory_without_its_size_or_raster_is_refused(missing):
    partial = {k: v for k, v in WAVE_MEMORY.items() if k != missing}
    with pytest.raises(ValueError, match="ir_wave_max_samples and ir_wave_raster_us"):
        split_limits({**SCANNER, **partial})


def test_an_imported_design_carries_the_waveform_memory_it_was_converted_for(
    tmp_path,
):
    system = pp.Opts(**SCANNER)
    seq = pp.Sequence(system)
    seq.add_block(
        pp.make_block_pulse(flip_angle=np.pi / 2, duration=1e-3, system=system)
    )
    path = tmp_path / "sequence.seq"
    seq.write(path)
    store = DesignStore(tmp_path / "designs", "scan")
    status, reply = call(
        "import",
        limits={**SCANNER, **WAVE_MEMORY},
        block=format_import(path),
        store=store,
    )
    assert status == 0, reply
    stored = store.directory(reply.split()[1]) / "sequence.seq"
    assert ir.plan_waves(stored)["budget"] == {
        "max_samples": 4096,
        "raster_us": 4.0,
        "load_us_per_sample": pytest.approx(0.01),
        "headroom": 0.25,
        "slots": 3,
    }


def test_design_limits_cap_the_design_and_leave_the_scanner_limits_to_the_checks():
    limits = {**SCANNER, "design_max_grad": 23.0, "design_max_slew": 86.0}
    scanner = pp.Opts(**SCANNER)
    assert split_limits(limits)[0].max_grad == scanner.max_grad
    assert split_limits(limits)[0].max_slew == scanner.max_slew
    design = design_system(limits)
    assert design.max_grad == pytest.approx(
        pp.MAX_GRAD_DERATE * pp.Opts(max_grad=23.0, grad_unit="mT/m").max_grad
    )
    assert design.max_slew == pytest.approx(
        pp.MAX_SLEW_DERATE * pp.Opts(max_slew=86.0, slew_unit="T/m/s").max_slew
    )


def test_design_limits_are_in_the_units_of_the_scanner_limits():
    limits = {"B0": 3.0, "max_grad": 1.0e6, "design_max_grad": 5.0e5}
    assert design_system(limits).max_grad == pytest.approx(pp.MAX_GRAD_DERATE * 5.0e5)


def test_a_design_limit_above_the_scanners_leaves_it():
    limits = {**SCANNER, "design_max_slew": 200.0}
    assert design_system(limits).max_slew == pytest.approx(
        pp.MAX_SLEW_DERATE * pp.Opts(**SCANNER).max_slew
    )


def test_without_design_limits_a_design_is_held_under_the_scanner_limits_less_the_margin():
    design, scanner = design_system(SCANNER), pp.Opts(**SCANNER)
    assert design.max_grad == pytest.approx(pp.MAX_GRAD_DERATE * scanner.max_grad)
    assert design.max_slew == pytest.approx(pp.MAX_SLEW_DERATE * scanner.max_slew)


def test_the_design_margin_is_taken_once():
    design = design_system({**SCANNER, "design_max_grad": 23.0, "max_b1": 11.2})
    again = pp.apply_system_derates(design)
    assert (again.max_grad, again.max_slew, again.max_b1) == (
        design.max_grad,
        design.max_slew,
        design.max_b1,
    )


def test_design_dead_times_reach_the_design_and_leave_the_checks_the_scanners():
    limits = {
        **SCANNER,
        "adc_dead_time": 10e-6,
        "design_rf_dead_time": 176e-6,
        "design_rf_ringdown_time": 20e-6,
        "design_adc_dead_time": 4e-6,
    }
    design, scanner = design_system(limits), split_limits(limits)[0]
    assert (design.rf_dead_time, design.rf_ringdown_time, design.adc_dead_time) == (
        176e-6,
        20e-6,
        10e-6,
    )
    assert (scanner.rf_dead_time, scanner.rf_ringdown_time, scanner.adc_dead_time) == (
        0.0,
        0.0,
        10e-6,
    )


def test_a_file_is_not_held_to_the_design_dead_times(tmp_path):
    limits = {**SCANNER, "design_rf_dead_time": 176e-6, "design_adc_dead_time": 4e-6}
    seq = pp.Sequence(pp.Opts(**SCANNER))
    seq.add_block(pp.make_block_pulse(flip_angle=0.1, duration=20e-6))
    seq.add_block(pp.make_adc(num_samples=64, dwell=10e-6))
    seq.write(tmp_path / "file.seq")
    assert ir.check(tmp_path / "file.seq", split_limits(limits)[0]) == []
    scanner = split_limits({**SCANNER, "rf_dead_time": 176e-6})[0]
    assert ir.check(tmp_path / "file.seq", scanner) != []


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"design_max_rf": 10.0}, "not design limits"),
        ({"design_max_slew": 0.0}, "positive"),
        ({"design_max_grad": -20.0}, "positive"),
        ({"design_adc_dead_time": -1e-6}, "negative"),
        ({"design_module_LineReadout2D_max_grad": 0.0}, "positive"),
        ({"design_module_LineReadout2D_max_slew": 100.0}, "not design limits"),
    ],
)
def test_design_limits_that_cannot_be_read_are_refused(limits, message):
    with pytest.raises(ValueError, match=message):
        split_limits({**SCANNER, **limits})


def test_the_peak_b1_limit_is_read_in_microtesla_and_reaches_the_design():
    limits = {**SCANNER, "max_b1": 11.2}
    held = pytest.approx(11.2e-6 * pp.Opts(**SCANNER).gamma)
    assert split_limits(limits)[0].max_b1 == held
    margin = pytest.approx(pp.MAX_B1_DERATE * 11.2e-6 * pp.Opts(**SCANNER).gamma)
    assert design_system(limits).max_b1 == margin
    assert design_system({**limits, "design_max_grad": 23.0}).max_b1 == margin


def test_a_module_ceiling_reaches_only_the_modules_of_its_role_with_the_design_margin():
    limits = {
        **SCANNER,
        "max_b1": 11.2,
        "design_module_LineReadout2D_max_grad": 20.0,
        "design_module_refocusing_max_b1": 5.0,
    }
    design = design_system(limits)
    gamma = pp.Opts(**SCANNER).gamma
    readout = pp.module_system(design, "LineReadout2D")
    assert readout.max_grad == pytest.approx(pp.MAX_GRAD_DERATE * 20e-3 * gamma)
    refocusing = pp.module_system(design, "refocusing")
    assert refocusing.max_b1 == pytest.approx(pp.MAX_B1_DERATE * 5e-6 * gamma)
    assert pp.module_system(design, "SpatialSelectiveExcitation") is design
    assert design.max_grad == pytest.approx(design_system(SCANNER).max_grad)


def test_without_a_peak_b1_limit_the_pulses_are_not_limited():
    assert split_limits(SCANNER)[0].max_b1 is None
    assert design_system({**SCANNER, "design_max_grad": 23.0}).max_b1 is None


@pytest.mark.parametrize(
    ("limits", "designed_ut"),
    [
        ({"max_b1": 25.0, "design_max_b1": 15.0}, 15.0),
        ({"max_b1": 25.0, "design_max_b1": 40.0}, 25.0),
        ({"design_max_b1": 15.0}, 15.0),
        ({"max_b1": 2.5e-5, "b1_unit": "T", "design_max_b1": 15.0}, 15.0),
    ],
    ids=["below the coil", "above the coil", "without a coil limit", "in tesla"],
)
def test_the_design_peak_b1_limit_caps_the_coil_s_in_microtesla(limits, designed_ut):
    gamma = pp.Opts(**SCANNER).gamma
    expected = pytest.approx(pp.MAX_B1_DERATE * designed_ut * 1e-6 * gamma)

    assert design_system({**SCANNER, **limits}).max_b1 == expected


def test_the_design_peak_b1_limit_leaves_the_checked_limit_the_coil_s():
    limits = {**SCANNER, "max_b1": 25.0, "design_max_b1": 15.0}

    assert split_limits(limits)[0].max_b1 == pytest.approx(
        25e-6 * pp.Opts(**SCANNER).gamma
    )


@pytest.mark.parametrize("value", [0.0, -15.0])
def test_a_design_peak_b1_limit_that_is_not_positive_is_refused(value):
    with pytest.raises(ValueError, match="positive"):
        split_limits({**SCANNER, "design_max_b1": value})


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_b1": 0.0}, "positive"),
        ({"max_b1": -11.2}, "positive"),
        ({"max_b1": 11.2, "b1_unit": "mT/m"}, "b1_unit"),
    ],
)
def test_a_peak_b1_limit_that_cannot_be_read_is_refused(limits, message):
    with pytest.raises(ValueError, match=message):
        split_limits({**SCANNER, **limits})


def test_limits_without_the_field_strength_are_refused_naming_it():
    without = {k: v for k, v in SCANNER.items() if k != "B0"}

    with pytest.raises(ValueError, match="B0"):
        split_limits(without)


def test_a_call_without_the_field_strength_is_refused_naming_it(tmp_path):
    without = {k: v for k, v in SCANNER.items() if k != "B0"}
    system = pp.Opts(**SCANNER)
    seq = pp.Sequence(system)
    seq.add_block(
        pp.make_block_pulse(flip_angle=np.pi / 2, duration=1e-3, system=system)
    )
    path = tmp_path / "sequence.seq"
    seq.write(path)

    status, reply = call(
        "import",
        limits=without,
        block=format_import(path),
        store=DesignStore(tmp_path / "designs", "scan"),
    )

    assert status == 1
    assert "B0" in reply


def test_limits_without_check_limits_check_timing_and_gradients_only():
    assert split_limits(SCANNER)[2] == ir.CheckLimits()


def test_a_safe_model_is_read_for_every_axis_as_pypulseqpp_takes_it():
    model = check_limits(_safe_model()).pns
    assert [getattr(model, axis).stim_limit for axis in "xyz"] == [30.0] * 3
    seq = pp.Sequence(pp.Opts(**SCANNER))
    seq.add_block(pp.make_trapezoid("x", area=1000, duration=2e-3, system=seq.system))
    _, report = safety.check_pns(seq, model)
    assert report.model == "safe"


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"pns_chronaxy": 360e-6}, "not check limits"),
        ({**_safe_model(), "pns_chronaxie": 360e-6, "pns_rheobase": 20}, "not both"),
        ({k: v for k, v in _safe_model().items() if k != "pns_z_tau3"}, "pns_z_tau3"),
        ({"pns_chronaxie": 360e-6, "pns_rheobase": 20, "pns_limit": 0}, "positive"),
        (
            {"pns_chronaxie": 360e-6, "pns_rheobase": "20 22"},
            "one value or one per physical axis",
        ),
        ({"forbidden_band_1": "w 590 650"}, "forbidden band"),
        ({"forbidden_band_1": "x 590"}, "forbidden band"),
        ({"forbidden_band_1": "x 590 high"}, "forbidden band"),
        ({"vop_drive_per_hz": 0.01}, "vop_file"),
        ({"vop_file": "/data/vops.mat", "vop_peak_limit": 20}, "not check limits"),
        ({"vop_file": "/data/vops.mat", "vop_local_limit": 0}, "positive"),
        ({"vop_head_limit": 3.2}, "vop_file"),
        ({"vop_file": "/data/vops.mat", "vop_default_shim": "1 0 1"}, "a phase"),
        ({"vop_file": "/data/vops.mat", "vop_default_shim": "1 zero"}, "a phase"),
        ({"acoustic_file": "/data/coil.h5"}, "together"),
        ({"acoustic_interval_us": 30}, "together"),
        ({"acoustic_file": "/data/coil.h5", "acoustic_interval_us": 0}, "positive"),
    ],
)
def test_check_limits_that_cannot_be_read_are_refused(limits, message):
    with pytest.raises(ValueError, match=message):
        check_limits(limits)


def test_an_absent_rotation_entry_is_the_identitys():
    np.testing.assert_array_equal(prescribed_rotation({}), np.eye(3))


def test_a_rotation_carried_at_six_digits_is_made_orthonormal():
    exact = np.array(
        [
            [np.cos(0.3), -np.sin(0.3), 0.0],
            [np.sin(0.3) * np.cos(0.7), np.cos(0.3) * np.cos(0.7), -np.sin(0.7)],
            [np.sin(0.3) * np.sin(0.7), np.cos(0.3) * np.sin(0.7), np.cos(0.7)],
        ]
    )
    rotation = prescribed_rotation(_rotation_entries(exact))
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(rotation, exact, atol=1e-6)


def test_a_reflected_rotation_stays_a_reflection():
    mirrored = np.diag([1.0, -1.0, 1.0])
    assert np.linalg.det(prescribed_rotation(_rotation_entries(mirrored))) == (
        pytest.approx(-1.0)
    )


def test_a_rotation_that_is_not_orthonormal_is_refused():
    with pytest.raises(ValueError, match="not orthonormal"):
        prescribed_rotation(_rotation_entries(np.diag([1.0, 1.0, 1.01])))


ANY = {**SCANNER, "design_max_grad": 30.0, "design_max_slew": 120.0}
ANY_KEYS = {"design_max_grad_any_rotation": 17.0, "design_max_slew_any_rotation": 69.0}


def test_the_any_rotation_limits_cap_a_design_made_for_every_rotation():
    limits = {**ANY, **ANY_KEYS, "pmc_enable": 1}
    exact, every = design_system(limits), design_system(limits, any_rotation=True)
    mt, tms = (
        pp.Opts(max_grad=1.0, grad_unit="mT/m"),
        pp.Opts(max_slew=1.0, slew_unit="T/m/s"),
    )
    assert exact.max_grad == pytest.approx(pp.MAX_GRAD_DERATE * 30.0 * mt.max_grad)
    assert every.max_grad == pytest.approx(pp.MAX_GRAD_DERATE * 17.0 * mt.max_grad)
    assert every.max_slew == pytest.approx(pp.MAX_SLEW_DERATE * 69.0 * tms.max_slew)


def test_without_any_rotation_limits_a_design_for_every_rotation_keeps_the_design_limits():
    """An interpreter that sends no any-rotation limits designs as it always did."""
    assert design_system(ANY, any_rotation=True).max_grad == design_system(ANY).max_grad


def test_pmc_enable_is_a_site_setting_and_reaches_the_checks():
    limits = {**ANY, **ANY_KEYS, "pmc_enable": 1}
    system, _, checked = split_limits(limits)
    assert system.max_grad == pp.Opts(**SCANNER).max_grad
    assert checked.follows_poses
    assert not split_limits(ANY)[2].follows_poses
    assert not split_limits({**ANY, "pmc_enable": 0})[2].follows_poses


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"pmc_enable": 2}, "0 or 1"),
        ({"design_max_grad_any_rotation": 0.0}, "positive"),
        ({"design_max_slew_any_rotation": -1.0}, "positive"),
    ],
)
def test_site_and_any_rotation_limits_that_cannot_be_read_are_refused(limits, message):
    with pytest.raises(ValueError, match=message):
        split_limits({**SCANNER, **limits})


def test_a_design_carries_the_nerve_model_and_the_bands_its_trains_are_shaped_to():
    design = design_system(
        {
            **SCANNER,
            "pns_chronaxie": 360e-6,
            "pns_rheobase": 20.0,
            "pns_limit": 0.8,
            "forbidden_band_1": "all 590 650",
            "forbidden_band_2": "x 1100 1200 12",
        }
    )
    assert design.pns_model == safety.ChronaxieModel(360e-6, 20.0)
    assert design.pns_limit == 0.8
    assert set(design.forbidden_bands) == {
        safety.ForbiddenBand(None, 590.0, 650.0, 0.0),
        safety.ForbiddenBand("x", 1100.0, 1200.0, 12.0),
    }


def test_a_design_without_a_nerve_model_or_bands_shapes_no_train():
    design = design_system(SCANNER)
    assert design.pns_model is None and design.forbidden_bands == ()


BAND_BSSFP = {**SMALL, **SMALLER["bssfp2d"], "slice_thickness": 4.0}
BANDED = {**LIMITS, "forbidden_band_1": "z 300 360 10"}


def _validated_bssfp(tr):
    status, reply = call(
        "validate",
        plugins=[_plugins.SEQUENCES],
        plugin="bssfp2d",
        limits=BANDED,
        block=value_block({**BAND_BSSFP, "TR": tr}),
    )
    assert status == 0, reply
    return reply


def test_a_typed_tr_whose_train_drives_a_forbidden_band_is_refused_naming_the_band():
    reply = _validated_bssfp(3200)
    assert reply.startswith("INVALID")
    assert "band 300-360 Hz" in reply
    assert "below 2.78 ms or above 3.33 ms" in reply


def test_the_shortest_tr_is_stepped_below_the_band_it_would_drive():
    reply = _validated_bssfp(-1)
    assert reply.startswith("VALID")
    tr_us = float(
        next(line for line in reply.splitlines() if line.startswith("TR: "))[4:]
    )
    assert 1e6 / tr_us <= 300.0 - safety.BAND_MARGIN_HZ
