"""The shipped plugins' evaluations against their designs: scan time, RF energy and peak, and gradient heating.

An evaluation is a cheap proxy that steers what the console shows; the
generated design has the final word. A proxy that overstates flags feasible
protocols or previews a longer minimum TR, one that understates lets the
console accept what is derated or refused once designed, so each figure is
held within :data:`TOLERANCE` of the design it stands for, under a 3 T
scanner's limits. Known exceptions are marked with the ratio they read.
"""

import functools
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest

from pulserver import _plugins, ir
from pulserver._zoo._evaluation import rf_power
from pulserver.design import Protocol, RfLayout, load_plugin
from pulserver.host._limits import design_system, split_limits
from pulserver.protocol import TRPreset

#: A 3 T scanner's limits block as its simulator sends it: gradient and RF
#: limits, design margins and dead times, nerve model, sequencer timing and
#: waveform memory.
LIMITS = {
    "B0": 3,
    "gamma": 42575900.0,
    "max_grad": 2128795,
    "max_slew": 8583850000.0,
    "design_max_grad": 2128795,
    "design_max_slew": 8515180000.0,
    "design_max_grad_any_rotation": 1229060,
    "design_max_slew_any_rotation": 1727328000.0,
    "design_rf_dead_time": 0.000328,
    "design_rf_ringdown_time": 4e-06,
    "max_b1": 25,
    "b1_unit": "uT",
    "rf_raster_time": 2e-06,
    "grad_raster_time": 4e-06,
    "adc_raster_time": 2e-06,
    "block_duration_raster": 4e-06,
    "adc_gap_us": 16,
    "pns_alpha": 1,
    "pns_chronaxie": 0.000334,
    "pns_limit": 0.98,
    "pns_rheobase": "70.27027 70.27027 70.27027",
    "segment_gap_us": 100,
    "segment_tail_us": 4,
    "segment_min_wait_us": 500,
    "segment_raster_us": 4,
    "segment_quiet_margin_us": 4,
    "segment_rf_tail_us": 156,
    "segment_adc_tail_us": 250,
    "segment_trigger_tail_us": 164,
    "ir_wave_max_samples": 262144,
    "ir_wave_raster_us": 4,
    "ir_wave_slots": 2,
    "ir_wave_headroom": 0.5,
    "ir_wave_load_us_per_sample": 0.2,
}
#: The limits both the evaluation and the design are made under.
SYSTEM = design_system(LIMITS)
#: The conversion options, sequencer timing among them, the played time is
#: segmented under.
_, CONVERSION, _ = split_limits(LIMITS)

#: The largest relative error of a proxy.
TOLERANCE = 0.10

SHIPPED = sorted(path.stem for path in _plugins.SEQUENCES.glob("*.py"))
TWO_D = [name for name in SHIPPED if name.endswith("2d")]
#: The plugins whose listed TR is not the shortest, which a protocol asks for.
TIMED = {
    "fse3d",
    "fse_pd3d",
    "gre2d",
    "gre_multiecho2d",
    "gre_propeller2d",
    "gre_radial2d",
    "gre_spiral2d",
    "mprage3d",
    "mprage_stack_of_spirals3d",
    "mprage_stack_of_stars3d",
    "se2d",
    "se3d",
    "se_epi_propeller2d",
    "se_propeller2d",
    "se_radial2d",
    "se_spiral2d",
    "se_stack_of_blades3d",
    "se_stack_of_spirals3d",
    "se_stack_of_stars3d",
}

#: A smaller matrix and another flip angle, echo count or interleaves, by
#: wire name.
CHANGED = {
    "bssfp2d": {"flip": 30.0, "nx": 128, "ny": 96},
    "bssfp3d": {"flip": 30.0, "nx": 128, "ny": 96, "nslices": 32},
    "coronary_mra3d": {"flip": 50.0, "ny": 160, "nslices": 32},
    "inflow_mra3d": {"flip": 70.0, "ny": 160, "nslices": 32},
    "epi2d": {"flip": 60.0, "nx": 64, "ny": 64},
    "epi3d": {"flip": 15.0, "nx": 64, "ny": 64, "nslices": 16},
    "fse3d": {"etl": 24, "Ry": 2, "Rz": 2},
    "fse_pd3d": {"flip": 120.0, "etl": 24, "Ry": 2, "Rz": 2},
    "gre2d": {"flip": 30.0, "nx": 96, "ny": 96},
    "gre3d": {"flip": 20.0, "nx": 96, "ny": 96, "nslices": 32},
    "gre_multiecho2d": {"flip": 20.0, "num_echoes": 6, "ny": 96},
    "gre_multiecho3d": {"flip": 20.0, "num_echoes": 2, "ny": 96, "nslices": 32},
    "gre_propeller2d": {"flip": 30.0, "nx": 96},
    "gre_radial2d": {"flip": 30.0, "nx": 96},
    "gre_spiral2d": {"flip": 30.0, "num_shots": 8},
    "gre_stack_of_blades3d": {"flip": 20.0, "nx": 96, "nslices": 16},
    "gre_stack_of_spirals3d": {"flip": 20.0, "num_shots": 8, "nslices": 16},
    "gre_stack_of_stars3d": {"flip": 20.0, "nx": 96, "nslices": 16},
    "mprage3d": {"flip": 12.0, "nx": 128, "ny": 128, "nslices": 64},
    "mprage_stack_of_spirals3d": {"flip": 12.0, "num_shots": 8, "nslices": 32},
    "mprage_stack_of_stars3d": {"flip": 12.0, "nx": 128, "nslices": 32},
    "se2d": {"nx": 96, "ny": 96},
    "se3d": {"nx": 96, "ny": 96, "nslices": 32},
    "se_epi_propeller2d": {"nx": 96, "etl": 8},
    "se_propeller2d": {"nx": 96},
    "se_radial2d": {"nx": 96},
    "se_spiral2d": {"num_shots": 8},
    "se_stack_of_blades3d": {"nx": 96, "nslices": 16},
    "se_stack_of_spirals3d": {"num_shots": 8, "nslices": 16},
    "se_stack_of_stars3d": {"nx": 96, "nslices": 16},
    "zte3d": {"flip": 4.0, "nx": 96},
}


#: Slices of a 2D sequence at its shortest TR, by name where not eight. A
#: cine designs each slice as a chain of its own, a prescan and the cine, and
#: segmenting three such pairs or more crashes the IR passes.
SLICES = {"bssfp2d": 2}


def _shortest(name):
    """The shortest TR, at the changed matrix, over :data:`SLICES` for a 2D sequence."""
    changes = dict(CHANGED[name]) | {"TR": TRPreset.MINIMUM}
    if name in TWO_D:
        changes["nslices"] = SLICES.get(name, 8)
    return changes


#: Plugins loaded with options, by the name the cases use: the refocusing
#: trains a prescribed signal or an optimization designs, which the
#: evaluation bounds by a constant train at their largest angle.
TOGGLED = {
    "fse3d+busse": ("fse3d", {"refocusing": "busse"}),
    "fse3d+busse_dual_region": ("fse3d", {"refocusing": "busse_dual_region"}),
    "fse3d+optimized": ("fse3d", {"refocusing": "optimized"}),
    "fse_pd3d+pd_target": ("fse_pd3d", {"pd_target": True}),
}
#: Shorter trains, undersampled.
TRAIN = CHANGED["fse3d"]

CASES = (
    [pytest.param(name, {}, id=f"{name}-default") for name in SHIPPED]
    + [pytest.param(name, CHANGED[name], id=f"{name}-changed") for name in SHIPPED]
    + [
        pytest.param(name, _shortest(name), id=f"{name}-shortest")
        for name in SHIPPED
        if name in TIMED or name in TWO_D
    ]
    + [
        pytest.param(key, changes, id=f"{key}-{label}")
        for key in TOGGLED
        for label, changes in (("default", {}), ("changed", TRAIN))
    ]
)

#: The quantities each case is measured on.
QUANTITIES = ("duration", "rf_energy", "rf_peak", "grad_energy", "grad_period")

#: Proxies known to be off, by case and quantity, with the ratio each read
#: when marked.
KNOWN = {
    # The FLEET calibration's pulses stand for a TR of the listed protocol.
    ("epi2d-default", "rf_energy"): "1.31: the calibration's pulses over the TR",
    ("epi2d-default", "rf_peak"): (
        "0.31: the calibration's pulses peak below the TR's excitation"
    ),
    # A train whose angles a prescribed signal fixes is bounded by as many
    # pulses at its largest angle.
    ("fse_pd3d-default", "rf_energy"): "3.09: a PD train at its largest angle",
    ("fse_pd3d-changed", "rf_energy"): "2.25: a PD train at its largest angle",
    ("fse_pd3d-shortest", "rf_energy"): "2.25: a PD train at its largest angle",
    ("fse3d+busse-default", "rf_energy"): "2.86: a Busse train at its largest angle",
    ("fse3d+busse-changed", "rf_energy"): "2.72: a Busse train at its largest angle",
    ("fse3d+busse_dual_region-default", "rf_energy"): (
        "2.86: a Busse train at its largest angle"
    ),
    ("fse3d+busse_dual_region-changed", "rf_energy"): (
        "2.23: a Busse train at its largest angle"
    ),
    ("fse_pd3d+pd_target-default", "rf_energy"): (
        "1.61: a target-signal train at its largest angle"
    ),
    ("fse_pd3d+pd_target-changed", "rf_energy"): (
        "2.57: a target-signal train at its largest angle"
    ),
    # The edge partition of the representative plays more gradient energy
    # than any repetition of the scan.
    ("gre_stack_of_stars3d-changed", "grad_energy"): (
        "1.12: the representative's heaviest repetition outweighs the scan's"
    ),
}


def _plugin(key):
    name, options = TOGGLED.get(key, (key, {}))
    return load_plugin(_plugins.SEQUENCES / f"{name}.py", options)


def _pulse_energies(sequence):
    """The RF energy of each pulse of ``sequence`` in Hz² s, and its block's index.

    Each pulse plays its amplitude squared times its definition's unit-peak
    energy, as :func:`~pulserver._zoo._evaluation.rf_power` integrates it.
    """
    instances = sequence.rf_instances()
    unit = np.array(
        [
            d.peak_hz**2 * sum(np.trapezoid(np.abs(c) ** 2, d.time) for c in d.waveform)
            for d in instances.definitions
        ]
    )
    blocks = np.flatnonzero(sequence.libraries().blocks[:, 0])
    return instances.amplitude**2 * unit[instances.definition], blocks


def _densest_energy(sequence, window):
    """The largest RF energy, in Hz² s, of a run of whole blocks of ``sequence`` lasting at most ``window`` s.

    The densest run starts at a pulse's block. ``calc_rf_power`` with a
    ``window_duration`` counts a pulse that ends past the window.
    """
    energy, pulses = _pulse_energies(sequence)
    if energy.size == 0:
        return 0.0
    durations = sequence.libraries().block_durations
    stops = np.cumsum(durations)[pulses]
    starts = stops - durations[pulses]
    total = np.concatenate([[0.0], np.cumsum(energy)])
    last = np.searchsorted(stops, starts + window * (1 + 1e-9), side="right")
    return float(np.max(total[last] - total[: energy.size]))


def _densest_segment_energy(sequence):
    """The largest RF energy, in Hz² s, ``sequence`` plays between two of its triggers."""
    tables = sequence.libraries()
    kind = tables.extension_types["TRIGGERS"]
    rows = np.asarray(tables.extensions)

    def triggers(head):
        while head:
            if rows[head - 1, 0] == kind:
                return True
            head = int(rows[head - 1, 2])
        return False

    heads = [h for h in np.unique(tables.blocks[:, 5]) if triggers(int(h))]
    triggered = np.flatnonzero(np.isin(tables.blocks[:, 5], heads))
    energy, pulses = _pulse_energies(sequence)
    segment = np.searchsorted(triggered, pulses, side="right")
    return float(np.bincount(segment, weights=energy).max())


def _peak(sequence):
    """The largest RF amplitude ``sequence`` plays, in Hz."""
    instances = sequence.rf_instances()
    peak = np.array([d.peak_hz for d in instances.definitions])
    return float(
        np.max(np.abs(instances.amplitude) * peak[instances.definition], initial=0.0)
    )


def _stated_peak(layout):
    """The largest RF amplitude an RF layout states, in Hz."""
    instances = layout.instances
    peak = np.array([d.peak_hz for d in instances.definitions])
    return float(np.max(np.abs(instances.amplitude) * peak[instances.definition]))


def _grad_energy(time, gradient):
    """The integral of the squared gradient summed over the axes, in (Hz/m)² s, of corners linear in between."""
    a, b = gradient[:-1], gradient[1:]
    return float(np.sum(np.diff(time) * np.sum(a * a + a * b + b * b, axis=1)) / 3)


#: The sequence of a chain each named gradient repetition stands for, by the
#: suffix of its ``Name``; the main sequence is the last.
_STANDS_FOR = {"calibration": "_calibration", "field_pair": "_field_forward"}


@functools.cache
def _measured(key, changes):
    """The ratio of what the evaluation of a case states to what its design plays, by quantity.

    - ``duration``: the scan time to the time the chain plays under the
      sequencer timing; a scan gated by a trigger lasts its trigger period
      per segment however long the segment plays.
    - ``rf_energy``: the RF energy of the layout's period to that of the
      densest stretch of the design as long -- of the main sequence, the
      densest segment between two triggers of a triggered one, or a prescan
      over its own duration, whichever plays the most power.
    - ``rf_peak``: the largest RF amplitude stated to the largest played.
    - ``grad_energy:<name>``: the gradient energy a stated period plays to
      the energy the design's heaviest repetition of that sequence plays in
      as long (:func:`pulserver.ir.heaviest_repetitions`); and
      ``grad_period:<name>``, the share of the period a scanner costs each
      copy over to that repetition's duration.
    """
    plugin = _plugin(key)
    wire = {k: entry.value for k, entry in plugin.listing().items() if entry.editable}
    validation = plugin.validate(SYSTEM, wire | dict(changes))
    assert validation.valid, validation.info
    protocol = Protocol.from_wire(plugin.protocol, validation.values, SYSTEM)
    designed = plugin.generate(SYSTEM, protocol)
    chain = [designed] if isinstance(designed, pp.Sequence) else list(designed)
    for sequence in chain:
        # As the design is written, and so converted.
        sequence.remove_duplicates(in_place=True)
    main = chain[-1]
    definitions = main.definitions
    triggered = "TriggerPeriod" in definitions
    ratios = {}

    played = ir.played_time(
        Path("sequence.seq"),
        SYSTEM,
        designed=[(Path(f"sequence{i}.seq"), s) for i, s in enumerate(chain)],
        **CONVERSION,
    ).played
    if triggered:
        played += (
            definitions["NumSegments"][0] * definitions["TriggerPeriod"][0]
            - main.duration()[0]
        )
    ratios["duration"] = validation.duration / played

    layout = validation.rf_layout
    if layout is not None:
        densest = (
            _densest_segment_energy(main)
            if triggered
            else _densest_energy(main, layout.period)
        )
        powers = [densest / layout.period]
        powers += [
            rf_power(RfLayout.of(s, None))
            for s in chain[:-1]
            if s.rf_instances().definition.size
        ]
        ratios["rf_energy"] = rf_power(layout) / max(powers)
        ratios["rf_peak"] = _stated_peak(layout) / max(map(_peak, chain))

    if validation.grad_layout is not None:
        heaviest = ir.heaviest_repetitions(chain, SYSTEM)
        names = [str(s.definitions.get("Name", "")) for s in chain]
        for repetition in validation.grad_layout.repetitions:
            suffix = _STANDS_FOR.get(repetition.name)
            index = (
                len(chain) - 1
                if suffix is None
                else next(i for i, n in enumerate(names) if n.endswith(suffix))
            )
            found = heaviest[index]
            duration = 1e-6 * found["duration_us"]
            shape = repetition.shape
            per_group = repetition.period / repetition.groups
            stated = repetition.copies * _grad_energy(shape.time, shape.gradient)
            ratios[f"grad_energy:{repetition.name}"] = stated / (
                found["energy"] * per_group / duration
            )
            ratios[f"grad_period:{repetition.name}"] = (
                per_group / repetition.copies / duration
            )
    return ratios


def _off(ratios, quantity):
    """The ratios of ``quantity`` further than :data:`TOLERANCE` from one, rounded."""
    return {
        name: round(ratio, 3)
        for name, ratio in ratios.items()
        if name.split(":")[0] == quantity and abs(ratio - 1.0) > TOLERANCE
    }


def _changes(case):
    """The wire changes of the case named ``case``."""
    (param,) = (p for p in CASES if p.id == case)
    return param.values


@pytest.mark.parametrize(("key", "changes"), CASES)
def test_an_evaluation_states_what_its_design_plays_within_the_tolerance(
    key, changes, request
):
    ratios = _measured(key, tuple(sorted(changes.items())))

    case = request.node.callspec.id
    off = {
        name: ratio
        for quantity in QUANTITIES
        if (case, quantity) not in KNOWN
        for name, ratio in _off(ratios, quantity).items()
    }
    assert not off, f"stated over designed beyond {TOLERANCE:.0%}: {off}"


@pytest.mark.parametrize(
    ("case", "quantity"),
    [
        pytest.param(
            case,
            quantity,
            id=f"{case}-{quantity}",
            marks=pytest.mark.xfail(strict=True, reason=reason),
        )
        for (case, quantity), reason in KNOWN.items()
    ],
)
def test_a_proxy_marked_off_states_what_its_design_plays_within_the_tolerance(
    case, quantity
):
    key, changes = _changes(case)
    ratios = _measured(key, tuple(sorted(changes.items())))

    assert not _off(ratios, quantity)
