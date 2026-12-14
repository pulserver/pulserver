"""The limits a design call carries: scanner limits, design limits, IR conversion options and check limits."""

from __future__ import annotations

import cmath
import copy
import re
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pypulseqpp as pp
from pypulseqpp import safety

from .. import ir

_IR_OPTIONS = ("ir_vendor", "ir_label_column_map", "ir_cache_ext", "ir_vendor_file")
_WAVE_BUDGET = {
    "ir_wave_max_samples": ("max_samples", int),
    "ir_wave_raster_us": ("raster_us", float),
    "ir_wave_load_us_per_sample": ("load_us_per_sample", float),
    "ir_wave_headroom": ("headroom", float),
    "ir_wave_slots": ("slots", int),
}
_CHECK_PREFIXES = (
    "pns_",
    "forbidden_band_",
    "vop_",
    "acoustic_",
    "adc_gap",
    "segment_",
)
_DESIGN_LIMITS = {"design_max_grad": "max_grad", "design_max_slew": "max_slew"}
_ANY_ROTATION = {
    "design_max_grad_any_rotation": "max_grad",
    "design_max_slew_any_rotation": "max_slew",
}
#: Site settings: ``pmc_enable``, whether a scan follows the poses its
#: reconstruction publishes.
_SITE = ("pmc_enable",)
_DESIGN_TIMES = {
    "design_rf_dead_time": "rf_dead_time",
    "design_rf_ringdown_time": "rf_ringdown_time",
    "design_adc_dead_time": "adc_dead_time",
}
#: The peak B1 a design's pulses are fitted to, in µT.
_DESIGN_B1 = "design_max_b1"
#: The floor of a scanner's peak-B1 search, as a fraction of the full peak B1,
#: which turns on the split of ``design_max_b1`` across module roles
#: (:mod:`pulserver.host._b1_roles`); 0 leaves it scan-wide.
_DESIGN_B1_BY_ROLE = "design_b1_by_role"
#: A period of the design a scanner lengthened, in µs (pulserver.design.DesignPeriod).
_DESIGN_PERIOD = re.compile(r"design_period_([A-Za-z0-9_]+)_us")
#: A ceiling of the sequence modules of one role (``pypulseqpp.with_module_caps``):
#: gradient amplitude in the units of ``max_grad``, peak B1 in µT.
_DESIGN_MODULE = re.compile(r"design_module_([A-Za-z0-9_]+)_(max_grad|max_b1)")
_CHRONAXIE = {
    "pns_chronaxie": "chronaxie",
    "pns_rheobase": "rheobase",
    "pns_alpha": "alpha",
}
#: The chronaxie coefficients that are one value for the whole coil. The
#: chronaxie sets the kernel's shape, which is shared; the rest say how much
#: stimulation a given slew produces, which an axis states for itself.
_SHARED = ("chronaxie",)
_SAFE = re.compile(r"pns_([xyz])_(a[123]|tau[123]|stim_limit|g_scale)")
_BAND = re.compile(r"forbidden_band_\d+")
_VOP = (
    "vop_file",
    "vop_drive_per_hz",
    "vop_default_shim",
    "vop_coil",
    "vop_head_limit",
    "vop_local_limit",
)
_ACOUSTIC = ("acoustic_file", "acoustic_interval_us")
#: The sequencer's segment timing, in µs: ``pulserver.ir.SequencerTiming``.
_SEGMENT = {
    "segment_gap_us": "gap_us",
    "segment_tail_us": "tail_us",
    "segment_min_wait_us": "min_wait_us",
    "segment_raster_us": "raster_us",
    "segment_rf_tail_us": "rf_tail_us",
    "segment_adc_tail_us": "adc_tail_us",
    "segment_quiet_margin_us": "quiet_margin_us",
    "segment_trigger_tail_us": "trigger_tail_us",
}


def split_limits(
    limits: Mapping[str, Any],
) -> tuple[pp.Opts, dict[str, Any], ir.CheckLimits]:
    """Separate a call's limits into scanner limits, IR conversion options and check limits.

    Keys starting with ``ir_`` are conversion options: ``ir_vendor``,
    ``ir_label_column_map`` (three integers separated by spaces),
    ``ir_cache_ext`` and ``ir_vendor_file`` (the file
    :func:`pulserver.ir.read_vendor` reads the profile and grouping from). The
    fields of :class:`pulserver.ir.WaveBudget`, the waveform memory of the
    playout that the cache lays the waves out for, are the keys prefixed
    ``ir_wave_``; ``ir_wave_max_samples`` and ``ir_wave_raster_us`` are
    required together. The sequencer timing among the check limits
    (``segment_`` keys) is also the conversion option ``timing``. Keys
    starting with ``pns_``, ``forbidden_band_``, ``vop_``, ``acoustic_`` and
    ``segment_`` are the check limits of :func:`check_limits`,
    and those starting with ``design_`` the design limits of
    :func:`design_system`. ``pmc_enable`` is a site setting
    (:func:`follows_poses`). The other keys are ``pypulseqpp.Opts`` keyword
    arguments, among which ``B0`` is required: the field in T the scan runs
    at, which ppm offsets are resolved at. ``max_b1``, the peak B1 the
    transmit chain allows, in µT unless ``b1_unit`` says otherwise, is
    optional: without it the pulses are not limited, and with it a plugin's
    excitation and refocusing pulses are lengthened until they peak within
    ``pypulseqpp.MAX_B1_DERATE`` of it. The scanner's values are returned as
    they are; the margin is :func:`design_system`'s.

    Raises
    ------
    ValueError
        If ``B0`` is missing, an ``ir_`` key is not a conversion option, the
        vendor file cannot be read, the waveform memory is incomplete or out
        of range, or the design or check limits are malformed.
    """
    if "B0" not in limits:
        raise ValueError(
            "the limits give no B0: the field in T the scan runs at, which ppm "
            "offsets are resolved at"
        )
    unknown = [
        k
        for k in limits
        if k.startswith("ir_") and k not in _IR_OPTIONS and k not in _WAVE_BUDGET
    ]
    if unknown:
        raise ValueError(f"not IR conversion options: {unknown}")
    _design_ceilings(limits)
    system = pp.Opts(**_scanner_arguments(limits))
    options: dict[str, Any] = {}
    if "ir_vendor" in limits:
        options["vendor"] = int(limits["ir_vendor"])
    if "ir_label_column_map" in limits:
        values = str(limits["ir_label_column_map"]).split()
        options["label_column_map"] = tuple(int(v) for v in values)
    if "ir_cache_ext" in limits:
        options["cache_ext"] = str(limits["ir_cache_ext"])
    if "ir_vendor_file" in limits:
        try:
            options["profile"], options["grouping"] = ir.read_vendor(
                str(limits["ir_vendor_file"])
            )
        except OSError as error:
            raise ValueError(f"cannot read the vendor file: {error}") from None
    budget = _wave_budget(limits)
    if budget is not None:
        options["wave_budget"] = budget
    checked = check_limits(limits)
    if checked.sequencer_timing is not None:
        options["timing"] = checked.sequencer_timing
    return system, options, checked


def _wave_budget(limits: Mapping[str, Any]) -> ir.WaveBudget | None:
    given = {
        field: kind(limits[key])
        for key, (field, kind) in _WAVE_BUDGET.items()
        if key in limits
    }
    if not given:
        return None
    if "max_samples" not in given or "raster_us" not in given:
        raise ValueError(
            "a waveform memory needs ir_wave_max_samples and ir_wave_raster_us"
        )
    return ir.WaveBudget(**given)


def design_system(
    limits: Mapping[str, Any],
    *,
    any_rotation: bool = False,
    max_slew: float | None = None,
) -> pp.Opts:
    """Return the limits an app is designed under: the scanner limits less the design margin.

    The scanner limits of :func:`split_limits`, with the gradient amplitude and
    slew rate capped by ``design_max_grad`` and ``design_max_slew`` where the
    limits carry them, in the units of ``max_grad`` and ``max_slew``. These
    are the per-logical-axis limits of the prescribed rotation, all three
    axes active. Under ``any_rotation`` the caps are
    ``design_max_grad_any_rotation`` and ``design_max_slew_any_rotation``
    instead, where given: the per-logical-axis limits that hold whichever way
    the axes are turned, for a scan whose prospective motion correction
    rotates it after the design. A design limit above the scanner's leaves
    the scanner's.
    ``design_rf_dead_time``, ``design_rf_ringdown_time`` and
    ``design_adc_dead_time``, in s, are the least dead times and RF ringdown
    time a design is laid out with: the room the playout needs around an RF
    pulse or a readout in some layouts but not in every file, which the
    checks therefore do not hold a sequence to. One below the scanner's
    leaves the scanner's. ``design_max_b1``, in µT whatever ``b1_unit``
    says, caps the peak B1 the excitation and refocusing pulses are fitted
    to, which lengthens a pulse that peaks above it (``pypulseqpp``'s
    ``b1_fitted`` and ``adiabatic_fitted``); without it the cap is the
    scanner's ``max_b1``, and with neither the pulses are not limited. One
    above the scanner's leaves the scanner's.
    ``design_module_<role>_max_grad``, in the units of ``max_grad``, and
    ``design_module_<role>_max_b1``, in µT, cap the sequence modules of that
    role (``pypulseqpp.with_module_caps``) with the same margin as the
    scan-wide design limits: a module's role is its class name or the
    ``role`` it was built with, and modules of other roles keep the scan-wide
    limits. ``design_b1_by_role`` is read by the design calls, not here: a
    derated ``design_max_b1`` arrives already split across roles.
    ``design_period_<name>_us`` is
    a period a scanner asked back for the
    :class:`pulserver.design.DesignPeriod` named ``name``, which
    :func:`pulserver.design.design_period` reads from the result in s. The
    result is then
    derated by ``pypulseqpp.apply_system_derates``: the gradient amplitude,
    the slew rate and the peak B1 are designed to ``pypulseqpp.MAX_GRAD_DERATE``,
    ``MAX_SLEW_DERATE`` and ``MAX_B1_DERATE`` of them, a margin the modules
    that derate again do not take a second time. ``max_slew``, in Hz/m/s,
    caps the slew rate of the result further: the slew rate a design that
    exceeded the nerve-stimulation or slew-rate limit is made again under.
    The checks hold the
    waveforms played in the physical frame to the scanner's ``max_grad`` and
    ``max_slew`` themselves, and the design's identity and manifest record
    the limits as the scanner sent them.

    The nerve model, its limit and the forbidden bands of
    :func:`check_limits` ride on the result as ``pns_model``, ``pns_limit``
    and ``forbidden_bands``, which the modules that play a periodic gradient
    train design its period and ramp slew rate to.

    Under a sequencer timing that ends a segment early inside its quiet tail
    (``segment_quiet_margin_us`` at 0 or more), the result carries the
    silence a segment that another follows at once must end on, which the
    readout modules end each repetition on and include in its shortest TR:
    ``segment_dead_time`` is ``segment_gap_us``, ``segment_ringdown_time``
    is ``segment_tail_us`` plus ``segment_quiet_margin_us``, and
    ``rf_ssp_clearance`` and ``adc_ssp_clearance`` are ``segment_rf_tail_us``
    and ``segment_adc_tail_us``, all in s.

    Raises
    ------
    ValueError
        If the limits are malformed, as :func:`split_limits` raises.
    """
    system, _, checked = split_limits(limits)
    ceilings = _design_ceilings(limits)
    if any_rotation:
        ceilings |= _design_ceilings(limits, _ANY_ROTATION)
    if _DESIGN_B1 in limits:
        system = pp.cap_system(system, max_b1=float(limits[_DESIGN_B1]), b1_unit="uT")
    if ceilings:
        derated = pp.Opts(**{**_scanner_arguments(limits), **ceilings})
        system = pp.cap_system(
            system,
            max_grad=derated.max_grad,
            max_slew=derated.max_slew,
            grad_unit="Hz/m",
            slew_unit="Hz/m/s",
        )
    floors = _design_times(limits)
    if floors:
        system = copy.copy(system)
        for name, value in floors.items():
            setattr(system, name, max(getattr(system, name), value))
    timing = checked.sequencer_timing
    if timing is not None and timing.ends_early:
        system = copy.copy(system)
        system.segment_dead_time = 1e-6 * timing.gap_us
        system.segment_ringdown_time = 1e-6 * (timing.tail_us + timing.quiet_margin_us)
        system.rf_ssp_clearance = 1e-6 * timing.rf_tail_us
        system.adc_ssp_clearance = 1e-6 * timing.adc_tail_us
    system = pp.apply_system_derates(system)
    modules = _module_caps(limits)
    if modules:
        system = pp.with_module_caps(system, modules)
    if max_slew is not None and max_slew < system.max_slew:
        system = pp.cap_system(system, max_slew=max_slew, slew_unit="Hz/m/s")
    periods = _design_periods(limits)
    if periods:
        system = copy.copy(system)
        system.design_periods = periods
    if checked.pns is not None or checked.bands:
        system = copy.copy(system)
        system.pns_model = checked.pns
        system.pns_limit = checked.pns_limit
        system.forbidden_bands = tuple(checked.bands)
    return system


def _module_caps(limits: Mapping[str, Any]) -> dict[str, dict[str, float | str]]:
    """Return the module ceilings a scanner sent, as ``pypulseqpp.with_module_caps`` takes them."""
    caps: dict[str, dict[str, float | str]] = {}
    for key, value in limits.items():
        match = _DESIGN_MODULE.fullmatch(key)
        if not match:
            continue
        role, name = match.groups()
        if name == "max_grad":
            hz_per_m = pp.Opts(
                **{**_scanner_arguments(limits), "max_grad": float(value)}
            )
            caps.setdefault(role, {}).update(
                max_grad=hz_per_m.max_grad * pp.MAX_GRAD_DERATE, grad_unit="Hz/m"
            )
        else:
            caps.setdefault(role, {}).update(
                max_b1=float(value) * pp.MAX_B1_DERATE, b1_unit="uT"
            )
    return caps


def _design_periods(limits: Mapping[str, Any]) -> dict[str, float]:
    """Return the periods a scanner asked back, in s by name."""
    found = {}
    for key, value in limits.items():
        match = _DESIGN_PERIOD.fullmatch(key)
        if match:
            found[match.group(1)] = 1e-6 * float(value)
    return found


def follows_poses(limits: Mapping[str, Any]) -> bool:
    """Whether a scan under these limits follows the poses its reconstruction publishes, ``pmc_enable``.

    A sequence that sets ``EnablePmc`` is then turned during the scan, by
    rotations its design and its check never saw: it is designed under the
    any-rotation limits of :func:`design_system`, and
    :func:`pulserver.ir.check` holds it to every rotation.
    """
    return bool(int(float(limits.get("pmc_enable", 0))))


def _scanner_arguments(limits: Mapping[str, Any]) -> dict[str, Any]:
    prefixes = ("ir_", "design_", *_CHECK_PREFIXES)
    return {
        k: v for k, v in limits.items() if not k.startswith(prefixes) and k not in _SITE
    }


def _design_ceilings(
    limits: Mapping[str, Any], keys: Mapping[str, str] = _DESIGN_LIMITS
) -> dict[str, float]:
    """Return the design limits of ``keys`` as ``pypulseqpp.Opts`` arguments, ``max_grad`` and ``max_slew``."""
    unknown = [
        k
        for k in limits
        if k.startswith("design_")
        and k not in _DESIGN_LIMITS
        and k not in _ANY_ROTATION
        and k not in _DESIGN_TIMES
        and k != _DESIGN_B1
        and k != _DESIGN_B1_BY_ROLE
        and not _DESIGN_PERIOD.fullmatch(k)
        and not _DESIGN_MODULE.fullmatch(k)
    ]
    if unknown:
        raise ValueError(f"not design limits: {unknown}")
    _design_times(limits)
    periods = [
        k for k in limits if _DESIGN_PERIOD.fullmatch(k) or _DESIGN_MODULE.fullmatch(k)
    ]
    for key in (*_ANY_ROTATION, _DESIGN_B1, *periods):
        if key in limits and not float(limits[key]) > 0.0:
            raise ValueError(f"the design limit {key} must be positive: {limits[key]}")
    if (
        _DESIGN_B1_BY_ROLE in limits
        and not 0.0 <= float(limits[_DESIGN_B1_BY_ROLE]) < 1.0
    ):
        raise ValueError(
            f"{_DESIGN_B1_BY_ROLE} is a floor in [0, 1): {limits[_DESIGN_B1_BY_ROLE]}"
        )
    if "pmc_enable" in limits and float(limits["pmc_enable"]) not in (0.0, 1.0):
        raise ValueError(f"pmc_enable must be 0 or 1, not {limits['pmc_enable']!r}")
    ceilings = {}
    for key, name in keys.items():
        if key in limits:
            value = float(limits[key])
            if not value > 0.0:
                raise ValueError(f"the design limit {key} must be positive: {value}")
            ceilings[name] = value
    return ceilings


def _design_times(limits: Mapping[str, Any]) -> dict[str, float]:
    """Return the design dead times as ``pypulseqpp.Opts`` attributes, in s."""
    floors = {}
    for key, name in _DESIGN_TIMES.items():
        if key in limits:
            value = float(limits[key])
            if not value >= 0.0:
                raise ValueError(
                    f"the design limit {key} must not be negative: {value}"
                )
            floors[name] = value
    return floors


def check_limits(limits: Mapping[str, Any]) -> ir.CheckLimits:
    """Read the check limits among a call's limits: PNS model, forbidden bands, ADC spacing, VOP and acoustic entries.

    - ``pns_chronaxie`` (s), ``pns_rheobase`` (T/m/s) and optionally
      ``pns_alpha`` give a chronaxie nerve model. The chronaxie is one value;
      the rheobase and the alpha are one value, used for every axis, or three
      separated by spaces, one per physical axis. ``pns_<axis>_<field>``, for
      the axes ``x``, ``y`` and ``z`` and the fields of a SAFE description
      (``a1``-``a3``, ``tau1``-``tau3`` in ms, ``stim_limit`` in T/m/s,
      ``g_scale``), give a SAFE one. ``pns_limit`` is the largest response
      allowed, as a fraction of the model's threshold, 1 by default.
    - ``forbidden_band_<n>`` is one band: its physical axis (``x``, ``y``,
      ``z``, or ``all``), its lowest and highest frequency in Hz and,
      optionally, the largest amplitude allowed in it in mT/m, separated by
      spaces.
    - ``vop_file`` is a ``.mat`` or ``.npz`` file of VOPs the host can read,
      whose SAR ratios :func:`pulserver.ir.sar_ratios` writes into the cache;
      ``vop_drive_per_hz`` the relative channel drive per Hz of RF amplitude,
      one value or one per channel, 1 by default; and ``vop_default_shim`` the
      magnitude and phase in radians of each channel's weight for a pulse
      played without an RF shim, equal weights by default. Values are
      separated by spaces. ``vop_coil`` is the transmit configuration the
      scanner reports, which the VOP file's ``transmit`` metadata must name.
      ``vop_head_limit`` and ``vop_local_limit`` are the scanner's head and
      local SAR limits in W/kg in its current operating mode.
    - ``pmc_enable``, a site setting, says whether a scan follows the poses
      its reconstruction publishes (:func:`follows_poses`).
    - ``segment_gap_us``, ``segment_tail_us``, ``segment_min_wait_us``,
      ``segment_raster_us``, ``segment_rf_tail_us``, ``segment_adc_tail_us``,
      ``segment_trigger_tail_us`` and ``segment_quiet_margin_us`` are the
      sequencer's segment timing in µs (:class:`pulserver.ir.SequencerTiming`);
      ``segment_gap_us`` is required with any of them. :func:`split_limits`
      also passes the timing to the conversion, which then keeps the time the
      file states or refuses it.
    - ``adc_gap_us`` is the least time in µs from the end of one ADC to the
      start of the next that the scanner's receiver can start a readout in.
    - ``ir_wave_max_samples`` and ``ir_wave_raster_us``, the waveform memory
      :func:`split_limits` also reads, bound the length of one arbitrary
      gradient.
    - ``acoustic_file`` is an HDF5 file of the gradient coil's acoustic
      transfer function the host can read, and ``acoustic_interval_us`` the
      sampling interval in µs its bins refer to; :func:`pulserver.ir.check`
      holds the sound pressure level to its limits through it, and
      :func:`pulserver.ir.spl_levels` gives the levels the cache carries.

    Raises
    ------
    ValueError
        If a key of those families is not one of them, a model mixes the two
        kinds or misses a field, a band or a shim is malformed, VOP limits
        are given without a file, or an acoustic file without its interval.
    """
    keys = [k for k in limits if k.startswith(_CHECK_PREFIXES)]
    unknown = [
        k
        for k in keys
        if k
        not in (*_CHRONAXIE, "pns_limit", *_VOP, *_ACOUSTIC, *_SEGMENT, "adc_gap_us")
        and not _SAFE.fullmatch(k)
        and not _BAND.fullmatch(k)
    ]
    if unknown:
        raise ValueError(f"not check limits: {unknown}")
    arguments: dict[str, Any] = {
        "pns": _nerve_model(limits),
        "follows_poses": follows_poses(limits),
    }
    segment = {
        name: int(limits[key]) for key, name in _SEGMENT.items() if key in limits
    }
    if segment:
        if "gap_us" not in segment:
            raise ValueError("a segment timing needs segment_gap_us")
        arguments["sequencer_timing"] = ir.SequencerTiming(**segment)
    if "pns_limit" in limits:
        arguments["pns_limit"] = float(limits["pns_limit"])
    numbered = sorted(
        (k for k in keys if _BAND.fullmatch(k)), key=lambda k: int(k.rsplit("_", 1)[1])
    )
    arguments["bands"] = tuple(_band(str(limits[k])) for k in numbered)
    if "vop_file" in limits:
        arguments["vops"] = Path(str(limits["vop_file"]))
        drive = [float(v) for v in str(limits.get("vop_drive_per_hz", 1.0)).split()]
        arguments["drive_per_hz"] = drive[0] if len(drive) == 1 else tuple(drive)
        if "vop_default_shim" in limits:
            arguments["default_shim"] = _shim(str(limits["vop_default_shim"]))
        if "vop_coil" in limits:
            arguments["vop_coil"] = str(limits["vop_coil"])
        for key in ("vop_head_limit", "vop_local_limit"):
            if key in limits:
                arguments[key] = float(limits[key])
    elif any(k.startswith("vop_") for k in keys):
        raise ValueError("the vop_ limits need a vop_file")
    if ("acoustic_file" in limits) != ("acoustic_interval_us" in limits):
        raise ValueError("acoustic_file and acoustic_interval_us are given together")
    if "adc_gap_us" in limits:
        arguments["adc_gap"] = float(limits["adc_gap_us"]) / 1e6
    if "ir_wave_max_samples" in limits and "ir_wave_raster_us" in limits:
        arguments["wave_memory"] = (
            int(limits["ir_wave_max_samples"])
            * float(limits["ir_wave_raster_us"])
            / 1e6
        )
    if "acoustic_file" in limits:
        arguments["acoustic"] = Path(str(limits["acoustic_file"]))
        arguments["acoustic_interval"] = float(limits["acoustic_interval_us"]) / 1e6
    return ir.CheckLimits(**arguments)


def _nerve_model(limits: Mapping[str, Any]) -> Any:
    chronaxie = {
        name: float(limits[k]) if name in _SHARED else _one_or_per_axis(k, limits[k])
        for k, name in _CHRONAXIE.items()
        if k in limits
    }
    safe = [_SAFE.fullmatch(k) for k in limits]
    safe = {m.groups(): float(limits[m.group(0)]) for m in safe if m}
    if chronaxie and safe:
        raise ValueError("a PNS model is a chronaxie model or a SAFE one, not both")
    if chronaxie:
        return safety.ChronaxieModel(**chronaxie)
    if safe:
        fields = ("a1", "a2", "a3", "tau1", "tau2", "tau3", "stim_limit", "g_scale")
        missing = [
            f"pns_{axis}_{field}"
            for axis in "xyz"
            for field in fields
            if (axis, field) not in safe
        ]
        if missing:
            raise ValueError(f"the SAFE model misses {missing}")
        return SimpleNamespace(
            **{
                axis: SimpleNamespace(**{f: safe[axis, f] for f in fields})
                for axis in "xyz"
            }
        )
    return None


def _one_or_per_axis(key: str, value: Any) -> float | tuple[float, float, float]:
    """Read a nerve coefficient given as one value or as one per physical axis."""
    values = [float(v) for v in str(value).split()]
    if len(values) == 1:
        return values[0]
    if len(values) == 3:
        return (values[0], values[1], values[2])
    raise ValueError(f"{key} is one value or one per physical axis: {value!r}")


def _shim(text: str) -> tuple[complex, ...]:
    try:
        values = [float(v) for v in text.split()]
    except ValueError:
        values = []
    if not values or len(values) % 2:
        raise ValueError(
            f"a default shim is a magnitude and a phase per channel: {text!r}"
        )
    return tuple(
        cmath.rect(magnitude, phase)
        for magnitude, phase in zip(values[::2], values[1::2], strict=True)
    )


def _band(text: str) -> safety.ForbiddenBand:
    words = text.split()
    try:
        if len(words) not in (3, 4) or words[0] not in ("x", "y", "z", "all"):
            raise ValueError
        low, high, *tolerance = (float(w) for w in words[1:])
    except ValueError:
        raise ValueError(
            f"a forbidden band is an axis, two frequencies and a tolerance: {text!r}"
        ) from None
    axis = None if words[0] == "all" else words[0]
    return safety.ForbiddenBand(axis, low, high, tolerance[0] if tolerance else 0.0)
