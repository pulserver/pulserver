"""The design calls of an interpreter host process, each a function of its inputs.

A call returns the reply the interpreter parses: the text blocks of
:mod:`pulserver.protocol` and one status line. Nothing outlives a call but
the designs it adds to a :class:`~pulserver.host.DesignStore` and, under a
warm server, what the server keeps for the calls after it
(``_memo``): the replies of ``list`` and ``validate``, the
RF a plugin lists, the slew rate each request was lowered to, whether a
plugin's TR may be padded, the module-role plans of a derated peak B1, what
a plugin keeps of its own, such as the effective TE and RMS angle of a solved
echo train, and the SLR pulses pypulseqpp designed.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import logging
import math
import re
import shutil
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pypulseqpp as pp
from pypulseqpp import safety

from .. import __version__, _plugins, ir
from .._accelerators import require
from .._plugins import PluginPath
from ..design import SequencePlugin, load_sequence_plugin
from ..design._entries import is_option
from ..design._plugin import OptionError, requested_options
from ..ir._calibration import receive_calibration_sequence
from ..ir._checks import (
    _RASTERS,
    RESONANCE_WINDOW,
    SplLevels,
    _resonance,
    enables_pmc,
    played_over,
    sar_ratios,
    spl_levels,
)
from ..ir._convert import _payload, _played_time, _read_chain, _write_cache, played_time
from ..mrd._sequence import designed_chain
from ..protocol import (
    TRPreset,
    UIParam,
    format_listing,
    format_validation,
    format_values,
    parse_values,
)
from ..protocol._keys import ProtocolKey
from ..protocol._prescription import prescribed_offset, prescribed_rotation
from ..protocol._schema import Parameter
from ..protocol._wire import Validation, format_rf_definitions
from . import _b1_roles, _memo, _slew
from ._blocks import import_averages, parse_import
from ._limits import design_system, follows_poses, split_limits
from ._padding import pads_tr
from ._push import push as push_design
from ._store import DesignStore, design_identity

_log = logging.getLogger("pulserver.host")

# The file name the interpreter loads in a design.
_ENTRY = "sequence.seq"


class CallError(Exception):
    """A design call that fails with an ``ERROR`` reply."""


def plugin_path(plugins: PluginPath, plugin: str) -> Path:
    """Return the file of a scanner-sequence plugin, ``<plugin>.py`` of the first of ``plugins`` holding it.

    Raises
    ------
    CallError
        If the name is not a plugin name or no directory holds it.
    """
    try:
        return _plugins.find(plugins, plugin)
    except (ValueError, FileNotFoundError) as error:
        raise CallError(str(error)) from None


class _Variant(NamedTuple):
    """A plugin file, the options it is loaded with, by name, and a digest of what the file holds (:func:`_content`).

    The digest makes a variant, and everything kept under it, the plugin the
    file holds when the call reads it: another plugin staged at the same
    path, or a link moved to another file, is another variant whatever
    modification time the file shows.
    """

    path: str
    options: tuple[tuple[str, Any], ...] = ()
    content: str = ""


def _content(path: Path | str) -> str:
    """Return a digest of what the plugin file at ``path`` holds, a link followed.

    Its modification time does not tell plugins apart: an installer gives
    every file it extracts the same one, and a copy can keep it.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _variant(plugins: PluginPath, plugin: str, block: str = "") -> _Variant:
    """Return the plugin file of ``plugin`` and the options the option entries of ``block`` ask for.

    The option entries are those of the plugin loaded at its defaults; the
    other lines of ``block`` are not read here.

    Raises
    ------
    CallError
        If an option entry does not hold the index of one of its choices.
    """
    path = str(plugin_path(plugins, plugin))
    content = _content(path)
    if not block:
        return _Variant(path, (), content)
    default = _plugin(_Variant(path, (), content))
    entries = {
        key: parameter
        for key, parameter in default.listing().items()
        if is_option(default.protocol.get(key))
    }
    try:
        values = parse_values(block, entries, unlisted="skip")
        options = requested_options(default.protocol, values)
    except ValueError as error:
        raise CallError(str(error)) from None
    changed = {n: v for n, v in options.items() if v != default.options[n]}
    return _Variant(path, tuple(sorted(changed.items())), content)


def list_protocol(
    plugins: PluginPath,
    plugin: str,
    limits: Mapping[str, Any] | None = None,
    rf_definitions: bool = False,
    block: str = "",
) -> str:
    """Reply ``PROTOCOL`` and the plugin's listing block, and its RF definitions where asked.

    The plugin is listed at the options the option entries of the value block
    ``block`` hold, its defaults for those it does not hold; the other lines
    of ``block`` are not read. The listing depends on the plugin file, those
    options and the installed packages only.
    With ``rf_definitions``, the ``[RfDefinitions]`` block of the plugin's
    evaluation at its default protocol under ``limits`` follows it, naming the
    definitions, and the peak amplitudes, the RF layouts of later validations
    refer to. The evaluation places every explicit saturation band the plugin
    offers, so the listing holds the band pulse a console plays without
    listing again. No block follows where the evaluation states no RF layout.
    Where it is invalid, a warning is logged and the listing is replied
    without the block. ``limits`` is not read unless the definitions are asked for.
    Under a warm server the reply is kept, and replied again to the same call
    while the plugin file, what it holds and the files the limits name are
    unchanged.

    Raises
    ------
    CallError
        If ``rf_definitions`` is asked without ``limits``.
    """
    if rf_definitions and limits is None:
        raise CallError(
            "the RF definitions are evaluated under scanner limits, and the call "
            "carries none"
        )
    limits = _read(limits) if rf_definitions else None
    key = _call_key("list", plugins, plugin, limits, block, rf_definitions)
    found, kept = _memo.read(_REPLIES, key)
    if found:
        if kept["warning"]:
            _log.warning("%s", kept["warning"])
        return kept["reply"]
    variant = _variant(plugins, plugin, block)
    reply = "PROTOCOL\n" + format_listing(_listing(variant))
    warning = None
    if rf_definitions:
        listed = _listed_rf(variant, limits)
        warning = _unlisted(listed, f"the RF definitions of {plugin} are not listed")
        if listed.block is not None:
            reply += listed.block
    _memo.write(_REPLIES, key, {"reply": reply, "warning": warning})
    return reply


def validate(
    plugins: PluginPath,
    plugin: str,
    limits: Mapping[str, Any],
    block: str,
    rf_layout: bool = False,
    exam: str | None = None,
    grad_layout: bool = False,
    tr_padding: bool = False,
) -> str:
    """Reply ``VALID <seconds>`` or ``INVALID``, an ``INFO`` line and the value block.

    The plugin evaluates the request under the design limits; the sequence is
    not generated. The duration is ``?`` where the plugin states no scan time.
    With ``rf_layout``, a valid reply ends with the ``[RfLayout]`` block of the
    evaluation where the plugin states one, with amplitudes over the peaks the
    listing states, read by evaluating the plugin again at its default
    protocol. Where that evaluation is invalid, a warning is logged and the
    amplitudes are the layout's own. With ``grad_layout``, the
    ``[GradLayout]`` block of the evaluation follows where the plugin states
    one. With ``tr_padding``, a valid reply continues with the ``[Padding]``
    block: whether a longer TR lengthens only the pure delay closing each
    repetition (:func:`pulserver.host._padding.pads_tr`), found once per
    plugin variant, as last modified, under the design limits of the first
    call that asks, and kept in this process and, under a warm server, for
    the calls after it. ``exam`` is the directory of the current
    exam's cache, which the plugin's hooks read where they take it. The
    plugin is loaded at the options of ``block``, as ``list_protocol``
    loads it, and the block is read against that listing. Where the
    evaluation states a representative sequence and the plugin is not strict,
    the request is evaluated again at a lower slew rate while that sequence
    exceeds the nerve-stimulation or slew-rate limit, as ``generate``
    designs it, and the slew rate it ends at is where ``generate`` starts.
    A derated peak B1 is split across module roles by the last plan of the
    plugin variant (:func:`_by_role`); with ``plan_b1_roles`` set among the
    limits, the request is planned afresh and no kept reply answers it, as an
    interpreter warms the plan.

    Under a warm server the reply is kept, and replied again to the same call
    while the plugin file, what it holds and the files the limits name are
    unchanged, the request is still remembered at the slew rate the reply was
    evaluated under, which a ``generate`` that lowers it further changes,
    and, for a plugin whose hooks take ``exam``, the files of the exam's
    cache are.
    """
    limits = dict(limits)
    planning = bool(limits.pop(_b1_roles.PLAN, 0))
    limits = _read(limits)
    key = _call_key(
        "validate", plugins, plugin, limits, block, rf_layout, grad_layout, tr_padding
    )
    kept = None if planning else _kept_validation(key, exam)
    if kept is not None:
        return kept
    variant = _variant(plugins, plugin, block)
    listing = _listing(variant)
    request = _request(block, listing)
    designed = _by_role(variant, limits, request, exam, fresh=planning)
    validation = _validated(variant, designed, request, exam, lower=True)
    listed: list[float] = []
    if rf_layout and validation.valid and validation.rf_layout is not None:
        default = _listed_rf(variant, limits)
        _unlisted(
            default, f"the RF layout of {plugin} is not stated over the listed peaks"
        )
        listed = default.peaks
    reply = format_validation(
        validation,
        listing,
        rf_layout=rf_layout,
        listed_peak_hz=listed,
        grad_layout=grad_layout,
        tr_padding=_tr_padding(variant, designed)
        if tr_padding and validation.valid
        else None,
    )
    _keep_validation(key, reply, variant, designed, request, exam)
    return reply


def _by_role(
    variant: _Variant,
    limits: Mapping[str, Any],
    request: Mapping[ProtocolKey, Any],
    exam: str | None,
    fresh: bool = True,
) -> dict[str, Any]:
    """Return ``limits`` with a derated peak B1 split across module roles (:func:`_b1_roles.split`).

    The plan of a request is kept by :func:`_b1_roles.plan_key` for the life
    of the process and, under a warm server, for the calls after it
    (``_memo``). Without ``fresh``, as for a validation, a
    request not planned before takes the last plan of its plugin variant, so
    a protocol edit costs no extra evaluation; the first request of a variant
    is planned.
    """
    if not limits.get(_b1_roles.KEY):
        return dict(limits)
    family = json.dumps([repr(variant), _mtimes(variant)])

    def planned() -> _b1_roles.Plan | None:
        key = _b1_roles.plan_key(variant, _mtimes(variant), limits, request, exam)
        found, plan = _kept_plan(_PLANS, _ROLE_PLAN, key)
        if not found and not fresh:
            found, plan = _kept_plan(_LAST_PLANS, _LAST_ROLE_PLAN, family)
            if found:
                return plan
        if not found:
            scanner = _plugin(variant)
            plan = _b1_roles.plan(
                scanner, limits, request, exam, _any_rotation(limits, scanner)
            )
            _keep_plan(_PLANS, _ROLE_PLAN, key, plan)
        _keep_plan(_LAST_PLANS, _LAST_ROLE_PLAN, family, plan)
        return plan

    return _b1_roles.split(limits, planned)


#: The role plans of the requests a derated peak B1 was split for, oldest first.
_PLANS: dict[str, _b1_roles.Plan | None] = {}
_PLANS_KEPT = 256
#: The last plan of each plugin variant, which a validation not planned takes.
_LAST_PLANS: dict[str, _b1_roles.Plan | None] = {}


def _kept_plan(
    memory: dict[str, _b1_roles.Plan | None], kind: str, key: str
) -> tuple[bool, _b1_roles.Plan | None]:
    """Return whether a role plan is kept under ``key``, in this process or by the server's earlier calls, and the plan."""
    if key in memory:
        return True, memory[key]
    found, entry = _memo.read(kind, key)
    if not found:
        return False, None
    plan = (
        None
        if entry is None
        else _b1_roles.Plan(
            slack=dict(entry["slack"]),
            critical=tuple(entry["critical"]),
            share=float(entry["share"]),
            rest_peak=float(entry["rest_peak"]),
        )
    )
    memory[key] = plan
    return True, plan


def _keep_plan(
    memory: dict[str, _b1_roles.Plan | None],
    kind: str,
    key: str,
    plan: _b1_roles.Plan | None,
) -> None:
    if key not in memory and len(memory) >= _PLANS_KEPT:
        memory.pop(next(iter(memory)))
    memory[key] = plan
    _memo.write(
        kind,
        key,
        None
        if plan is None
        else {
            "slack": dict(plan.slack),
            "critical": list(plan.critical),
            "share": plan.share,
            "rest_peak": plan.rest_peak,
        },
    )


def _tr_padding(variant: _Variant, limits: Mapping[str, Any]) -> bool:
    """Return whether the TR of a plugin variant may be padded; see ``validate``."""
    key = json.dumps([repr(variant), _mtimes(variant)])
    if key in _PADDINGS:
        return _PADDINGS[key]
    found, allowed = _memo.read(_PADDING, key)
    if not found:
        allowed = pads_tr(_plugin(variant), design_system(limits))
        _memo.write(_PADDING, key, allowed)
    _PADDINGS[key] = bool(allowed)
    return bool(allowed)


#: Whether each plugin variant's TR may be padded, by variant and
#: modification time.
_PADDINGS: dict[str, bool] = {}


def generate(
    plugins: PluginPath,
    plugin: str,
    limits: Mapping[str, Any],
    block: str,
    store: DesignStore,
    push: str | None = None,
    exam: str | None = None,
) -> str:
    """Reply ``GENERATED <id>`` for the design a request resolves to.

    A design the scan of ``store`` already holds for the resolved protocol,
    the plugin's options, the plugin source, the package versions and the
    limits is returned without designing again.
    Otherwise the sequence is designed once, under the scanner limits
    capped by the design limits ``design_max_grad`` and ``design_max_slew``,
    or by their ``_any_rotation`` counterparts where the site follows
    motion-correction poses (``pmc_enable``) and the plugin's sequence sets
    ``EnablePmc`` (the manifest's ``design_rotation`` says which), and laid
    out with the design dead times, written in the logical frame,
    checked in the physical frame of the
    prescription rotation against the scanner limits with
    :func:`pulserver.ir.check_limits`, converted to the IR cache at the prescribed
    field-of-view offset, and stored in place of the scan's previous design.
    A request that resolves to other values
    is designed from the resolved values, so a design is a function of its
    identifier. With ``push``, the URL of a design intake, the design is sent
    there unless the intake holds it already. ``exam`` is passed as
    ``validate`` passes it; for a plugin whose hooks take it, the files of
    the exam's cache are part of the design's identity.

    A design whose only problems a lower slew rate eases -- nerve stimulation,
    slew rate on a physical axis or, for a scan following poses, summed over
    the axes -- is made again at a lower slew rate, at most
    ``_slew.PASSES`` times, starting where ``validate`` left the request,
    in this process or, under a warm server, in the call that validated it; a
    request no validation searched is searched here first as ``validate``
    searches it, on the representative sequence of its evaluation, so the
    scan is designed once wherever that sequence bounds it. Its other
    problems are checked again on each new design. Each file then
    sets ``DesignMaxSlew``, the slew rate per logical axis it was designed
    under in T/m/s, ``DesignMaxGrad``, the gradient amplitude per logical
    axis, in mT/m, and, where the design limits peak B1, ``DesignMaxB1``,
    the peak its pulses are fitted to, in µT -- each the limit with the
    design margin taken, not the design limit sent -- and, per period a
    scanner asked back, ``DesignPeriod<Name>``, the name in camel case, the
    period in s; the manifest
    records them and the passes. A strict
    plugin (:attr:`~pulserver.design.SequencePlugin.strict_limits`), whose
    files set ``StrictLimits``, or a design that sets ``StrictLimits`` itself,
    is refused as designed.

    A design whose streamed waves the conversion cannot load in time
    (``ir_wave_*``) is refused, naming the TR from which they would be; at a
    *Minimum* TR it is validated and designed again at that TR, at most
    ``_WAVE_RETRIES`` times, so its files, its resolved protocol and the
    manifest's ``scan_time`` state the TR it plays. ``validate`` states
    the shortest TR the evaluation finds, which can be shorter.

    Raises
    ------
    CallError
        If the request is invalid or the design fails a check, when nothing
        is stored; or if the design cannot be pushed, when it stays stored.
    """
    variant = _variant(plugins, plugin, block)
    listing = _listing(variant)
    request = _request(block, listing)
    limits = _read(limits)
    scanner = _plugin(variant)
    if not scanner.reads_exam:
        exam = None
    limits = _by_role(variant, limits, request, exam)
    strict = _declares_strict(scanner)
    remembered = _slew.key(variant, limits, request)
    ceiling = None if strict else _searched(variant, limits, request, exam)
    tried: list[tuple[float, dict[str, float]]] = []
    stepped = 0
    while True:
        try:
            reply = _generate_under(
                plugin,
                variant,
                listing,
                request,
                limits,
                scanner,
                store,
                push,
                exam,
                ceiling,
                len(tried) + stepped,
                strict,
            )
        except _Infeasible as error:
            # A layout the plugin cannot make at the lowered slew rate: lower
            # it again, without a reading to model the step on.
            if ceiling is None or stepped == _slew.PASSES:
                raise CallError(str(error)) from None
            _log.info("%s: %s; designing again at a lower slew rate", plugin, error)
            stepped += 1
            ceiling *= _slew.TARGET
            continue
        except _SlewExcess as excess:
            if strict or excess.strict or len(tried) == _slew.PASSES:
                raise CallError(str(excess)) from None
            tried.append((excess.slew, excess.readings))
            ceiling = _slew.lowered(tried)
            _log.info(
                "%s: designed at %.1f T/m/s, %s; designing again at %.1f T/m/s",
                plugin,
                excess.slew / excess.gamma,
                _readings_text(excess.readings),
                ceiling / excess.gamma,
            )
            continue
        if not strict:
            _LOWERED.put(remembered, ceiling)
            if ceiling is not None and (tried or stepped):
                # The scan asked for less than its evaluation did: the
                # plugin's next request is tried there first.
                _LOWERED.put(_slew.key(variant, limits, {}), ceiling)
        return reply


#: The slew rate each request was last lowered to.
_LOWERED = _slew.Remembered()


def _searched(
    variant: _Variant,
    limits: Mapping[str, Any],
    request: Mapping[ProtocolKey, Any],
    exam: str | None,
) -> float | None:
    """Return the slew rate the design of a request starts at: where its validation left it, searched here where none did.

    ``None`` is the design limits. A search that fails leaves the request
    there, and the design then meets what it failed on.
    """
    remembered = _slew.key(variant, limits, request)
    found, ceiling = _LOWERED.entry(remembered)
    if found:
        return ceiling
    try:
        _validated(variant, limits, request, exam, lower=True)
    except Exception as error:
        _log.info("the slew rate is not searched before the design: %s", error)
        return None
    return _LOWERED.get(remembered)


class _Infeasible(CallError):
    """A request the plugin's evaluation refuses."""


class _SlewExcess(CallError):
    """A design whose problems include one a lower slew rate eases."""

    def __init__(
        self,
        problems: str,
        slew: float,
        gamma: float,
        readings: dict[str, float],
        strict: bool,
    ) -> None:
        super().__init__(problems)
        self.slew = slew
        self.gamma = gamma
        self.readings = readings
        self.strict = strict


def _readings_text(readings: Mapping[str, float]) -> str:
    names = {"pns": "PNS", "slew": "slew rate", "vector_slew": "summed slew rate"}
    return ", ".join(
        f"{names[k]} at {100 * v:.0f} % of its limit"
        for k, v in readings.items()
        if k in names
    )


def _declares_strict(scanner: SequencePlugin) -> bool:
    """Whether a plugin asks for its designs to be refused as designed, :attr:`~pulserver.design.SequencePlugin.strict_limits`."""
    return bool(getattr(type(scanner), "strict_limits", False))


def _sets_strict(chain: list[tuple[Path, pp.Sequence]]) -> bool:
    """Whether a file of a chain sets ``StrictLimits``."""
    for _, sequence in chain:
        value = sequence.definitions.get("StrictLimits")
        if value is not None and any(float(v) != 0.0 for v in np.ravel(value)):
            return True
    return False


def _generate_under(
    plugin,
    variant,
    listing,
    request,
    limits,
    scanner,
    store,
    push,
    exam,
    ceiling,
    passes,
    strict,
):
    """Resolve, design, check and store a request with the slew rate capped at ``ceiling``; see ``generate``."""
    _, options, _ = split_limits(limits)
    design = design_system(
        limits, any_rotation=_any_rotation(limits, scanner), max_slew=ceiling
    )
    requested = {key: p.value for key, p in listing.items() if p.editable}
    requested.update(request)
    validation = scanner.validate(design, requested, exam)
    if validation.valid and validation.values != requested:
        validation = scanner.validate(design, validation.values, exam)
    if not validation.valid:
        raise _Infeasible(validation.info)
    shortest = requested.get(UIParam.TR) == TRPreset.MINIMUM
    for _ in range(_WAVE_RETRIES):
        try:
            return _generate(
                plugin,
                limits,
                listing,
                scanner,
                variant,
                validation,
                store,
                push,
                exam,
                design,
                passes,
                strict,
            )
        except _SlewExcess:
            raise
        except (CallError, ValueError) as error:
            # The conversion raises a waveform memory it cannot load in time.
            longer = _tr_for_wave_loading(str(error), validation.values, options)
            if longer is None:
                raise
            if not shortest:
                raise CallError(
                    f"{error}; the waves stream in at a TR of about "
                    f"{1e-3 * longer:.1f} ms or more"
                ) from None
            retried = scanner.validate(
                design, {**validation.values, UIParam.TR: longer}, exam
            )
            if not retried.valid:
                raise
            _log.info(
                "%s: the shortest TR leaves no time to stream the waves in; "
                "designing at TR %.3f ms",
                plugin,
                1e-3 * longer,
            )
            validation = retried
    raise CallError(f"the waves of {plugin} cannot be streamed in at any TR tried")


#: Designs generate tries, lengthening the shortest TR, before it gives up on
#: streaming the waves in.
_WAVE_RETRIES = 6

_WAVE_LATE = re.compile(r"loading its waves ends ([0-9.]+) us after it starts")


def _tr_for_wave_loading(
    problem: str, values: Mapping[Any, Any], options: Mapping[str, Any]
) -> int | None:
    """Return the TR (us) at which the waves a problem says load late would load in time, or None.

    The loading may take ``headroom`` of the playout's time, so each microsecond
    late takes ``1 / headroom`` more of TR, and a tenth more as margin.
    """
    found = _WAVE_LATE.search(problem)
    budget = options.get("wave_budget")
    tr = values.get(UIParam.TR)
    if found is None or budget is None or tr is None or float(tr) <= 0:
        return None
    late_us = float(found.group(1))
    return math.ceil(float(tr) + 1.1 * late_us / float(budget.headroom))


def _generate(
    plugin,
    limits,
    listing,
    scanner,
    variant,
    validation,
    store,
    push,
    exam,
    design,
    passes=0,
    strict=False,
):
    """Design under ``design``, check, convert and store ``validation``'s values; see ``generate``.

    Raises :class:`_SlewExcess` for a design whose problems include one a
    lower slew rate eases.
    """
    system, options, checked = split_limits(limits)
    any_rotation = _any_rotation(limits, scanner)
    slew = round(design.max_slew / design.gamma, 4)
    designed = _designed_limits(design)
    definitions: dict[str, Any] = {"DesignMaxSlew": slew}
    definitions["DesignMaxGrad"] = designed["design_max_grad_mt_per_m"]
    if designed["design_max_b1_ut"] is not None:
        definitions["DesignMaxB1"] = designed["design_max_b1_ut"]
    for name, period in getattr(design, "design_periods", {}).items():
        camel = "".join(word[:1].upper() + word[1:] for word in name.split("_"))
        definitions[f"DesignPeriod{camel}"] = period
    if strict:
        definitions["StrictLimits"] = 1
    source = _source(variant)
    identified = dict(validation.values)
    identified["design_max_slew_t_per_m_per_s"] = slew
    if scanner.options:
        identified["options"] = dict(scanner.options)
    if exam is not None:
        identified["exam"] = _exam_digest(exam)
    identity = design_identity(plugin, identified_limits(limits), identified, source)
    found = store.find(identity)
    if found is not None:
        return f"GENERATED {_pushed(store, found, push)}\n"
    staged = store.stage()
    try:
        accepted, paths, written = scanner._design(
            design, validation.values, staged, exam, definitions
        )
        if not accepted.valid:
            raise CallError(accepted.info)
        # The sequences as written stand for the files. The conversion moves
        # them to the offset in place, which changes only RF and ADC offsets
        # and phases; the check then rotates them in place and reads only
        # gradients and timing.
        chain = designed_chain(written)
        offset = prescribed_offset(validation.values)
        rotation = prescribed_rotation(validation.values)
        readings: dict[str, float] = {}
        played: dict[str, Any] = {}
        problems = _check_and_convert(
            paths[0],
            system,
            checked,
            offset,
            options,
            rotation,
            chain,
            readings,
            played,
        )
        if problems:
            if _slew.exceeds(readings):
                raise _SlewExcess(
                    "; ".join(problems),
                    design.max_slew,
                    design.gamma,
                    readings,
                    strict or _sets_strict(chain),
                )
            raise CallError("; ".join(problems))
        (staged / "resolved.protocol").write_text(
            format_values(validation.values, listing)
        )
        manifest = {
            **_record(limits),
            "plugin": plugin,
            "options": dict(scanner.options),
            "source": source,
            "dependencies": _dependencies(variant),
            "scan_time": validation.duration,
            "fov_offset_mm": [1e3 * value for value in offset],
            "design_rotation": "any" if any_rotation else "prescribed",
            "design_max_slew_t_per_m_per_s": slew,
            **designed,
            "slew_passes": passes,
            "strict_limits": strict or _sets_strict(chain),
            **played,
        }
        design = store.commit(identity, staged, manifest)
    except BaseException:
        store.discard(staged)
        raise
    return f"GENERATED {_pushed(store, design, push)}\n"


def _designed_limits(design: pp.Opts) -> dict[str, float | None]:
    """Return the gradient amplitude in mT/m and the peak B1 in µT a design is made under, the margin taken; the B1 ``None`` where none is set.

    ``design`` is derated (:func:`design_system`), so its ``max_b1`` is the
    peak the pulses are fitted to.
    """
    peak = getattr(design, "max_b1", None)
    return {
        "design_max_grad_mt_per_m": round(1e3 * design.max_grad / design.gamma, 4),
        "design_max_b1_ut": None
        if peak is None
        else round(1e6 * peak / design.gamma, 4),
    }


def import_chain(
    limits: Mapping[str, Any],
    block: str,
    store: DesignStore,
    push: str | None = None,
) -> str:
    """Reply ``IMPORTED <id>`` for a sequence file, its chain and their IR cache.

    The files are identified by their names and contents, the prescription
    and averages of the import block, and the installed pypulseqpp and
    pulserver that check and convert them (:func:`_installed_source`). A
    chain the scan of ``store`` already holds is returned; otherwise it is copied, its main sequence, the last file, is
    played as many times as the block's ``nex`` line asks, written into its
    block table as binary Pulseq, and the chain is checked and converted as
    ``generate`` does, stored and pushed as ``generate`` stores and
    pushes it. The first
    file is also reachable as ``sequence.seq``.

    Raises
    ------
    CallError
        If the block is malformed, a file cannot be read, or the chain fails
        a check, when nothing is stored; or if the design cannot be pushed.
    """
    try:
        first, offset_mm, rotation = parse_import(block)
        averages = import_averages(block)
    except ValueError as error:
        raise CallError(str(error)) from None
    limits = _read(limits)
    files = [Path(p) for p in _chain(str(first))]
    contents = [[f.name, hashlib.sha256(f.read_bytes()).hexdigest()] for f in files]
    values = {
        "import": contents,
        "fov_offset_mm": list(offset_mm),
        "fov_rotation": rotation.ravel().tolist(),
    }
    if averages > 1:
        values["nex"] = averages
    identity = design_identity(
        "", identified_limits(limits), values, _installed_source()
    )
    found = store.find(identity)
    if found is not None:
        return f"IMPORTED {_pushed(store, found, push)}\n"
    staged = store.stage()
    try:
        for file in files:
            shutil.copyfile(file, staged / file.name)
        if averages > 1:
            _play_averages(staged / files[-1].name, averages)
        entry = staged / _ENTRY
        if files[0].name != _ENTRY:
            entry.symlink_to(files[0].name)
        system, options, checked = split_limits(limits)
        offset = tuple(value * 1e-3 for value in offset_mm)
        problems = _check_and_convert(
            str(entry), system, checked, offset, options, rotation
        )
        if problems:
            raise CallError("; ".join(problems))
        manifest = {
            **_record(limits),
            "plugin": "",
            "source": str(first),
            "fov_offset_mm": list(offset_mm),
            "fov_rotation": rotation.ravel().tolist(),
        }
        design = store.commit(identity, staged, manifest)
    except BaseException:
        store.discard(staged)
        raise
    return f"IMPORTED {_pushed(store, design, push)}\n"


#: The limits that name a file.
_LIMIT_FILES = ("vop_file", "ir_vendor_file", "acoustic_file")


def identified_limits(limits: Mapping[str, Any]) -> dict[str, Any]:
    """Return limits with the digest of each file they name: the VOP, vendor and acoustic files.

    A design converted under one file is not the design of another file
    written to the same path.

    Raises
    ------
    CallError
        If a named file cannot be read.
    """
    identified = dict(limits)
    for key in _LIMIT_FILES:
        if key not in limits:
            continue
        try:
            content = Path(str(limits[key])).read_bytes()
        except OSError as error:
            raise CallError(f"cannot read the {key}: {error}") from None
        identified[f"{key}_sha256"] = hashlib.sha256(content).hexdigest()
    return identified


def answer_design_call(name: str, **inputs: Any) -> tuple[int, str]:
    """Process one design command and return its exit status and reply text.

    The command-specific keyword arguments are passed to ``list_protocol``,
    ``validate``, ``generate`` or ``import_chain``. Failure, including a
    plugin exception, returns an ``ERROR`` line.

    Parameters
    ----------
    name : str
        ``list``, ``validate``, ``generate`` or ``import``.
    **inputs
        Keyword arguments of the requested command.

    Returns
    -------
    tuple of (int, str)
        Exit status (0 on success, 1 on error) and reply text.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from pulserver import host
    >>> source = '''
    ... import pypulseqpp as pp
    ... from pulserver.design import Evaluation, SequencePlugin, Int
    ... from pulserver.protocol import UIParam
    ...
    ... def delay(system=None, *, n_repetitions=4):
    ...     seq = pp.Sequence(system)
    ...     for _ in range(n_repetitions):
    ...         seq.add_block(pp.make_delay(1e-3))
    ...     return seq
    ...
    ... class Delay(SequencePlugin):
    ...     protocol = {UIParam.NX: Int("n_repetitions", default=4, range_min=1, range_max=64)}
    ...
    ...     def evaluate(self, system, protocol):
    ...         return Evaluation(protocol, 1e-3 * protocol.arguments["n_repetitions"])
    ...
    ...     def generate(self, system, protocol):
    ...         return delay(system, **protocol.arguments)
    ... '''
    >>> with tempfile.TemporaryDirectory() as plugins:
    ...     _ = (Path(plugins) / "delay.py").write_text(source)
    ...     status, reply = host.answer_design_call("list", plugins=plugins, plugin="delay")
    ...     failed = host.answer_design_call("list", plugins=plugins, plugin="absent")[0]
    >>> status, reply.splitlines()[:3]
    (0, ['PROTOCOL', '[Protocol]', 'nx: int|typein|4|1|64|1|'])
    >>> failed
    1
    """
    calls = {
        "list": list_protocol,
        "validate": validate,
        "generate": generate,
        "import": import_chain,
    }
    try:
        return 0, calls[name](**inputs)
    except Exception as error:
        text = " ".join(str(error).split()) or type(error).__name__
        return 1, f"ERROR {text}\n"


def _pushed(store: DesignStore, design: str, push: str | None) -> str:
    if push:
        try:
            push_design(store, design, push)
        except (OSError, ValueError) as error:
            raise CallError(
                f"design {design} is stored but not pushed: {error}"
            ) from None
    return design


def _request(
    block: str, listing: Mapping[ProtocolKey, Parameter]
) -> dict[ProtocolKey, Any]:
    try:
        return parse_values(block, listing)
    except ValueError as error:
        raise CallError(str(error)) from None


def _read(limits: Mapping[str, Any]) -> dict[str, Any]:
    """Return limits after checking that they are scanner limits, options and check limits."""
    try:
        split_limits(limits)
    except (TypeError, ValueError) as error:
        raise CallError(str(error)) from None
    return dict(limits)


def _record(limits: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "limits": dict(limits),
        "versions": {"pulserver": __version__, "pypulseqpp": pp.__version__},
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


@lru_cache(maxsize=32)
def _cached(variant: _Variant, mtimes_ns: tuple[int, ...]) -> SequencePlugin:  # noqa: ARG001 -- part of the key
    return load_sequence_plugin(Path(variant.path), dict(variant.options))


def _mtimes(variant: _Variant) -> tuple[int, ...]:
    """Return the modification time of the plugin file of a variant, which changes when it is edited."""
    return (Path(variant.path).stat().st_mtime_ns,)


def _plugin(variant: _Variant) -> SequencePlugin:
    """Return the plugin of a variant, imported again when its file was modified or holds another plugin.

    Raises
    ------
    CallError
        If the plugin does not take the variant's options.
    """
    try:
        return _cached(variant, _mtimes(variant))
    except OptionError as error:
        raise CallError(f"{variant.path}: {error}") from None


def _listing(variant: _Variant) -> dict[ProtocolKey, Parameter]:
    return _plugin(variant).listing()


def _dependencies(variant):
    from .._site_packages import manifest

    return manifest(variant.path)


def _source(variant: _Variant) -> str:
    """Return a digest of the code that designs with the plugin of a variant.

    Covers the plugin file, the installed pypulseqpp and pulserver
    (:func:`_installed_source`), declared requirements and site-library
    installation metadata. Other imports need a dependency declaration to
    identify their installed distribution.
    """
    digest = hashlib.sha256(Path(variant.path).read_bytes())
    dependencies = _dependencies(variant)
    if dependencies:
        digest.update(json.dumps(dependencies, sort_keys=True).encode())
    digest.update(_installed_source().encode())
    return digest.hexdigest()


def _installed_source() -> str:
    """Return a digest of the installed pypulseqpp and pulserver: their versions and every Python file."""
    digest = hashlib.sha256(
        f"pypulseqpp {pp.__version__} pulserver {__version__}".encode()
    )
    digest.update(_package_sources(_designing_packages()).encode())
    return digest.hexdigest()


def _designing_packages() -> tuple[Path, ...]:
    """Return the directories of the installed pypulseqpp and pulserver packages."""
    return Path(pp.__file__).parent, Path(__file__).resolve().parent.parent


def _package_sources(packages: tuple[Path, ...]) -> str:
    """Return a digest of every ``.py`` file under ``packages``, by path within its package.

    A file replaced in place, its package's version unchanged, changes the
    digest; byte-compiled caches are left out.
    """
    digest = hashlib.sha256()
    for package in packages:
        for path in sorted(package.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            content = path.read_bytes()
            name = f"{package.name}/{path.relative_to(package).as_posix()}"
            digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def _validated(
    variant: _Variant,
    limits: Mapping[str, Any],
    request: Mapping[ProtocolKey, Any],
    exam: str | None = None,
    lower: bool = False,
) -> Validation:
    """Return the validation of a request under the design limits.

    With ``lower``, a plugin that is not strict and whose evaluation states a
    representative sequence is evaluated again at a lower slew rate while
    that sequence, rotated to the prescription, exceeds the nerve-stimulation
    or slew-rate limit. Each slew rate is modelled on the readings taken so
    far (:func:`pulserver.host._slew.lowered`): the first on one reading,
    with the nerve response the plugin's last search found or else that of
    one ramp under the nerve model, so a request is mostly evaluated twice,
    at the design limits and at the slew rate it keeps. A lowered design
    whose readings stay under :data:`_NEAR` of their limits is evaluated once
    more at the slew rate :func:`pulserver.host._slew.refined` raises it to,
    kept where every reading stays within :data:`_HELD` of its limit.

    A request searched before is evaluated at the slew rate it ended at. One
    that was not is evaluated first at the slew rate the plugin's last
    request under these limits ended at, and keeps it where every reading is
    within its limit and one reaches :data:`_NEAR` of it; where none does,
    the slew rate is raised once, as modelled. A reading is held to
    :data:`_HELD` of its limit, not to the limit: the representative sequence
    bounds the nerve response of the scan, not its slew rate on every
    oblique prescription. The slew rate a valid request
    ends at is remembered for ``generate``, and for the plugin's next
    request, which starts where the readings of this one, fitted, reach
    their target. A request still past :data:`_HELD` of a limit after
    ``_slew.PASSES`` passes is invalid, as is one whose representative
    sequence, rotated, plays a gradient amplitude past its limit.
    """
    scanner = _plugin(variant)
    any_rotation = _any_rotation(limits, scanner)
    if not lower or _declares_strict(scanner):
        design = design_system(limits, any_rotation=any_rotation)
        return scanner.validate(design, request, exam)
    remembered = _slew.key(variant, limits, request)
    family = _slew.key(variant, limits, {})
    system, _, checked = split_limits(limits)
    limit = design_system(limits, any_rotation=any_rotation).max_slew
    nerve = _nerve(checked, system)
    response = _RESPONSES.get(family)
    found, ceiling = _LOWERED.entry(remembered)
    # A slew rate tried because the plugin's last request ended there.
    guessed = not found and _LOWERED.get(family) is not None
    if guessed:
        ceiling = _LOWERED.get(family)
    tried: list[tuple[float, dict[str, float]]] = []
    stepped = 0
    # The ceiling, validation and sequence of a design lowered by the step,
    # while the slew rate it is raised to is evaluated.
    kept = None
    while True:
        design = design_system(limits, any_rotation=any_rotation, max_slew=ceiling)
        validation, _, sequence = scanner._evaluated(design, request, exam)
        if kept is not None and (not validation.valid or sequence is None):
            ceiling, validation, sequence = kept
            break
        if not validation.valid and guessed:
            # Not a slew rate this request is laid out at: it is searched
            # from the design limits.
            guessed, ceiling, tried = False, None, []
            continue
        if not validation.valid and ceiling is not None and stepped < _slew.PASSES:
            # A layout the plugin cannot make at the lowered slew rate.
            stepped += 1
            ceiling *= _slew.TARGET
            continue
        if (
            not validation.valid
            or sequence is None
            or _sets_strict([(Path(), sequence)])
        ):
            break
        readings = _representative_readings(
            sequence,
            system,
            checked,
            prescribed_rotation(validation.values),
            any_rotation,
        )
        tried.append((design.max_slew, readings))
        amplitude = max(readings.get(k, 0.0) for k in _slew.AMPLITUDES)
        if kept is not None:
            # The raised design: kept where every reading stays within
            # :data:`_HELD` of its limit, else the stepped one is.
            if _slew.exceeds(readings, _HELD) or amplitude > 1.0:
                tried.pop()
                ceiling, validation, sequence = kept
            break
        if amplitude > 1.0:
            return Validation(
                False,
                None,
                f"gradient amplitude at {100 * amplitude:.0f} % of its limit on a "
                "physical axis at the prescribed orientation, which no slew rate eases",
                validation.values,
            )
        if _slew.exceeds(readings, _HELD) and len(tried) > _slew.PASSES:
            return Validation(
                False,
                None,
                f"no slew rate tried keeps the design within {_HELD:.0%} of its limits: "
                f"{_readings_text(readings)} at {design.max_slew / design.gamma:.1f} T/m/s",
                validation.values,
            )
        if _slew.exceeds(readings, _HELD):
            ceiling = _slew.fitted(
                tried, design.max_slew * _slew.TARGET, nerve, response
            )
        elif (raised := _slew.refined(tried, nerve, _NEAR)) is not None:
            kept = (ceiling, validation, sequence)
            ceiling = raised
        elif guessed and len(tried) == 1 and _eased(readings) < _NEAR:
            # The plugin's last request asked for less than this one may
            # play: its slew rate is raised to where the readings allow.
            raised = _slew.fitted(tried, limit, nerve, response)
            ceiling = None if raised >= limit else raised
        else:
            break
        _log.debug(
            "evaluated at %.1f T/m/s, %s; evaluating again at %.1f T/m/s",
            design.max_slew / design.gamma,
            _readings_text(readings),
            (limit if ceiling is None else ceiling) / design.gamma,
        )
    if validation.valid:
        _LOWERED.put(remembered, ceiling)
        _LOWERED.put(family, _next(family, tried, ceiling, limit))
        validation = _with_segment_timing(validation, sequence, limits)
        validation = _with_resonance(validation, sequence, limits)
    return validation


def _with_resonance(
    validation: Validation, sequence: Any, limits: Mapping[str, Any]
) -> Validation:
    """Return ``validation`` refused where the representative sequence, played without end, drives a forbidden band.

    The representative is repeated until it spans two resonance windows, so a
    repetition shorter than a window is read as the steady train the scan
    plays, and read in the prescribed frame as the check at download reads
    the scan, naming the band and the periods that clear it. Nothing changes
    without bands or a sequence.
    """
    if sequence is None:
        return validation
    system, _, checked = split_limits(limits)
    if not checked.bands:
        return validation
    opts = copy.copy(system)
    for name in _RASTERS:
        setattr(opts, name, getattr(sequence, name))
    problems = _resonance(
        played_over(sequence, 2.0 * RESONANCE_WINDOW),
        opts,
        checked,
        prescribed_rotation(validation.values),
    )
    if not problems:
        return validation
    return Validation(False, None, "; ".join(problems), validation.values)


def _with_segment_timing(
    validation: Validation, sequence: Any, limits: Mapping[str, Any]
) -> Validation:
    """Return ``validation`` refused where a segment of the representative sequence cannot keep its time.

    The representative sequence is segmented as the conversion segments it,
    under the limits' sequencer timing (``played_time``), so
    a protocol whose design the conversion would refuse for a gap neither a
    quiet tail nor a pure delay gives back is invalid, with the conversion's
    reason. Nothing changes without a timing or a sequence, or where the
    representative cannot be segmented.
    """
    if sequence is None:
        return validation
    system, options, _ = split_limits(limits)
    if "timing" not in options:
        return validation
    path = Path("evaluated.seq")
    try:
        played_time(path, system, designed=[(path, sequence)], **options)
    except require("SegmentTimingError") as refusal:
        return Validation(False, None, str(refusal), validation.values)
    except ValueError:
        return validation
    return validation


#: The slew rate of a plugin's last request is kept for the next request
#: only when its readings reach this fraction of their limits: below it the
#: gradients would be slower than the limits ask.
_NEAR = 0.85

#: The fraction of its limit a reading of the representative sequence is
#: held to, by every pass of the search and by what it accepts at the end.
#: The representative bounds the nerve response of the scan, and its slew
#: rate and amplitude on an axis-aligned prescription. On an oblique one,
#: where a physical axis sums the logical ones, the scan plays the edge of
#: k-space the representative does not: over random rotations it read up to
#: 11 % more slew rate on a physical axis. The margin takes up the first
#: 3 % of that; past it the check of the generated design finds the excess
#: and ``generate`` lowers the slew rate again.
_HELD = 0.97

#: The ``x`` of the nerve response ``A S / (S + x)`` the last search of each
#: plugin under given limits found, which the next search models its first
#: step on.
_RESPONSES = _slew.Remembered(kind="nerve")


def _eased(readings: Mapping[str, float]) -> float:
    """Return the largest of the readings a lower slew rate eases."""
    return max(readings.get(key, 0.0) for key in _slew.READINGS)


def _nerve(checked: ir.CheckLimits, system: pp.Opts) -> tuple[float, float] | None:
    """Return the rheobase of a chronaxie nerve model, in the unit of the system's slew rate, and the largest response allowed; ``None`` for another model or none.

    The rheobase is that of the axis that responds most.
    """
    model = checked.pns
    if not isinstance(model, safety.ChronaxieModel):
        return None
    rheobase = np.atleast_1d(model.rheobase) / np.atleast_1d(model.alpha)
    return float(rheobase.min()) * system.gamma, float(checked.pns_limit)


def _next(
    family: str,
    tried: list[tuple[float, dict[str, float]]],
    ceiling: float | None,
    limit: float,
) -> float | None:
    """Return the slew rate the plugin's next request is evaluated at first, from the search of this one.

    The slew rate this request ended at; or, where its search read the nerve
    response at two slew rates and that response is what holds the slew rate
    down, the slew rate at which the response through them reaches its
    target, which the next request reads before it keeps it. The response is
    remembered for the plugin's next search.
    """
    found = _slew.response_of(tried)
    if found is None:
        return ceiling
    _RESPONSES.put(family, found)
    readings = tried[-1][1]
    if readings.get("pns", 0.0) < _eased(readings):
        return ceiling
    fitted = _slew.fitted(tried, limit)
    return None if fitted >= limit else fitted


def _representative_readings(
    sequence: pp.Sequence,
    system: pp.Opts,
    checked: ir.CheckLimits,
    rotation: Any,
    any_rotation: bool,
) -> dict[str, float]:
    """Return the gradient readings of a representative sequence rotated to the prescription, as :func:`pulserver.ir.check_limits` fills its ``readings``."""
    opts = copy.copy(system)
    for name in _RASTERS:
        setattr(opts, name, getattr(sequence, name))
    turned = sequence
    if rotation is not None:
        turned = pp.TransformFOV(
            rotation=np.asarray(rotation, dtype=float)
        ).apply_to_sequence(sequence, in_place=False)
    readings: dict[str, float] = {}
    turns = any_rotation and enables_pmc(sequence)
    for check, name in (
        (safety.check_max_grad, "grad"),
        (safety.check_max_slew, "slew"),
    ):
        _, found = check(turned, opts)
        if found.limit > 0:
            readings[name] = found.per_axis.value / found.limit
            if turns:
                readings[f"vector_{name}"] = found.vector.value / found.limit
    if checked.pns is not None:
        _, nerve = safety.check_pns(turned, checked.pns, system=opts)
        readings["pns"] = nerve.peak.value / checked.pns_limit
    return readings


def _any_rotation(limits: Mapping[str, Any], scanner: SequencePlugin) -> bool:
    """Whether ``scanner`` is designed for every rotation: the site follows poses and the plugin sets ``enable_pmc``."""
    return follows_poses(limits) and type(scanner).enable_pmc


def _exam_digest(exam: str) -> str:
    """Return a digest of the name, size and modification time of each file of an exam's cache."""
    digest = hashlib.sha256()
    for entry in sorted(Path(exam).glob("*")):
        if entry.is_file():
            stat = entry.stat()
            digest.update(f"{entry.name} {stat.st_size} {stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


class _ListedRf(NamedTuple):
    """The RF the listing of a plugin states: the ``[RfDefinitions]`` block, ``None`` where its default protocol states no RF layout, the peak of each definition in Hz, and why its default protocol is invalid, ``None`` where it is valid."""

    block: str | None
    peaks: list[float]
    problem: str | None


def _listed_rf(variant: _Variant, limits: Mapping[str, Any]) -> _ListedRf:
    """Return the RF of the plugin's evaluation at its default protocol, the RF the listing states.

    Every explicit saturation band the plugin offers is placed: which bands
    play is the console's choice, made without listing again, so the pulse
    they play must be listed whichever it places. The evaluation is made
    once per variant, as last modified, and limits: in this process and,
    under a warm server, by the first call that asks.
    """
    key = json.dumps([repr(variant), _mtimes(variant), _limits_key(limits)])
    found, kept = _memo.read(_LISTED_RF, key)
    if found:
        return _ListedRf(*kept)
    evaluated = _default_validation(
        variant, _mtimes(variant), tuple(sorted(limits.items()))
    )
    layout = evaluated.rf_layout
    listed = _ListedRf(
        None if layout is None else format_rf_definitions(layout.instances),
        []
        if layout is None
        else [float(definition.peak_hz) for definition in layout.instances.definitions],
        None if evaluated.valid else evaluated.info,
    )
    _memo.write(_LISTED_RF, key, list(listed))
    return listed


def _unlisted(listed: _ListedRf, unavailable: str) -> str | None:
    """Log and return a warning that begins with ``unavailable`` where the default protocol of a plugin is invalid; ``None`` where it is valid."""
    if listed.problem is None:
        return None
    warning = f"{unavailable}: its default protocol is invalid: {listed.problem}"
    _log.warning("%s", warning)
    return warning


# The kinds of entries a warm server keeps (``_memo``).
_REPLIES = "reply"
_LISTED_RF = "listed-rf"
_PADDING = "tr-padding"
_ROLE_PLAN = "b1-role-plan"
_LAST_ROLE_PLAN = "b1-role-last-plan"


def _limits_key(limits: Mapping[str, Any]) -> list[Any]:
    """Return limits as a kept entry is keyed on them: their values, and when each file they name was last modified."""
    named = []
    for key in _LIMIT_FILES:
        if key in limits:
            try:
                stat = Path(str(limits[key])).stat()
            except OSError:
                named.append([key, None, None])
            else:
                named.append([key, stat.st_mtime_ns, stat.st_size])
    return [sorted((str(k), str(v)) for k, v in limits.items()), named]


def _call_key(
    name: str,
    plugins: PluginPath,
    plugin: str,
    limits: Mapping[str, Any] | None,
    block: str,
    *flags: bool,
) -> str:
    """Return the key the reply of a ``list`` or ``validate`` call is kept under: the plugin file as last modified and what it holds, the limits, the block and which of its blocks are asked for.

    The block holds the options the plugin is loaded with, so the key covers
    them; the packages are those the server imported before it kept anything.
    """
    if not _memo.kept():
        return ""
    path = plugin_path(plugins, plugin)
    return json.dumps(
        [
            name,
            str(path),
            path.stat().st_mtime_ns,
            _content(path),
            None if limits is None else _limits_key(limits),
            block,
            [bool(flag) for flag in flags],
        ]
    )


def _kept_validation(key: str, exam: str | None) -> str | None:
    """Return the reply kept for a ``validate`` call, ``None`` where none is or it no longer holds.

    It holds while the request is remembered at the slew rate the reply was
    evaluated under and, for a plugin that reads the exam's cache, the files
    of the cache are unchanged.
    """
    found, kept = _memo.read(_REPLIES, key)
    if not found:
        return None
    if list(_LOWERED.entry(kept["request"])) != kept["slew"]:
        return None
    if kept["exam"] is not False and kept["exam"] != _exam_state(exam):
        return None
    return kept["reply"]


def _keep_validation(
    key: str,
    reply: str,
    variant: _Variant,
    limits: Mapping[str, Any],
    request: Mapping[ProtocolKey, Any],
    exam: str | None,
) -> None:
    """Keep the reply of a ``validate`` call with what it holds under; see :func:`_kept_validation`."""
    if not _memo.kept():
        return
    remembered = _slew.key(variant, limits, request)
    kept = {
        "reply": reply,
        "request": remembered,
        "slew": list(_LOWERED.entry(remembered)),
        "exam": _exam_state(exam) if _plugin(variant).reads_exam else False,
    }
    _memo.write(_REPLIES, key, kept)


def _exam_state(exam: str | None) -> str | None:
    return None if exam is None else _exam_digest(exam)


@lru_cache(maxsize=32)
def _default_validation(
    variant: _Variant,
    mtimes_ns: tuple[int, ...],  # noqa: ARG001 -- part of the key
    limits: tuple,
) -> Validation:
    mask = _listing(variant).get(UIParam.EXSAT_MASK)
    placed = {} if mask is None else {UIParam.EXSAT_MASK: int(mask.range_max)}
    return _validated(variant, dict(limits), placed)


def _play_averages(path: Path, averages: int) -> None:
    """Rewrite the sequence file at ``path`` as binary Pulseq, played ``averages`` times in its block table."""
    seq = pp.io.read(str(path))
    seq.expand_repeats(averages)
    pp.io.write(seq, str(path), binary=True, remove_duplicates=False)


def _chain(first: str) -> list[str]:
    return [str(path) for path in ir.chain_files(first)]


def _check_and_convert(
    seq_path: str,
    system: pp.Opts,
    checked: ir.CheckLimits,
    fov_offset: tuple[float, float, float],
    options: dict[str, Any],
    rotation: Any,
    designed: list[tuple[Path, pp.Sequence]] | None = None,
    readings: dict[str, float] | None = None,
    record: dict[str, Any] | None = None,
) -> list[str]:
    """Check the chain in the frame of ``rotation`` while its cache is written; return the problems.

    ``readings`` is filled as :func:`pulserver.ir.check_limits` fills it.

    The chain is ``designed`` when given, else read once from ``seq_path`` and
    verified. A receive calibration generated from it
    (``receive_calibration_sequence``) joins it as its last
    subsequence, so it is checked, costed and written like any other. Its
    sound pressure levels are taken first, held to the limits by the check
    and written into the cache. The cache is segmented from copies of the
    chain moved to ``fov_offset`` while the check rotates the chain in place.
    Where the limits state the sequencer's segment
    timing, the time the chain plays (``played_time``) is
    put into ``record`` as ``played_time_s``, beside ``blocks_time_s``.
    """
    if designed is None:
        designed = _read_chain(Path(seq_path), True)
    calibration = receive_calibration_sequence([s for _, s in designed], system)
    if calibration is not None:
        designed = [
            *designed,
            (Path(seq_path).with_name("prescan_calibration.seq"), calibration),
        ]
    levels = (
        None
        if checked.acoustic is None
        else spl_levels(seq_path, system, checked, designed, rotation)
    )
    writer = _converting(
        seq_path, system, checked, fov_offset, options, designed, levels
    )
    timing = checked.sequencer_timing
    with ThreadPoolExecutor(2) as pool:
        cache = pool.submit(writer)
        # The libraries are copied here, before the check rotates the chain.
        played = (
            None
            if timing is None or record is None
            else pool.submit(
                _played_time,
                _payload(Path(seq_path), system, False, None, designed),
                system,
                **options,
            )
        )
        problems = ir.check_limits(
            seq_path,
            system,
            rotation=rotation,
            limits=checked,
            designed=designed,
            spl_levels=levels,
            readings=readings,
        )
        cache.result()
        if played is not None:
            found = played.result()
            record["played_time_s"] = found.played
            record["blocks_time_s"] = found.blocks
    return problems


def _converting(
    seq_path: str,
    system: pp.Opts,
    checked: ir.CheckLimits,
    fov_offset: tuple[float, float, float],
    options: dict[str, Any],
    designed: list[tuple[Path, pp.Sequence]],
    spl_levels: list[SplLevels] | None,
) -> Callable[[], Path]:
    """Move the chain to ``fov_offset`` and return the call that writes its cache.

    The cache carries the chain's SAR ratios, taken here before the move, and
    ``spl_levels``.
    """
    ratios = (
        None
        if checked.vops is None
        else sar_ratios(seq_path, system, checked, designed)
    )
    payload = _payload(Path(seq_path), system, True, fov_offset, designed)
    return partial(
        _write_cache,
        seq_path,
        system,
        payload,
        sar_ratios=ratios,
        spl_levels=spl_levels,
        **options,
    )
