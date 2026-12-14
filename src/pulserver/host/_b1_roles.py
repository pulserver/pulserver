"""The scan-wide peak B1 a scanner derates to, split across module roles: roles in slack first."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pypulseqpp as pp
from pypulseqpp import sequences

from ..design import _costs
from ..protocol import UIParam
from ._limits import design_system

#: The switch: the floor of the scanner's peak-B1 search, as a fraction of
#: the full peak B1. Absent or 0, the peak B1 is scan-wide.
KEY = "design_b1_by_role"
#: Set by a validation that plans its request afresh rather than take the last
#: plan of its plugin variant: an interpreter warming the plan.
PLAN = "plan_b1_roles"
_DESIGN_B1 = "design_max_b1"
_MODULE_B1 = "design_module_{}_max_b1"
#: A relative change of a reported value below this is no change: a longer
#: pulse can move a typed TE by a raster step.
_GROWTH = 1e-3

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Plan:
    """The roles of a request's RF and which of them a lower peak B1 lengthens.

    Attributes
    ----------
    slack
        Per role whose pulses, fitted to the floor of their own peak, leave
        every value the evaluation reports but the scan time as it is (TE,
        TE2, TR, TI, echo train): the highest peak B1 a design
        limit can lower, in µT, the peak of its pulses at the full peak B1
        over ``pypulseqpp.MAX_B1_DERATE``.
    critical
        Roles whose pulses, so fitted, change one of them or make the
        request invalid. A role whose pulses keep their energy under the
        ceiling is in neither.
    share
        The slack roles' share of the RF energy of the evaluation, pulses of
        no module included in the total.
    rest_peak
        The highest peak B1 a design limit can lower of the rest (critical
        roles and pulses of no module), in µT, as ``slack``.
    """

    slack: Mapping[str, float]
    critical: tuple[str, ...]
    share: float
    rest_peak: float = float("inf")


def full_b1(limits: Mapping[str, Any]) -> float | None:
    """Return the scanner's peak B1 in µT, ``None`` where the limits state none."""
    if "max_b1" not in limits:
        return None
    system = pp.Opts(
        max_b1=float(limits["max_b1"]), b1_unit=limits.get("b1_unit", "uT")
    )
    return system.max_b1 / system.gamma * 1e6


def caps(
    plan: Plan, b1: float, full: float, floor: float
) -> tuple[dict[str, float], float]:
    """Return the peak B1 of each slack role and of the rest, in µT, at the scan-wide ``b1``.

    The path from the full peak B1 down to ``floor`` of it lowers the slack
    roles over the first ``plan.share`` of its length, each from its own peak
    to ``floor`` of it, and the rest (critical roles and pulses of no module)
    over the remainder, from its peak (at most ``full``) to ``floor`` of
    ``full``, where ``b1`` ends too. The rest is never capped below ``b1``:
    its cap is also the cap of pulses the evaluation does not play (prescans
    of no module), which are derated at most as without the split. Every cap
    is non-increasing as ``b1`` falls. With nothing but slack roles, the rest
    takes ``b1``.
    """
    along = min(max((full - b1) / ((1.0 - floor) * full), 0.0), 1.0)
    share = plan.share
    first = 1.0 if share <= 0 else min(along / share, 1.0)
    rest = 0.0 if share >= 1 else max((along - share) / (1.0 - share), 0.0)
    slack = {
        role: min(peak, full) * (1.0 - first * (1.0 - floor))
        for role, peak in plan.slack.items()
    }
    if share >= 1:
        return slack, b1
    bottom = floor * full
    top = min(max(plan.rest_peak, bottom), full)
    return slack, max(top - rest * (top - bottom), b1)


def split(
    limits: Mapping[str, Any],
    planned: Any,
) -> dict[str, Any]:
    """Return ``limits`` with a derated ``design_max_b1`` split across module roles.

    Where ``design_b1_by_role`` holds the floor (0 < floor < 1) and
    ``design_max_b1`` is below the scanner's ``max_b1``, the roles of
    ``planned()`` (a :class:`Plan`, or ``None`` where the request has no role
    in slack) are capped along :func:`caps`: ``design_module_<role>_max_b1``
    for each slack role, the lower of its cap and a ceiling the limits carry,
    and ``design_max_b1`` the peak B1 of the rest, which pulses of no module
    take too. Otherwise ``limits`` are returned as they are.
    """
    floor = float(limits.get(KEY, 0) or 0)
    full = full_b1(limits)
    if not 0 < floor < 1 or _DESIGN_B1 not in limits or full is None:
        return dict(limits)
    b1 = float(limits[_DESIGN_B1])
    if b1 >= full:
        return dict(limits)
    plan = planned()
    if plan is None or not plan.slack:
        return dict(limits)
    slack, rest = caps(plan, b1, full, floor)
    split = dict(limits)
    split[_DESIGN_B1] = rest
    for role, cap in slack.items():
        key = _MODULE_B1.format(role)
        split[key] = min(cap, float(limits.get(key, cap)))
    _log.info(
        "peak B1 %.4g uT by role: %s; %s at %.4g uT",
        b1,
        ", ".join(f"{role} at {cap:.4g} uT" for role, cap in slack.items()),
        ",".join(plan.critical) or "the rest",
        rest,
    )
    return split


def plan(
    scanner: Any,
    limits: Mapping[str, Any],
    request: Mapping[Any, Any],
    exam: Any,
    any_rotation: bool,
) -> Plan | None:
    """Return the :class:`Plan` of a request, ``None`` where it plays no RF of a module.

    The request is evaluated at the full peak B1, its RF energy attributed to
    the module roles (over the RF layout where it states one, else over the
    first repetition of its representative sequence), then once per role with
    that role's pulses fitted to ``design_b1_by_role`` of their own peak.
    """
    full = full_b1(limits)
    floor = float(limits[KEY])
    base = {
        key: value
        for key, value in limits.items()
        if key not in (_DESIGN_B1, KEY, PLAN)
    }
    with sequences.record_modules() as modules:
        validation, _, sequence = scanner._evaluated(
            design_system(base, any_rotation=any_rotation), request, exam
        )
    if not validation.valid:
        return None
    costs = _costs_by_role(validation, sequence, modules)
    gamma = pp.Opts().gamma
    peaks = {
        role: cost.rf_peak / gamma * 1e6 / pp.MAX_B1_DERATE
        for role, cost in costs.items()
        if cost.rf_energy > 0
    }
    roles = [role for role in peaks if role is not None]
    if not roles:
        return None
    reference = _reported(validation)
    slack, critical = {}, []
    for role in roles:
        capped = {**base, _MODULE_B1.format(role): floor * min(peaks[role], full)}
        with sequences.record_modules() as held:
            trial, _, played = scanner._evaluated(
                design_system(capped, any_rotation=any_rotation), request, exam
            )
        if trial.valid:
            after = _costs_by_role(trial, played, held).get(role)
            if after is not None and after.rf_energy >= costs[role].rf_energy * (
                1 - 1e-6
            ):
                # Pulses a peak-B1 ceiling does not lengthen.
                continue
        if not trial.valid or _moved(reference, _reported(trial)):
            critical.append(role)
        else:
            slack[role] = peaks[role]
    total = sum(cost.rf_energy for cost in costs.values())
    share = sum(costs[role].rf_energy for role in slack) / total if total > 0 else 0.0
    rest = [peak for role, peak in peaks.items() if role not in slack]
    return Plan(slack, tuple(critical), share, rest_peak=max(rest, default=0.0))


def _costs_by_role(validation, sequence, modules) -> dict[str | None, pp.ModuleCost]:
    layout = validation.rf_layout
    if layout is not None and len(layout.instances.definition):
        return _costs._rf_by_role(layout, modules)
    if sequence is not None and sequence.num_blocks:
        return pp.module_costs(sequence, modules, _costs._repetitions(sequence)[0])
    return {}


def _reported(validation) -> dict[Any, float]:
    """Return the numeric values an evaluation reports, the scan time excepted.

    The plugin holds the timings the operator typed, so a role whose
    lengthening moves none of them leaves the contrast as prescribed, whatever
    the plugin calls TE. The scan time is left out: a prescan's own period may
    grow.
    """
    return {
        key: float(value)
        for key, value in (validation.values or {}).items()
        if key != UIParam.TA
        and isinstance(value, int | float)
        and not isinstance(value, bool)
    }


def _moved(before: Mapping[Any, float], after: Mapping[Any, float]) -> bool:
    return any(
        key not in after or abs(after[key] - value) > _GROWTH * abs(value)
        for key, value in before.items()
    )


def plan_key(
    variant: Any, mtimes: Any, limits: Mapping[str, Any], request, exam
) -> str:
    """Return the key a plan is kept under: everything it reads but the scan-wide peak B1."""
    kept = {
        key: value
        for key, value in limits.items()
        if key not in (_DESIGN_B1, PLAN)
        and not (key.startswith("design_module_") and key.endswith("_max_b1"))
    }
    return json.dumps(
        [
            repr(variant),
            mtimes,
            sorted(kept.items()),
            sorted(map(repr, request.items())),
            exam,
        ],
        default=str,
    )
