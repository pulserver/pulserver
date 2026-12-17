"""The slew rate a design is lowered to when it exceeds the nerve-stimulation or slew-rate limit."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

from . import _memo

#: Designs made again at a lower slew rate modelled on the readings, and
#: again at a lower one where the plugin cannot make the layout, before a
#: request is refused.
PASSES = 3

#: Fraction of each limit a lowered slew rate aims at: the response a model
#: predicts is not the response the design then plays.
TARGET = 0.95

#: The readings of :func:`pulserver.ir.check_limits` a lower slew rate eases.
READINGS = ("pns", "slew", "vector_slew")


#: The readings of :func:`pulserver.ir.check_limits` no slew rate eases.
AMPLITUDES = ("grad", "vector_grad")

#: Fraction of the last slew rate tried that a design is lowered to when its
#: nerve response did not fall with the slew rate: the gradient setting it is
#: designed under a slew-rate ceiling of its own, below the slew rates tried,
#: which a model of the response cannot see.
STEP = 0.5

#: Fraction of the previous nerve response below which a lowered design's
#: response counts as having fallen with the slew rate.
_FALLEN = 0.99

# The entries of :mod:`pulserver.host._memo` the remembered slew rates are.
_KIND = "slew"


def exceeds(readings: Mapping[str, float], held: float = 1.0) -> bool:
    """Whether a lower slew rate could bring a design within its limits.

    A reading a lower slew rate eases is above ``held`` of its limit, the
    limit itself by default, and no gradient amplitude is above its limit,
    which no slew rate brings down.
    """
    return any(readings.get(key, 0.0) > held for key in READINGS) and not any(
        readings.get(key, 0.0) > 1.0 for key in AMPLITUDES
    )


def unresponsive(samples: Sequence[tuple[float, Mapping[str, float]]]) -> bool:
    """Whether the nerve response of the last of ``samples`` did not fall although its slew rate did."""
    if len(samples) < 2:
        return False
    (s0, r0), (s1, r1) = samples[-2], samples[-1]
    before, after = r0.get("pns", 0.0), r1.get("pns", 0.0)
    return s1 < s0 and after > 0.0 and after >= _FALLEN * before


def lowered(samples: Sequence[tuple[float, Mapping[str, float]]]) -> float:
    """Return the slew rate the next design is made under, from the designs made so far.

    Each sample is the slew rate a design was made under and its readings,
    each a fraction of its limit. Slew rate scales the peak slew rates in
    proportion. The nerve response of a ramp of amplitude step ``dG`` at slew
    rate ``S`` is ``dG / (rheobase (chronaxie + dG / S))``, so a response
    follows ``A S / (S + x)``, a straight line in ``1 / S``: two designs fix
    it, and one is extrapolated as proportional, which, the response being
    concave in ``S``, never lowers it enough, so a second pass then fits the
    line. The slew rate returned brings every reading past its limit to
    :data:`TARGET` of it, and is below the last one tried. A nerve response
    that did not fall with the slew rate (:func:`unresponsive`) is set by a
    gradient designed under a lower ceiling of its own; the slew rate is then
    lowered by :data:`STEP` until it reaches that gradient.
    """
    slew, readings = samples[-1]
    candidates = [
        slew * TARGET / readings[k]
        for k in ("slew", "vector_slew")
        if readings.get(k, 0.0) > 1.0
    ]
    nerve = [(s, r["pns"]) for s, r in samples if r.get("pns", 0.0) > 0.0]
    if readings.get("pns", 0.0) > 1.0:
        candidates.append(slew * STEP if unresponsive(samples) else _nerve_slew(nerve))
    chosen = min(candidates) if candidates else slew * TARGET
    return min(chosen, slew * TARGET)


def fitted(
    samples: Sequence[tuple[float, Mapping[str, float]]],
    limit: float,
    nerve: tuple[float, float] | None = None,
    response: float | None = None,
) -> float:
    """Return the slew rate, at most ``limit``, at which the readings of the last of ``samples`` reach :data:`TARGET` of their limits, as modelled.

    The slew rate may be above the last one tried, where its readings leave
    room, or below it. A slew-rate reading past its limit scales in
    proportion; one within its limit holds nothing back, the design limits
    bounding it already. The nerve response, wherever it is read, follows
    ``A S / (S + x)`` (:func:`lowered`): through the last two samples that
    state it, or through the last alone with ``x`` known -- ``response``, the
    ``x`` an earlier search found (:func:`response_of`), or else that of one
    ramp, ``A`` times the rheobase and the limit, with ``nerve`` the rheobase
    in the unit of the slew rates and the largest response allowed. A nerve
    response past :data:`TARGET` that did not fall with the slew rate is
    lowered by :data:`STEP`, as in :func:`lowered`.
    """
    slew, readings = samples[-1]
    candidates = [
        slew * TARGET / readings[k]
        for k in ("slew", "vector_slew")
        if readings.get(k, 0.0) > 1.0
    ]
    felt = [(s, r["pns"]) for s, r in samples if r.get("pns", 0.0) > 0.0]
    if readings.get("pns", 0.0) > TARGET and unresponsive(samples):
        candidates.append(slew * STEP)
    elif felt and readings.get("pns", 0.0) > 0.0:
        candidates.append(_nerve_slew(felt, nerve, response))
    return min([*candidates, limit])


def refined(
    samples: Sequence[tuple[float, Mapping[str, float]]],
    nerve: tuple[float, float] | None = None,
    below: float = TARGET,
) -> float | None:
    """Return the slew rate a lowered design that reads under ``below`` of its limits is raised to, ``None`` where it is not.

    A response held by a gradient under a slew-rate ceiling of its own falls
    by :data:`STEP`, or by a line fitted across that ceiling, further than
    needed, so the design lowered to may read well under its limits. Under
    the ceiling the response follows the slew rate again: it is modelled on
    the last sample alone, as one ramp under ``nerve`` (:func:`fitted`), and
    raised onto :data:`TARGET`, at most to the slew rate tried before it.
    ``None`` where the last design was not lowered from the one before it,
    or one of its readings reaches ``below``.
    """
    if len(samples) < 2 or not samples[-1][0] < samples[-2][0]:
        return None
    slew, readings = samples[-1]
    if any(readings.get(k, 0.0) >= below for k in READINGS):
        return None
    raised = fitted(samples[-1:], samples[-2][0], nerve)
    return raised if raised > slew else None


def response_of(samples: Sequence[tuple[float, Mapping[str, float]]]) -> float | None:
    """Return the ``x`` of the nerve response ``A S / (S + x)`` through the last two of ``samples`` that state one, ``None`` where they fix none."""
    felt = [(s, r["pns"]) for s, r in samples if r.get("pns", 0.0) > 0.0]
    line = _line(felt)
    return None if line is None else line[0] / line[1]


def _line(samples: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """Return the slope and intercept of the line through the last two samples in ``(1/S, 1/response)``, ``None`` where it models no nerve response.

    A nerve response rises with the slew rate and levels off: the slope and
    the intercept, ``x / A`` and ``1 / A``, are positive.
    """
    if len(samples) < 2:
        return None
    (s0, r0), (s1, r1) = samples[-2], samples[-1]
    if s0 == s1 or r0 == r1:
        return None
    slope = (1.0 / r1 - 1.0 / r0) / (1.0 / s1 - 1.0 / s0)
    intercept = 1.0 / r1 - slope / s1
    if not slope > 0.0 or not intercept > 0.0:
        return None
    return slope, intercept


def _nerve_slew(
    samples: Sequence[tuple[float, float]],
    nerve: tuple[float, float] | None = None,
    response: float | None = None,
) -> float:
    """Return the slew rate at which the nerve response modelled on ``samples`` reaches :data:`TARGET`; see :func:`lowered`.

    The line through the last two samples where they fix one; else the
    response through the last sample with ``x`` as ``response`` or, without
    it, as one ramp's under ``nerve``; else, a response taken as proportional
    to the slew rate. Infinite where the modelled response never reaches
    :data:`TARGET`.
    """
    slew, reading = samples[-1]
    line = _line(samples)
    if line is not None:
        slope, intercept = line
        inverse = (1.0 / TARGET - intercept) / slope
        return 1.0 / inverse if inverse > 0.0 else float("inf")
    if response is None and nerve is not None:
        rheobase, limit = nerve
        # One ramp: A = dG / (rheobase chronaxie limit) and x = dG / chronaxie.
        floor = reading * limit * rheobase
        if slew > floor > 0.0:
            response = reading * slew / (slew - floor) * limit * rheobase
    if response is None or not response > 0.0:
        return slew * TARGET / reading
    scale = reading * (slew + response) / slew
    return TARGET * response / (scale - TARGET) if scale > TARGET else float("inf")


class Remembered:
    """The slew rate each request was last lowered to, so a design starts from what its validation found.

    A request is a key built by :func:`key`. Kept in this process for the
    most recent requests and, under a warm server, among the entries its
    calls keep (:mod:`pulserver.host._memo`), where the call that generates a
    request finds what the call that validated it left. A request searched
    and left at the design limits is remembered as such, with no slew rate.
    ``kind`` names the entries, for a value other than a slew rate kept the
    same way.
    """

    def __init__(self, size: int = 256, kind: str = _KIND) -> None:
        self._size = size
        self._kind = kind
        self._slews: OrderedDict[Hashable, float | None] = OrderedDict()
        self._lock = threading.Lock()

    def entry(self, key: str) -> tuple[bool, float | None]:
        """Return whether a request was searched, and the slew rate it was lowered to, ``None`` if it was not lowered."""
        found, slew = _memo.read(self._kind, key)
        if found:
            return True, None if slew is None else float(slew)
        with self._lock:
            if key not in self._slews:
                return False, None
            self._slews.move_to_end(key)
            return True, self._slews[key]

    def get(self, key: str) -> float | None:
        """Return the slew rate a request was lowered to, ``None`` if it was not."""
        return self.entry(key)[1]

    def put(self, key: str, slew: float | None) -> None:
        """Remember the slew rate a request was lowered to, or that it was searched and not lowered."""
        with self._lock:
            self._slews[key] = slew
            self._slews.move_to_end(key)
            while len(self._slews) > self._size:
                self._slews.popitem(last=False)
        _memo.write(self._kind, key, slew)


def key(
    variant: Hashable, limits: Mapping[str, Any], request: Mapping[Any, Any]
) -> str:
    """Return the key a request is remembered by: its plugin and options, limits and requested values."""
    return json.dumps(
        [
            repr(variant),
            sorted((str(k), str(v)) for k, v in limits.items()),
            sorted((str(k), str(v)) for k, v in request.items()),
        ]
    )
