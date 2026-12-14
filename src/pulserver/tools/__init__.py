"""Small tools a scanner-sequence plugin builds its protocol and its evaluation from.

Each tool does one thing and is imported by name where a plugin uses it; no
plugin evaluates through another's code. The shipped plugins use them, and so
can a plugin outside pulserver.
"""

from . import _evaluation, _user
from ._bands import band_clear_tr
from ._evaluation import (
    achieved,
    arguments,
    axis_views,
    bandwidth_note,
    count_excitations,
    dummies,
    edge,
    extremes,
    first_readout,
    grad_repetition,
    nyquist_spokes,
    packets,
    pixel_bandwidth,
    repetitions_of,
    rf_layout,
    rf_power,
    stack_prescans,
    stretched_pair,
    three_d,
    turned,
    waved,
)
from ._fse import (
    SolvedTrain,
    bounding_train,
    check_centre_first,
    echo_train_layout,
    one_train,
    sar_burst,
    solved_train,
)
from ._saturation import band_entries, explicit_bands
from ._slab import slab
from ._user import (
    shortest_at_zero,
    user_entries,
    wave_entries,
)

#: The directions a readout turned about the slice axis is designed in.
DIRECTIONS = _evaluation.DIRECTIONS
#: Prescans of an EPI scan that image the whole stack or slab as volumes of
#: their own: the field pair and the single-band reference (SBRef).
STACK_PRESCANS = _evaluation.STACK_PRESCANS
#: The field pair among :data:`STACK_PRESCANS`, repeated at a period of its own,
#: ``field_pair``, which no layout of the TR states.
FIELD_PAIR = _evaluation.FIELD_PAIR
#: Each shared control: the arguments it binds, its name and its entry, at the
#: user CV of its place.
SHARED = _user.SHARED
#: Shared controls at a user CV of their own, by user CV, each as an entry of
#: :data:`SHARED`.
PLACED = _user.PLACED
#: The user CV of the wave-encoding amplitude, followed by that of its cycles.
WAVE = _user.WAVE
#: The first user CV a plugin's own controls take, after the shared ones.
OWN = _user.OWN
#: The user CV and console name of each shared option, as the keyword arguments
#: of :func:`~pulserver.design.option`.
OPTIONS = _user.OPTIONS
#: The name of the echo spacing of a gradient-echo train inside an inversion
#: shot: the repetition time of its lines.
LINE_SPACING = _user.LINE_SPACING

__all__ = [
    "DIRECTIONS",
    "FIELD_PAIR",
    "LINE_SPACING",
    "OPTIONS",
    "OWN",
    "PLACED",
    "SHARED",
    "STACK_PRESCANS",
    "WAVE",
    "SolvedTrain",
    "achieved",
    "arguments",
    "axis_views",
    "band_clear_tr",
    "band_entries",
    "bandwidth_note",
    "bounding_train",
    "check_centre_first",
    "count_excitations",
    "dummies",
    "echo_train_layout",
    "edge",
    "explicit_bands",
    "extremes",
    "first_readout",
    "grad_repetition",
    "nyquist_spokes",
    "one_train",
    "packets",
    "pixel_bandwidth",
    "repetitions_of",
    "rf_layout",
    "rf_power",
    "sar_burst",
    "shortest_at_zero",
    "slab",
    "solved_train",
    "stack_prescans",
    "stretched_pair",
    "three_d",
    "turned",
    "user_entries",
    "wave_entries",
    "waved",
]
