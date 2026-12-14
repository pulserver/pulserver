"""EPI reconstruction with bartorch: ramp sampling and odd/even phase corrected per readout, then ``bart pics``."""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["PLUGIN", "EpiPhaseCorrection", "EpiRecon", "RampSampling"]

import dataclasses
import functools
import importlib.util
import logging
import math
import time

import numpy as np

from ...mrd._acquisitions import AcquisitionFlag
from ...mrd._header import EncodingSpace
from ...mrd._metadata import (
    ACCELERATION_PER_SOLVE,
    acquisition_label,
    has_acquisition_flag,
    user_parameter,
)
from .._buffers import ReconData, discards, echo_centre
from .._calibration import (
    MissingCalibration,
    _id,
    _zero_filled,
    coil_maps,
)
from .._correct import (
    BODY_COIL_IMAGES,
    CALIBRATION_FIELD_LEVELS,
    RECEIVE_FIELDS,
    ReceiveFields,
    body_coil_receive_field,
    receive_field,
)
from .._diffusion import DiffusionMaps
from .._exam_image import ExamImage
from ..gadgets import (
    AsymmetricEcho,
    CompressChannels,
    Prewhiten,
    RemoveReadoutOversampling,
)
from ..plugin import Gadget, ReconContext, ReconResult
from . import pics as _pics
from .pics import (
    CG_MIN_L2,
    VIRTUAL_COILS,
    PicsRecon,
    averaged,
    center_crop,
    nlinv_estimate,
    partial_fourier_axes,
    sense_encoding,
    shot_sense_base,
)

_log = logging.getLogger("pulserver.recon")


class RampSampling(Gadget):
    """Resample each readout from the k-space positions it was sampled at onto its space's readout grid.

    The positions are the readout's trajectory, ramps included, which the
    proxy's enrichment writes in 1/m: the integral of the played gradients at
    the sample times. Delayed by the read-gradient delay :attr:`delay_s`, which
    :class:`EpiPhaseCorrection` fits to the navigator or the phase reference,
    the trajectory of a sample taken at ``t`` is the one designed for
    ``t - delay_s``. The grid is the reconstruction matrix's readout at its
    field of view, so readout oversampling is removed with it
    (:func:`bartorch.tools.epi_ramp_operator`). A reversed readout is
    resampled onto the grid in its own direction. The resampled readout is a
    full echo of the matrix's readout: its ``center_sample`` is the grid's
    centre, and it has no discards. A space that states no matrix, such as the
    navigators', takes the geometry of the nearest space before it that does,
    the space its navigators serve (the first that does where none precedes
    it): the navigators of a field pair on its own matrix span the pair's
    readout, not the scan's. Navigator
    and phase-reference readouts pass on as they were sampled, for
    :class:`EpiPhaseCorrection` to resample once it has fitted the delay to
    them. A readout without a trajectory, such as a line of the gradient-echo
    calibration that precedes an accelerated scan, is sampled uniformly: it is
    completed to a full echo (:class:`~pulserver.recon.AsymmetricEcho`) and its
    readout oversampling removed
    (:class:`~pulserver.recon.RemoveReadoutOversampling`), so it lands on the
    same readout grid as the EPI lines and the coil sensitivities estimated
    from it serve them.

    Attributes
    ----------
    delay_s : float
        Delay of the played read gradient behind the designed one (s).
    """

    delay_s = 0.0

    def startup(self, context):
        super().startup(context)
        self.delay_s = 0.0
        self.uniform = (AsymmetricEcho(), RemoveReadoutOversampling())
        for gadget in self.uniform:
            gadget.startup(context)
        encodings = getattr(context.header, "encoding", None) or ()
        spaces = [
            EncodingSpace.from_header(context.header, index)
            for index in range(len(encodings))
        ]
        own = [
            (space.recon_matrix[-1], space.recon_fov[-1])
            if space.recon_fov and space.recon_fov[-1] > 0
            else None
            for space in spaces
        ]
        stated = [geometry for geometry in own if geometry is not None]
        self.geometry = []
        for geometry in own:
            if geometry is None and stated:
                geometry = next(
                    (g for g in reversed(self.geometry) if g is not None), stated[0]
                )
            self.geometry.append(geometry)
        self.operators = {}

    def __call__(self, acquisition, data):
        traj = getattr(acquisition, "traj", None)
        if traj is None or np.size(traj) == 0:
            for gadget in self.uniform:
                data = gadget(acquisition, data)
            return data
        if has_acquisition_flag(
            acquisition, "ACQ_IS_PHASECORR_DATA"
        ) or has_acquisition_flag(acquisition, "ACQ_IS_NAVIGATION_DATA"):
            return data
        return self.resample(acquisition, data)

    def space_geometry(self, space):
        """Return the ``(columns, fov)`` of encoding space ``space``'s readout grid, ``fov`` in m; ``None`` for a space without geometry."""
        return self.geometry[space] if 0 <= space < len(self.geometry) else None

    def operator(self, acquisition, samples):
        """Return the matrix that takes a readout of ``samples`` samples onto its space's readout grid, as this gadget does, and whether the grid runs reversed.

        ``(samples, columns)``, so that ``data @ matrix`` is the readout on
        the grid, at the current :attr:`delay_s`; a navigator or
        phase-reference readout is taken onto the grid as
        :class:`EpiPhaseCorrection` resamples it. The acquisition is left as
        it was. ``None`` for a readout already on its grid, or of a space without
        geometry.
        """
        traj = getattr(acquisition, "traj", None)
        if traj is not None and np.size(traj) != 0:
            ramp = self._ramp(acquisition)
            if ramp is None:
                return None
            k = np.asarray(traj, dtype=np.float64)[:, 0]
            return np.asarray(ramp[0]), bool(k[-1] < k[0])
        fields = ("center_sample", "discard_pre", "discard_post")
        saved = {
            name: getattr(acquisition, name)
            for name in fields
            if hasattr(acquisition, name)
        }
        identity = np.eye(int(samples), dtype=np.complex64)
        try:
            matrix = identity
            for gadget in self.uniform:
                matrix = gadget(acquisition, matrix)
        finally:
            for name in fields:
                if name in saved:
                    setattr(acquisition, name, saved[name])
                elif hasattr(acquisition, name):
                    delattr(acquisition, name)
        if matrix is identity:
            return None
        return np.asarray(matrix), False

    def resample(self, acquisition, data, delay_s=None):
        """Return one readout resampled onto its space's readout grid, the trajectory delayed by ``delay_s``.

        ``None`` is :attr:`delay_s`. The acquisition's ``center_sample`` and
        discards are set to those of the grid. A readout of a space without
        geometry, or without a trajectory, is returned as it is.
        """
        ramp = self._ramp(acquisition, delay_s)
        if ramp is None:
            return data
        matrix, reverse = ramp
        columns = matrix.shape[1]
        acquisition.center_sample = (
            columns - 1 - columns // 2 if reverse else columns // 2
        )
        acquisition.discard_pre = acquisition.discard_post = 0
        return data @ matrix

    def _ramp(self, acquisition, delay_s=None):
        """Return the ``(samples, columns)`` matrix onto the readout grid of the space of ``acquisition``, its trajectory delayed by ``delay_s`` (``None``: :attr:`delay_s`), and whether the grid runs reversed; ``None`` for a readout of a space without geometry, or without a trajectory."""
        traj = getattr(acquisition, "traj", None)
        space = int(acquisition_label(acquisition, "encoding_space_ref", 0) or 0)
        if traj is None or np.size(traj) == 0 or space >= len(self.geometry):
            return None
        if self.geometry[space] is None:
            return None
        columns, fov = self.geometry[space]
        delay = self.delay_s if delay_s is None else float(delay_s)
        k = np.asarray(traj, dtype=np.float64)[:, 0]
        dwell = acquisition_label(acquisition, "sample_time_us", None)
        if delay and dwell:
            k = delayed(k, delay / (1e-6 * float(dwell)))
        positions = k * fov / columns
        key = positions.tobytes()
        if key not in self.operators:
            import torch
            from bartorch import tools

            grid = (np.arange(columns) - columns // 2) / columns
            if positions[-1] < positions[0]:
                grid = grid[::-1]
            self.operators[key] = (
                tools.epi_ramp_operator(
                    torch.from_numpy(positions), torch.from_numpy(grid.copy()), columns
                )
                .numpy()
                .T.astype(np.complex64)
            )
        return self.operators[key], bool(positions[-1] < positions[0])


def delayed(k: np.ndarray, samples: float) -> np.ndarray:
    """Return the trajectory ``k`` sampled ``samples`` sample intervals earlier, as a delayed gradient plays it.

    ``k[i]`` becomes the designed trajectory at ``i - samples``, interpolated
    linearly between samples and extrapolated linearly past the first and the
    last.
    """
    index = np.arange(k.size, dtype=np.float64) - samples
    inner = np.interp(index, np.arange(k.size), k)
    before, after = index < 0, index > k.size - 1
    inner[before] = k[0] + (k[1] - k[0]) * index[before]
    inner[after] = k[-1] + (k[-1] - k[-2]) * (index[after] - (k.size - 1))
    return inner


def _echo_index(acquisition) -> int:
    """Position of a readout in its EPI train: the ``user[0]`` counter (``USER0``), 0 where absent."""
    counters = getattr(getattr(acquisition, "idx", None), "user", None)
    try:
        return int(counters[0])
    except (TypeError, IndexError):
        return 0


class EpiPhaseCorrection(Gadget):
    """Remove the odd/even phase of EPI readouts, fitted to a blip-free reference train or to each shot's navigator.

    Reference readouts (``ACQ_IS_PHASECORR_DATA``) are consumed: the lines of
    one train, each at its position in the train (``user[0]``), give a
    constant and linear phase per echo
    (:func:`bartorch.tools.estimate_epi_echo_phase`) once the first readout
    after them arrives. Each reversed readout (``REV``) of the same slice is
    corrected by the phase of its own echo; a readout past the reference's
    last echo takes the last reversed echo's, and a slice without a reference
    of its own the latest reference of any slice. Without a reference,
    navigator readouts (``NAV``) are used: each run of three, of alternating
    polarity, gives the phase (:func:`bartorch.tools.estimate_epi_phase`)
    applied to the reversed readouts that follow it, a run of polarity
    ``- + -`` measuring the negative of the correction. With neither, the
    reversed readouts are only flipped, and a ``WARNING`` says so once. Each
    reversed readout is flipped into forward order
    (:func:`bartorch.tools.correct_lines`), and its ``center_sample`` and
    discards are mirrored with it. Navigator readouts are consumed whether or
    not a reference serves.

    In a 3D encoding space, each excitation of a slab is read over a few
    partitions only, and a shot of a segmented slab is a run of excitations
    through every partition, so the phase a breath or a field drift adds
    changes from excitation to excitation within a shot. Each excitation's
    phase, a constant and a linear term across the readout, is fitted from
    its navigator: the mean of its forward navigator readouts, in hybrid
    space, against the first such mean of its navigator's encoding space and
    slice (:func:`bartorch.tools.estimate_epi_phase` of
    ``[first, this, first]``), and removed from every imaging readout of the
    excitation in a 3D encoding space, forward and reversed.
    ``excitation_phase=False`` leaves it.

    A breath changes the field, and the phase a field offset adds grows with
    the time since the excitation, so the fitted phase is scaled from the
    navigator's echo time to the train's: by the ``TrainEchoTime`` over the
    ``NavigatorEchoTime`` the header states (in s, as user parameters), the
    constant taken within half a turn of zero first. A header without them
    has the phase removed as the navigator reads it, and the log says so.
    The readouts of a gradient-echo field pair (sets
    :data:`FIELD_PAIR_SETS`) have it removed too, scaled by the
    ``FieldPairEchoTime`` over the ``FieldPairNavigatorEchoTime``, so the two
    polarities agree to the field alone; a spin-echo pair refocuses it.

    A delay of the read gradient moves every sample along the trajectory by
    the gradient times the delay, which on the ramps is not the shift a linear
    phase removes. The first reference train, or the first navigator, of the
    stream gives the delay: the one that, applied to the trajectory before the
    ramp resampling (:class:`RampSampling`), leaves no linear term in the fit.
    It is found by the secant method on that term, starting from no delay, and
    the gadget's :class:`RampSampling` resamples every later readout with it;
    the phase of each reference and navigator is then fitted to its readouts
    resampled with the delay. Without a :class:`RampSampling` (``ramp`` is
    ``None``), the reference and navigator readouts are taken as they come.

    Parameters
    ----------
    excitation_phase : bool, default=True
        Remove each excitation's navigator phase from the readouts of a 3D
        encoding space and of a gradient-echo field pair.

    Attributes
    ----------
    ramp : RampSampling or None
        The resampling the reference and navigator readouts go through, and
        whose delay is set.
    """

    ramp = None

    def __init__(self, excitation_phase: bool = True) -> None:
        super().__init__()
        self.excitation_phase = bool(excitation_phase)

    def startup(self, context):
        super().startup(context)
        encodings = getattr(getattr(context, "header", None), "encoding", None) or ()
        self.slabs = {
            index
            for index in range(len(encodings))
            if len(EncodingSpace.from_header(context.header, index).recon_matrix) == 3
        }
        self.navigator = []
        self.navigator_profiles = {}
        stated = _navigator_echo_scale(getattr(context, "header", None))
        self.echo_scale = 1.0 if stated is None else stated
        self.echo_scale_stated = stated is not None
        self.pair_scale = _pair_navigator_scale(getattr(context, "header", None))
        self.excitation = None
        self.phase = None
        self.pending = {}
        self.references = {}
        self.latest = None
        self._warned = False
        self._delay_fitted = False

    def _lines(self, collected, delay=None):
        """Return the readouts of ``collected``, ``(acquisition, data, reverse)``, resampled and in forward order."""
        import torch
        from bartorch import tools

        lines = []
        for acquisition, data, reverse in collected:
            if self.ramp is not None:
                data = self.ramp.resample(acquisition, data, delay)
            lines.append((torch.from_numpy(np.ascontiguousarray(data)), reverse))
        return tools.correct_lines(lines)

    def _fit_delay(self, linear_term, collected) -> None:
        """Set the ramp resampling's delay to the one that zeroes ``linear_term(delay)``, once a stream."""
        if self._delay_fitted or self.ramp is None:
            return
        self._delay_fitted = True
        if not any(np.size(getattr(a, "traj", None)) > 1 for a, _, _ in collected):
            return
        step = DELAY_STEP_S
        delays, terms = [0.0, step], [linear_term(0.0), linear_term(step)]
        for _ in range(DELAY_ITERATIONS):
            slope = (terms[-1] - terms[-2]) / (delays[-1] - delays[-2])
            if not np.isfinite(slope) or slope == 0.0:
                break
            delay = delays[-1] - terms[-1] / slope
            if abs(delay) > MAX_DELAY_S:
                _log.warning(
                    "the read-gradient delay fitted to the odd/even phase, "
                    "%.2f us, is beyond %.0f us and is not applied",
                    1e6 * delay,
                    1e6 * MAX_DELAY_S,
                )
                return
            delays.append(delay)
            terms.append(linear_term(delay))
        self.ramp.delay_s = delays[-1]
        _log.info(
            "read-gradient delay of %.2f us fitted to the odd/even phase; the "
            "ramp resampling delays the trajectory by it",
            1e6 * self.ramp.delay_s,
        )

    def _close_references(self) -> None:
        """Fit every reference train still collecting."""
        from bartorch import tools

        for location, collected in self.pending.items():
            collected = sorted(collected, key=lambda item: item[0])
            echoes = [echo for echo, _ in collected]
            lines = [line for _, line in collected]
            polarity = [reverse for _, _, reverse in lines]
            rows = [r for r, flag in enumerate(polarity) if flag]

            def fit(delay=None, lines=lines, polarity=polarity):
                return tools.estimate_epi_echo_phase(
                    self._lines(lines, delay), polarity
                )

            try:
                self._fit_delay(
                    lambda d, rows=rows: float(fit(d)[rows, 1].mean()), lines
                )
                coefficients = fit()
            except ValueError as error:
                _log.warning(
                    "the odd/even phase reference of slice %d is unusable (%s); "
                    "it is ignored",
                    location,
                    error,
                )
                continue
            table = {echo: coefficients[row] for row, echo in enumerate(echoes)}
            last = max(
                (e for e, r in zip(echoes, polarity, strict=True) if r), default=None
            )
            self.references[location] = (table, last)
            self.latest = location
            _log.info(
                "odd/even phase of slice %d fitted to a %d-echo reference train: "
                "mean linear term %.4f rad across the readout",
                location,
                len(lines),
                float(coefficients[rows, 1].mean()),
            )
        self.pending = {}

    def _navigator_phase(self, delay=None):
        from bartorch import tools

        phase = tools.estimate_epi_phase(self._lines(self.navigator, delay))
        return -phase if self.navigator[0][2] else phase

    def _reference_phase(self, acquisition):
        if not self.references:
            return None
        location = int(acquisition_label(acquisition, "slice", 0) or 0)
        table, last = self.references.get(location, self.references[self.latest])
        echo = _echo_index(acquisition)
        if echo in table:
            return table[echo]
        return None if last is None else table[last]

    def __call__(self, acquisition, data):
        import torch

        reverse = has_acquisition_flag(acquisition, "ACQ_IS_REVERSE")
        if has_acquisition_flag(acquisition, "ACQ_IS_PHASECORR_DATA"):
            location = int(acquisition_label(acquisition, "slice", 0) or 0)
            echo = _echo_index(acquisition)
            collected = self.pending.get(location)
            if collected and echo <= collected[-1][0]:
                # A new train of a slice still collecting closes the last.
                self._close_references()
            self.pending.setdefault(location, []).append(
                (echo, (acquisition, data, reverse))
            )
            return None
        if self.pending:
            self._close_references()
        if has_acquisition_flag(acquisition, "ACQ_IS_NAVIGATION_DATA"):
            self.navigator.append((acquisition, data, reverse))
            if len(self.navigator) == 3:
                self._fit_delay(
                    lambda d: float(self._navigator_phase(d)[1]), self.navigator
                )
                self.phase = self._navigator_phase()
                self.excitation = self._excitation_phase(acquisition)
                self.navigator = []
            return None
        line = (torch.from_numpy(np.ascontiguousarray(data)), reverse)
        phase = None
        if reverse:
            samples = data.shape[-1]
            acquisition.center_sample = samples - 1 - echo_centre(acquisition, samples)
            before, after = discards(acquisition)
            acquisition.discard_pre, acquisition.discard_post = after, before
            phase = self._reference_phase(acquisition)
            if phase is None:
                phase = self.phase
            if phase is None and not self._warned:
                self._warned = True
                _log.warning(
                    "the EPI readouts carry neither an odd/even phase reference nor "
                    "a navigator: reversed lines are flipped but not phase "
                    "corrected, and the images will show an N/2 ghost"
                )
        space = int(getattr(acquisition, "encoding_space_ref", 0) or 0)
        scale = self._excitation_scale(acquisition, space)
        if self.excitation is not None and scale is not None:
            excitation = self.excitation * scale
            if reverse:
                phase = excitation if phase is None else phase + excitation
            else:
                # A forward line takes the phase correct_lines gives a
                # reversed one, flipped back into its own order first.
                line = (torch.flip(line[0], [-1]), True)
                phase = excitation
        return self._corrected(line[0].numpy(), line[1], phase)

    def _excitation_scale(self, acquisition, space):
        """Return the factor scaling an excitation's navigator phase to the readout's train; ``None`` where the phase is not removed."""
        if self.pair_scale is not None and (
            int(acquisition_label(acquisition, "set", 0) or 0) in FIELD_PAIR_SETS
        ):
            return self.pair_scale
        return self.echo_scale if space in self.slabs else None

    def _corrected(self, data, reverse, phase):
        """Return ``data`` as :func:`bartorch.tools.correct_lines` corrects it."""
        import torch
        from bartorch import tools

        if not reverse:
            return data.astype(np.complex64, copy=False)
        if phase is None:
            return np.ascontiguousarray(data[..., ::-1], dtype=np.complex64)
        line = torch.from_numpy(np.ascontiguousarray(data))
        return tools.correct_lines([(line, True)], phase)[0].numpy()

    def _excitation_phase(self, acquisition):
        """Return the coefficients removing the phase of the excitation whose navigator was just read, against the first of its navigator's encoding space and slice; ``None`` for the first, or where no encoding space is 3D."""
        if not self.excitation_phase or not (self.slabs or self.pair_scale is not None):
            return None
        from bartorch import tools

        lines = self._lines(self.navigator)
        forward = [
            line
            for line, (_, _, reverse) in zip(lines, self.navigator, strict=True)
            if not reverse
        ]
        profile = sum(forward) / len(forward)
        location = (
            int(getattr(acquisition, "encoding_space_ref", 0) or 0),
            int(acquisition_label(acquisition, "slice", 0) or 0),
        )
        first = self.navigator_profiles.setdefault(location, profile)
        if first is profile:
            _log.info(
                "each excitation's phase is fitted to its navigator against the "
                "first of encoding space %d, slice %d, scaled by %.3f to the "
                "train's echo time%s, and removed from its readouts in a 3D "
                "encoding space",
                *location,
                self.echo_scale,
                ""
                if self.echo_scale_stated
                else " (the header states no NavigatorEchoTime and TrainEchoTime)",
            )
            return None
        phase = tools.estimate_epi_phase([first, profile, first])
        phase[0] = math.remainder(float(phase[0]), 2.0 * math.pi)
        return phase


def _navigator_echo_scale(header) -> float | None:
    """Return the header's ``TrainEchoTime`` over its ``NavigatorEchoTime``; ``None`` where either is missing or not positive."""
    if header is None:
        return None
    try:
        train = float(user_parameter(header, "TrainEchoTime", 0.0))
        navigator = float(user_parameter(header, "NavigatorEchoTime", 0.0))
    except (TypeError, ValueError):
        return None
    if train <= 0.0 or navigator <= 0.0:
        return None
    return train / navigator


def _pair_navigator_scale(header) -> float | None:
    """Return ``FieldPairEchoTime`` over ``FieldPairNavigatorEchoTime``: the factor scaling a gradient-echo field pair's navigator phase to its echo.

    ``None`` where either is missing or not positive, or for a spin-echo pair
    (``FieldPairSpinEcho``), whose echo refocuses an offset constant over the
    excitation.
    """
    if header is None:
        return None
    try:
        navigator = float(user_parameter(header, "FieldPairNavigatorEchoTime", 0.0))
        echo = float(user_parameter(header, "FieldPairEchoTime", 0.0))
        spin_echo = int(user_parameter(header, "FieldPairSpinEcho", 0) or 0)
    except (TypeError, ValueError):
        return None
    if spin_echo or navigator <= 0.0 or echo <= 0.0:
        return None
    return echo / navigator


#: Tikhonov weight and conjugate-gradient steps of the SENSE solve of a unit
#: that GRAPPA does not fill: a segmented unit, with its shot phases or shot
#: poses, or one without a GRAPPA calibration. The same linear map serves every
#: volume of a series, as fMRI analysis assumes.
EPI_LINEAR_L2 = 1e-3
EPI_LINEAR_ITERATIONS = 100

#: Kernel extent of the GRAPPA fills along the phase encode and the readout;
#: along the partitions of a slab it spans one lattice period and the samples
#: either side.
EPI_GRAPPA_KERNEL = (9, 9)
EPI_GRAPPA_LAMBDA = 1e-3

#: Limits of the closed-form SENSE unfolding of an unsegmented unit at rest
#: that GRAPPA does not fill (:class:`bartorch.apps.SenseUnfolding`): a
#: lattice whose aliasing sets hold more than ``EPI_UNFOLD_MAX_SET`` voxels,
#: or whose inverses take more than ``EPI_UNFOLD_MAX_BYTES``, is solved by
#: conjugate gradients. The unfoldings of the most recent units are kept up to
#: ``EPI_UNFOLD_CACHE_BYTES`` in all.
EPI_UNFOLD_MAX_SET = 1024
EPI_UNFOLD_MAX_BYTES = 2 << 30
EPI_UNFOLD_CACHE_BYTES = 12 << 30

#: Most readouts the stream's :class:`~pulserver.recon.CompressChannels`
#: projects onto the virtual channels at once, on the reconstruction's device.
EPI_COMPRESSION_BATCH = 256

#: The flags any of which closes an EPI unit. The proxy's enrichment sets each
#: on the last readout of every combination of the image counters a chain file
#: writes (navigators apart), so where the file writes the slice counter they
#: fall where ``LAST_IN_SLICE`` does, and a 3D slab, whose file writes none,
#: closes at the last readout of its repetition or set, not at the end of the
#: stream.
EPI_UNIT_ENDS = (
    AcquisitionFlag.LAST_IN_SLICE
    | AcquisitionFlag.LAST_IN_CONTRAST
    | AcquisitionFlag.LAST_IN_PHASE
    | AcquisitionFlag.LAST_IN_REPETITION
    | AcquisitionFlag.LAST_IN_SET
    | AcquisitionFlag.LAST_IN_AVERAGE
)

#: First trial delay of the read gradient (s), and the secant steps after it.
DELAY_STEP_S, DELAY_ITERATIONS = 1e-6, 3

#: Largest read-gradient delay (s) applied to the trajectory; a larger fit
#: points at a reference that does not describe the train.
MAX_DELAY_S = 20e-6


#: Nominal T2* (s) of cortical grey matter at 7 T, which with the scan's echo
#: time weights the Jacobian of its gradient-echo field pair and of the unwarp
#: (:func:`jacobian_options`). In noisy all-effects 7 T simulations the
#: weighted field follows the true one at r 0.91 against 0.69 (2D stack, TE
#: 22 ms) and 0.93 against 0.75 (3D slab, TE 25 ms); the unwarped 2D stack
#: comes closer to a gradient echo (brain NRMSE 0.065 against 0.067) and the
#: 3D slab's error is unchanged.
PAIR_T2STAR = 0.028


class EpiRecon(PicsRecon):
    """Images of EPI readouts: coil sensitivities of the whole stack from its calibration, GRAPPA or a linear SENSE solve, one distortion field for every image.

    Each readout is whitened (:class:`~pulserver.recon.Prewhiten`), projected
    onto ``virtual_coils`` channels (:class:`~pulserver.recon.CompressChannels`,
    one geometric basis for the stream from the calibration of every slice: a
    basis per position along the readout, which keeps at each position the
    channels that see it, so few virtual channels still unfold a whole-head
    slab; the bands of a multiband unit share their virtual channels with the
    slices whose maps unfold them, and no later step holds every receive
    channel),
    ramp-resampled along its k-space trajectory (:class:`RampSampling`) and
    has its odd/even phase removed (:class:`EpiPhaseCorrection`, from the
    blip-free reference train ``ACQ_IS_PHASECORR_DATA`` the sequence plays in
    a dummy shot, else from the navigator) on arrival, so the k-space is
    Cartesian, forward-ordered and at the reconstruction matrix when its unit
    closes, at the last readout of its slice, or of its repetition or set for
    a 3D slab (``EPI_UNIT_ENDS``). The readouts are projected up to
    ``EPI_COMPRESSION_BATCH`` at a time on the reconstruction's device, and
    each closed unit is solved in a worker thread while the readouts that
    follow are taken in
    (:attr:`~pulserver.recon.ReconPlugin.recon_in_worker`).

    Coil sensitivities come from the calibration the scan opens with, once
    for the whole stack: the calibration units of every slice, held until the
    first unit that needs maps, are each estimated on their own
    (:func:`~pulserver.recon.coil_maps` with
    :func:`epi_nlinv_estimate`), each phase-encode
    polarity of a FLEET calibration apart, so each set is unfolded by maps
    distorted as its image is. A slice stack with gaps is no contiguous
    volume, and maps fitted smooth across it fit no slice well enough for a
    multiband or in-plane unfolding. Every later image of a slice takes its
    slice's maps (:func:`~pulserver.recon.coil_maps`). A scan without a
    calibration has the maps of each slice and set fitted once, to its first
    unit, and kept. Every NLINV fit is cropped to the support of its maps
    (``EPI_MAP_CROP``, widened by ``EPI_MAP_MARGIN_MM``, :func:`map_crop`).
    A single-band slice's SBRef refits its maps by NLINV on every line
    (:func:`full_resolution_maps`).

    Each unit takes one of two paths. A single-shot unit (a 2D slice or
    multiband unit read in one segment, or a 3D slab whose shots are not
    posed) has the samples its lattice skips filled by GRAPPA: a slab on its
    CAIPI lattice (:class:`bartorch.linop.Grappa`, kernels fitted once per
    lattice to the forward slab calibration), a multiband unit band by band
    by split-slice GRAPPA (:class:`bartorch.linop.SliceGrappa`, kernels fitted
    to the bands' SBRefs) and then in plane. The filled k-space is combined by
    its maps as the least-squares SENSE image
    ``sum_c conj(S_c) F^-1 y_c / sum_c |S_c|^2`` (:func:`coil_combined`).
    A unit whose lines fill the range acquired along the phase encode is
    combined in the same way. A segmented unit, or one GRAPPA cannot fill for
    want of a calibration, is solved by SENSE with its NLINV maps: unfolded in
    closed form per aliasing set of its lattice where the lattice allows
    (:class:`bartorch.apps.SenseUnfolding`, :meth:`_unfolded`), else by
    ``iterations`` conjugate-gradient steps from zero at Tikhonov weight
    ``l2`` (:class:`bartorch.optim.CG`). The lines partial Fourier leaves out
    stay zero, as product fMRI reconstructions leave them.

    A 3D slab is solved as one, the phase of each of its excitations removed
    from its navigator as its readouts arrive (:class:`EpiPhaseCorrection`),
    and the rigid pose of each of its shots fitted jointly with its image
    (:meth:`_shot_poses`). A slice or multiband unit whose lines come from
    several segments (``SEG``), the interleaved shots of a segmented scan, is
    solved with the phase each shot adds to the image, as MUSE solves it
    (Chen et al., NeuroImage 2013, doi:10.1016/j.neuroimage.2013.01.076).
    Each shot's phase relative to the first shot's is a sum of Legendre
    polynomials in plane of degree ``SHOT_PHASE_ORDER``, per partition, so per
    band of a multiband unit (:func:`bartorch.tools.shot_phase_basis`),
    fitted by Gauss-Newton against an image of the unit
    (:func:`fit_shot_phases`): the SBRef of its slice, its field pair's
    forward planes for a unit read with the phase encode forward, or else the
    SENSE image of its first shot alone. From each, the fit and the joint
    solve (:func:`bartorch.tools.shot_encoding`, ``SHOT_PHASE_CG_ITERATIONS``
    steps) alternate until the data residual settles
    (``SHOT_PHASE_TOLERANCE``, at most ``SHOT_PHASE_ITERATIONS`` times), and
    the phases that leave the least residual are kept if they lower it at
    all. A unit that no image improves, or whose solve as one leaves a
    residual of at most ``SHOT_PHASE_FLOOR``, is solved as one, and the log
    says so. A segmented SBRef that holds every line is unfolded by its
    slice's calibration maps, and its own maps are fitted by NLINV once the
    shot phases are removed (:func:`shot_corrected`).

    A multiband unit is one volume of its bands, a partition each; its maps
    are its bands' slices' maps stacked (:func:`band_maps`). A multiband unit
    whose bands each lie on a calibrated slice is Fermi filtered, unwarped
    and divided by its receive field band by band, each in its own plane, as
    a slice is: the bands lie several slices apart, and filtered or resampled
    across the stack a band takes in the others. One without that calibration
    is filtered and corrected as one volume of its bands: the header states
    no multiband factor to tell them from a slab's partitions. The proxy
    reads the sequence's ``MultibandFactor`` into ``TableSpace.bands`` for
    the geometry of the band group, and writes to the header only the
    ``ACCELERATION_PER_SOLVE`` it scales; the factor itself is not a recon
    parameter of the sequence.

    When PyHySCO is installed (bartorch's ``pyhysco`` extra, GPL-3.0), one
    susceptibility displacement field is estimated for the whole stack
    (:func:`bartorch.tools.correct_susceptibility`) from its field pair
    (``SET`` 2 forward, 3 reversed), reconstructed and kept but sent as no
    image of the series. A fully encoded pair is fitted as the root sum of
    squares of its channels (:func:`bartorch.rss`), not its SENSE image: the
    maps come from a calibration at the undistorted positions while each
    polarity is displaced its own way, and SENSE images weighted by them bias
    the field towards none. The pair is an echo of the scan's kind: a
    gradient-echo pair at the scan's echo time loses and piles up signal
    where the scan does, so the field is fitted to the intensity the scan
    has, and a spin-echo scan's pair is refocused. The FLEET calibration's
    two polarities and the reversed reference volume (``SET`` 1) are read at
    a short echo or with other lines and give no field; the reversed
    reference volume is sent as no image. The field is
    estimated once, on the planes of the pair at their positions along the
    slice direction (:class:`PlaneField`), and applied to every image of
    every slice, a plane between the pair's taking the linear interpolation
    of the two, so a 3D slab takes the field of a 2D pair over it. It is
    kept for the exam: a later series without a pair of its own takes it
    where its slices are parallel to the pair's and it shares the pair's
    in-plane matrix, field of view, dwell time and phase-encode line step,
    and so its distortion
    (:func:`bartorch.tools.apply_susceptibility`, as FSL's ``applytopup
    --method=jac``), history ``HYSCO``. A pair designed apart from the scan,
    at its own matrix, sampling and echo time, states its geometry in the
    header (``FieldPairEchoTime``, ``FieldPairEchoSpacing``,
    ``FieldPairLineStep``) and the scan its own (``TrainEchoSpacing``,
    ``TrainLineStep``): its field is fitted at the pair's echo time, and a
    series sampled otherwise takes it rescaled by the ratio of the two
    displacements per Hz (echo spacing over line step times the
    phase-encode field of view) and resampled onto its grid
    (:class:`PlaneField`, :func:`regridded`). The correction is logged as the other
    corrections are, and an image left uncorrected, for want of PyHySCO or of
    the field pair, is logged with the reason at ``WARNING``. Each image is
    Fermi filtered before its magnitude is taken, and corrected for gradient
    nonlinearity and divided by the receive field after the distortion
    correction (:class:`~pulserver.recon.Corrections`). The receive field of
    a slice whose scan opens with a single-slice calibration is N4's field
    of the calibration's forward image, combined with the slice's own maps
    (:func:`coil_combined`): a short-TE low-flip gradient echo, close to
    proton density weighted, from which N4 tells the field from the anatomy
    better than from a T1-FLAIR or a diffusion-weighted image. Every image of
    the slice is divided by it, on the image grid where the calibration
    shares the slice's in-plane field of view; elsewhere N4 fits the slice's
    own first image.

    A series whose header states a diffusion table with a b-value above zero
    also sends, once a slice holds an image of every volume of the table, a
    trace-weighted image of each shell, series ``TRACE_SERIES``, and the ADC
    map of the shells' log-linear fit, series ``ADC_SERIES``, in 10⁻⁶ mm²/s
    (:class:`~pulserver.recon._diffusion.DiffusionMaps`). Both are magnitude
    images of every voxel, the background fitted as the brain is.

    Parameters
    ----------
    iterations : int | None, default=None
        Conjugate-gradient steps of a SENSE solve and of a posed slab's
        joint fit; ``None`` takes ``EPI_LINEAR_ITERATIONS``. The joint solves
        of a segmented unit's shot-phase fit take
        ``SHOT_PHASE_CG_ITERATIONS`` where ``None``.
    l2 : float | None, default=None
        Tikhonov weight ``lambda`` of the conjugate-gradient solve, on data
        scaled as ``pics`` scales them; ``None`` takes ``EPI_LINEAR_L2``.
    virtual_coils : int | None, default=VIRTUAL_COILS
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`, raised to
        ``EPI_VIRTUAL_COILS_ACCELERATED`` where the header's acceleration per
        joint solve (``ACCELERATION_PER_SOLVE``) is at least
        ``EPI_ACCELERATED_SOLVE``. Compression stays first in the chain.
    kspace_filter, gradient_unwarp, intensity_correction : bool, default=True
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`.
    shot_phase : bool, default=True
        Fit and encode the phase each shot of a segmented slice or multiband
        unit adds to the image; ``False`` solves every unit as one. A 3D slab
        is solved as one, each of its excitations' phase removed from its
        navigator (:class:`EpiPhaseCorrection`).
    shot_motion : bool, default=True
        Fit and encode the rigid pose of each shot of a segmented 3D slab
        relative to its first (:meth:`_shot_poses`); ``False`` reads every
        shot in one pose.
    t2star : float | None, default=PAIR_T2STAR
        T2* (s) that, with the echo time the header states
        (:func:`_pair_echo_time`), weights the intensity term of the
        susceptibility field and of the unwarp by
        kappa = 1 - TE / T2* (:func:`jacobian_options`): a gradient-echo pair
        and a scan at its echo time pile up only 1 + kappa db/dy of the
        displaced signal. The field is weighted at the pair's own
        ``FieldPairEchoTime`` where the header states one.
        ``None`` keeps the full Jacobian.
    jacobian_weight : float | None, default=None
        kappa in (0, 1] given directly, in place of ``t2star``.
    """

    recon_in_worker = True

    def __init__(
        self,
        iterations: int | None = None,
        *,
        l2: float | None = None,
        virtual_coils: int | None = VIRTUAL_COILS,
        kspace_filter: bool = True,
        gradient_unwarp: bool = True,
        intensity_correction: bool = True,
        shot_phase: bool = True,
        shot_motion: bool = True,
        t2star: float | None = PAIR_T2STAR,
        jacobian_weight: float | None = None,
    ) -> None:
        super().__init__(
            0.0,
            EPI_LINEAR_ITERATIONS if iterations is None else int(iterations),
            virtual_coils,
            kspace_filter=kspace_filter,
            gradient_unwarp=gradient_unwarp,
            intensity_correction=intensity_correction,
        )
        self.triggers = {"imaging": EPI_UNIT_ENDS}
        self.l2 = EPI_LINEAR_L2 if l2 is None else float(l2)
        self.shot_iterations = (
            SHOT_PHASE_CG_ITERATIONS if iterations is None else int(iterations)
        )
        self.shot_phase = bool(shot_phase)
        self.shot_motion = bool(shot_motion)
        if jacobian_weight is not None and not 0.0 < jacobian_weight <= 1.0:
            raise ValueError(f"jacobian_weight is in (0, 1], got {jacobian_weight}")
        if t2star is not None and not t2star > 0.0:
            raise ValueError(f"t2star is positive, got {t2star}")
        self.t2star = None if t2star is None else float(t2star)
        self.jacobian_weight = (
            None if jacobian_weight is None else float(jacobian_weight)
        )
        self.jacobian = {}
        self.pair_jacobian = {}
        self.pair_geometry = PairGeometry()
        self.shot_segments = None
        self.solver = "SENSE"
        self.grappa_calibration = None
        self.grappa_kernels = {}
        self.single_band_kspace = []
        self.shot_poses = None
        self.phase_references = {}
        self.single_band_references = []
        self._skips_logged = set()
        compression = (
            ()
            if self.virtual_coils is None
            else (
                CompressChannels(
                    self.virtual_coils, geometric=True, batch=EPI_COMPRESSION_BATCH
                ),
            )
        )
        self.gadgets = (
            Prewhiten(),
            *compression,
            RampSampling(),
            EpiPhaseCorrection(),
        )
        # The odd/even phase reference is consumed by EpiPhaseCorrection.
        self.reject_flags = ()

    def startup(self, context):
        super().startup(context)
        self.gadget(EpiPhaseCorrection).ramp = self.gadget(RampSampling)
        if self.virtual_coils is not None:
            ramp = self.gadget(RampSampling)
            self.gadget(CompressChannels).grid = ramp.operator
            self.gadget(CompressChannels).geometry = ramp.space_geometry
            self.virtual_coils = virtual_coils_for(
                self.virtual_coils,
                float(user_parameter(context.header, ACCELERATION_PER_SOLVE, 1.0)),
            )
            self.gadget(CompressChannels).n_virtual = self.virtual_coils
        self.calibrations = {}
        self.slice_calibrations = []
        self.receive_fields = {}
        self.grappa_calibration = None
        self.grappa_kernels = {}
        self.single_band_kspace = []
        self.full_resolution_maps = {}
        self.field = None
        self.field_pair = {}
        self.pair_magnitudes = {}
        self.pair_planes = []
        self.held_pairs = []
        self.releasing = False
        self.phase_references = {}
        self.single_band_references = []
        self._skips_logged = set()
        self.diffusion = DiffusionMaps.from_header(context.header)
        self.jacobian = jacobian_options(
            self.jacobian_weight,
            self.t2star,
            None if self.diffusion is not None else _pair_echo_time(context.header),
        )
        self.pair_geometry = PairGeometry.from_header(context.header)
        # The field is fitted at the pair's own echo time where the header
        # states it, with the full Jacobian for a spin-echo pair; the unwarp
        # weights the scan's at the scan's.
        if self.pair_geometry.spin_echo:
            self.pair_jacobian = {}
        elif self.diffusion is None and self.pair_geometry.echo_time is not None:
            self.pair_jacobian = jacobian_options(
                self.jacobian_weight, self.t2star, self.pair_geometry.echo_time
            )
        else:
            self.pair_jacobian = self.jacobian
        _log.info(
            "susceptibility field and unwarp weighted by %s",
            ", ".join(f"{k} {v:g}" for k, v in self.jacobian.items())
            or "the full Jacobian",
        )
        self.hysco = (
            None
            if importlib.util.find_spec(PYHYSCO_PACKAGE) is not None
            else f"PyHySCO is not installed (no package {PYHYSCO_PACKAGE})"
        )

    def unit_image(self, context, data):
        if data.data is None:
            if data.ref is not None:
                polarity = int(data.counters.get("set", 0))
                self.calibrations.setdefault(polarity, []).append(data)
            return None
        buffer = data.data
        if self.calibrations:
            self._calibrate(context)
        if self._awaits_slab_maps(context, data):
            self.held_pairs.append(data)
            return None
        image = self.image(averaged(buffer), buffer.image_shape, context, data)
        return buffer, data, image

    def finish(self, context):
        """Calibrate on the calibrations of a stream that holds no images, such as a body-coil calibration acquired on its own."""
        if self.calibrations:
            self._calibrate(context)

    def _awaits_slab_maps(self, context, data) -> bool:
        """Return whether a plane of a field pair has no coil maps yet and waits for the slab it is played for.

        The planes of a 3D scan's field pair lie on the partitions of its slab,
        whose calibration is estimated with the slab's first volume, after the
        pair is read. A plane the stream holds no maps for is reconstructed
        once those maps are stored, unfolded by the slab's maps at its
        partition (:func:`slab_plane_maps`).
        """
        if self.releasing or int(data.counters.get("set", 0)) not in FIELD_PAIR_SETS:
            return False
        if data.data.kspace.ndim == 4 and data.data.kspace.shape[1] > 1:
            return False
        if data.ref is not None:
            return False
        stored = coil_maps(
            context, data, estimate=_maps_estimate(context, data), required=False
        )
        return stored is None and slab_plane_maps(context, data) is None

    def _release_pairs(self, context) -> None:
        """Reconstruct the held planes of the field pair now that the stream holds the slab's maps."""
        held, self.held_pairs = self.held_pairs, []
        self.releasing = True
        try:
            for data in held:
                self.recon(context, "", data)
        finally:
            self.releasing = False

    def image(self, kspace, shape, context, data):
        """Return the complex image of ``(coils, [partitions,] phase encodes, readout)`` k-space, solved as one volume, cropped to ``shape`` and Fermi filtered, each band of a multiband unit in its plane."""
        import bartorch
        import torch

        volume = kspace if kspace.ndim == 4 else kspace[:, None]
        volume = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.complex64))
        in_plane = self._band_positions(data, volume.shape[1]) is not None
        slab = volume.shape[1] > 1 and not in_plane
        shots = (
            shot_masks(data.data, tuple(volume.shape[1:]))
            if self.shot_phase and not slab
            else None
        )
        maps = self._maps(context, data, volume, segmented=shots is not None)
        location = int(data.counters.get("slice", 0))
        unit_set = int(data.counters.get("set", 0))
        if unit_set in SBREF_SETS and volume.shape[1] == 1 and data.data is not None:
            self.single_band_kspace.append(
                (unit_set, _along_slice(data.data.reference), volume[:, 0].numpy())
            )
        reference = self.phase_references.get(location)
        if in_plane:
            maps, reference = self._from_single_band_references(
                data, volume, maps, reference
            )
        motion = self._motion(context, data, volume) if slab else None
        filled = None
        if shots is None and motion is None:
            filled = (
                self._grappa_filled(volume, context.device)
                if slab
                else self._planes_grappa_filled(volume, data, in_plane, context.device)
            )
        self.solver = "GRAPPA" if filled is not None else "SENSE"
        if filled is not None:
            self.shot_segments = None
            image = coil_combined(filled, maps)
        else:
            templates = None
            if shots is not None:
                templates = [("its SBRef", reference)]
                if unit_set not in REVERSED_SETS:
                    templates.append(
                        (
                            "its field pair's forward planes",
                            self._pair_template(data, volume),
                        )
                    )
            image = self._solved(
                volume, maps, context, reference, shots, templates, motion
            )
        if (
            shots is not None
            and unit_set == SBREF_SET
            and volume.shape[1] == 1
            and location not in self.full_resolution_maps
            and fully_encoded(volume[:, 0])
        ):
            image = self._maps_after_shots(context, data, volume, location, maps.dtype)
        if unit_set == SBREF_SET:
            self.phase_references[location] = image
            fitted = self.full_resolution_maps.get(location)
            if volume.shape[1] == 1 and fitted is not None:
                self.single_band_references.append(
                    (
                        _along_slice(data.data.reference),
                        fitted[:, 0].numpy(),
                        self.phase_references[location].numpy(),
                    )
                )
        if unit_set == FIELD_PAIR_SETS[0] and volume.shape[1] == 1:
            self.pair_planes.append((_along_slice(data.data.reference), image))
        if unit_set in FIELD_PAIR_SETS and not in_plane:
            sampled = volume.abs().sum(dim=0) > 0
            if bool(sampled.all()) and not partial_fourier_axes(sampled.numpy()):
                # Each polarity of the pair is displaced its own way, and the
                # maps, from a calibration at the undistorted positions, are
                # not: the field is fitted to the channels' root sum of
                # squares, which carries no maps.
                combined = bartorch.rss(
                    bartorch.ifft(volume, _axes(volume), unitary=True), 0
                )
                combined = combined.real.numpy()
                if kspace.ndim == 3:
                    combined = combined[0]
                self.pair_magnitudes[location, unit_set] = np.abs(
                    self._filtered(
                        np.array(center_crop(combined, shape[-combined.ndim :])),
                        None,
                    )
                )
        image = image.numpy()
        if kspace.ndim == 3:
            image = image[0]
        return self._filtered(
            np.array(center_crop(image, shape[-image.ndim :])),
            (-2, -1) if in_plane else None,
        )

    def _from_single_band_references(self, data, volume, maps, reference):
        """Return a multiband unit's maps and the image its shot phases are fitted against, each band's from its slice's SBRef where one is stored.

        A reference of another shape than the unit's planes is dropped.
        """
        import torch

        shape = tuple(volume.shape)
        if reference is not None and tuple(reference.shape) != shape[1:]:
            reference = None
        stored = self.single_band_references
        fitted = _band_planes([(0, a, m) for a, m, _ in stored], data, shape)
        if fitted is not None:
            maps = torch.from_numpy(fitted).to(maps.dtype)
        planes = _band_planes([(0, a, p) for a, _, p in stored], data, shape)
        if planes is not None:
            reference = torch.from_numpy(planes[0])
        return maps, reference

    def _maps_after_shots(self, context, data, volume, location, dtype):
        """Fit a segmented SBRef's maps to its k-space with its shot phases removed, and return its image combined by them.

        Each coil's image is solved with the phases fitted to the reference
        (:func:`shot_corrected`), so the k-space the maps are fitted to
        (:func:`full_resolution_maps`) holds no alias of one shot's phase
        against another's.
        """
        import torch

        corrected = volume
        device = getattr(context, "device", None)
        if self.shot_segments is not None:
            on = torch.device(device) if device is not None else volume.device
            masks, phases = self.shot_segments
            corrected = shot_corrected(volume.to(on), masks.to(on), phases.to(on)).cpu()
        fitted = full_resolution_maps(
            corrected[:, 0], None, device, _voxel_mm(context, data)
        )[:, None].to(dtype)
        self.full_resolution_maps[location] = fitted
        _log.info(
            "coil maps of slice %d fitted to its fully encoded SBRef%s",
            location,
            "" if self.shot_segments is None else ", its shot phases removed",
        )
        return coil_combined(corrected, fitted)

    def _pair_template(self, data, volume):
        """Return the complex images of the forward field pair at each plane of a unit, ``(z, y, x)``; ``None`` where the stream holds none for some plane.

        The forward pair is read with the scan's train at its echo time, so
        its planes are distorted as the scan and its SBRef are,
        and its shot phases are fitted first, by the constant search: they are
        the image an SBRef of several shots, played before the scan,
        has its shot phases fitted against (:meth:`_shot_phases`). A pair read
        at a coarser or finer matrix than the unit, over the same field of
        view, is interpolated onto the unit's plane by zero-padding or
        cropping its centred k-space (:func:`bartorch.resize`).
        """
        import torch

        buffer = data.data
        if buffer is None or not self.pair_planes:
            return None
        planes = []
        for position in plane_positions(
            buffer.reference, buffer.space, volume.shape[1]
        ):
            found = [
                image
                for along, image in self.pair_planes
                if abs(along - position) <= BAND_TOLERANCE_MM
            ]
            if not found:
                return None
            planes.append(_on_plane(found[-1], tuple(volume.shape[2:]))[None])
        return torch.cat(planes).to(torch.complex64)

    def _band_positions(self, data, count):
        """Return the position (mm) of each of a unit's ``count`` planes where they are the bands of a multiband unit; ``None`` for a slice or a slab.

        The planes (:func:`plane_positions`) are bands where each lies within
        ``BAND_TOLERANCE_MM`` of a slice the scan calibrated on its own.
        """
        buffer = data.data
        if buffer is None or count < 2:
            return None
        positions = plane_positions(buffer.reference, buffer.space, count)
        calibrated = [along for _, along, _ in self.slice_calibrations]
        if all(
            any(abs(along - position) <= BAND_TOLERANCE_MM for along in calibrated)
            for position in positions
        ):
            return positions
        return None

    def _calibrate(self, context):
        """Estimate the maps of each held calibration slice on its own, and keep its position and k-space: the position places the bands of a multiband unit (:meth:`_band_positions`), the k-space trains :func:`full_resolution_maps`; a slice of the forward polarity also has its receive field measured (:meth:`_measure_receive_field`)."""
        for polarity, units in self.calibrations.items():
            for unit in units:
                maps = coil_maps(context, unit, estimate=_maps_estimate(context, unit))
                kspace = _zero_filled(unit.ref)
                slab = int(np.prod(kspace.shape[1:-2])) > 1
                if polarity == 0 and slab:
                    self.grappa_calibration = _acquired_region(kspace)
                if int(np.prod(kspace.shape[1:-2])) == 1 and polarity == 0:
                    self._measure_receive_field(context, unit, kspace, maps)
                if int(np.prod(kspace.shape[1:-2])) == 1:
                    self.slice_calibrations.append(
                        (
                            polarity,
                            _along_slice(unit.ref.reference),
                            kspace.reshape(kspace.shape[0], *kspace.shape[-2:]),
                        )
                    )
        self.calibrations = {}

    def _measure_receive_field(self, context, unit, kspace, maps) -> None:
        """Keep the receive field of a slice's calibration, for its images and the exam's later series to be divided by.

        A calibration received on one channel is taken for the body coil's:
        its image is stored in the exam (:data:`BODY_COIL_IMAGES`) and no
        field is measured. An array calibration of a plane the exam holds a
        body-coil image of measures its field against it
        (:func:`body_coil_receive_field`); any other, by N4 in its own image.
        """
        import torch

        if self.corrections is None or self.corrections.intensity is None:
            return
        volume = torch.from_numpy(
            kspace.reshape(kspace.shape[0], 1, *kspace.shape[-2:])
        )
        image = coil_combined(volume, maps.reshape(volume.shape)).abs().numpy()[0]
        image = np.array(center_crop(image, unit.ref.image_shape[-2:]))
        location = int(unit.counters.get("slice", 0))
        if kspace.shape[0] == 1:
            stored = ExamImage.measured(image, context, unit)
            if stored.data.shape[-2:] == tuple(stored.geometry["matrix_size"][1::-1]):
                images = context.exam.get(BODY_COIL_IMAGES) or ReceiveFields()
                images.add(stored)
                context.exam.set(BODY_COIL_IMAGES, images)
                _log.info("body-coil calibration image of slice %d kept", location)
            return
        start = time.perf_counter()
        bodies = context.exam.get(BODY_COIL_IMAGES)
        body = None if bodies is None else bodies.on(context, unit)
        if body is not None:
            body = np.array(center_crop(body, image.shape))
            field = body_coil_receive_field(image, body)
            method = "against the body coil"
        else:
            field = receive_field(image, CALIBRATION_FIELD_LEVELS)
            method = "by N4"
        _log.info(
            "receive field of slice %d %s %s from its %s calibration image in %.1f s",
            location,
            "estimated"
            if field is not None
            else "not estimated (its mask is too small)",
            method,
            image.shape,
            time.perf_counter() - start,
        )
        if field is not None:
            self.receive_fields[location] = (
                field,
                tuple(unit.ref.space.recon_fov[-2:]),
            )
            stored = ExamImage.measured(field, context, unit)
            if stored.data.shape[-2:] == tuple(stored.geometry["matrix_size"][1::-1]):
                fields = context.exam.get(RECEIVE_FIELDS) or ReceiveFields()
                fields.add(stored)
                context.exam.set(RECEIVE_FIELDS, fields)

    def _prescribe_receive_field(self, data, shape) -> None:
        """Hand the slice's calibration receive field, on the grid of its images, to the intensity correction."""
        import torch

        location = int(data.counters.get("slice", 0))
        measured = self.receive_fields.pop(location, None)
        if measured is None:
            return
        field, fov = measured
        if not np.allclose(fov, data.data.space.recon_fov[-2:], rtol=0, atol=1e-6):
            _log.info(
                "slice %d keeps its own N4 field: its calibration's field of view differs",
                location,
            )
            return
        squeezed = tuple(n for n in shape if n > 1)
        if len(squeezed) != 2:
            return
        if field.shape != squeezed:
            field = torch.nn.functional.interpolate(
                torch.from_numpy(field)[None, None],
                size=squeezed,
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
        self.corrections.intensity.prescribe(location, field)

    def _solved(
        self,
        volume,
        maps,
        context,
        reference=None,
        shots=None,
        templates=None,
        motion=None,
    ):
        """Return the SENSE image of ``(coils, z, y, x)`` k-space that GRAPPA does not fill, the lines partial Fourier leaves out zero.

        ``shots`` holds the ``(shots, z, y)`` lines of each segment of a
        segmented unit, solved with each shot's phase (:meth:`_shot_phases`)
        fitted against ``templates``, ``(name, image)``, the SBRef
        ``reference`` alone where it is not given; ``motion``, the
        ``(masks, voxel_size)`` of a segmented slab, has each shot's rigid
        pose fitted jointly with its image and encoded (:meth:`_shot_poses`).
        A unit that fills its acquired range is combined by its maps
        (:func:`coil_combined`); an unsegmented one at rest is unfolded in
        closed form where its lattice allows (:meth:`_unfolded`), else solved
        by ``iterations`` conjugate-gradient steps from zero at ``l2``.
        """
        sampled = volume.abs().sum(dim=0) > 0
        segments, start = None, None
        if shots is not None:
            if templates is None:
                templates = [("its SBRef", reference)]
            segments, start = self._shot_phases(
                volume, maps, sampled, shots, templates, context, self.l2
            )
        self.shot_segments = segments
        fills = _fills_acquired_range(sampled.numpy()) and not partial_fourier_axes(
            sampled.numpy()
        )
        if fills and motion is None:
            return coil_combined(volume, maps) if segments is None else start
        if start is not None:
            return start
        if motion is None:
            unfolded = self._unfolded(volume, maps, sampled, context, self.l2)
            if unfolded is not None:
                return unfolded
        start = cg_sense(
            volume, maps, sampled, self.iterations, context.device, l2=self.l2
        )
        if motion is None:
            return start
        _, image = self._shot_poses(
            volume, maps, sampled, motion, start, self.iterations, context, self.l2
        )
        return image

    def _shot_base(self, context, maps, masks, voxel):
        """Return the shot SENSE base of a slab (:func:`shot_sense_base`), built once per series for its maps, shot lines, voxel and device and kept in the stream (:meth:`~pulserver.recon.ReconContext.memoized`); each volume only poses it."""
        from .._calibration import digest

        # The maps come as a new tensor for every volume (reshaped from the
        # series' calibration), so they enter the key by the bytes of a
        # strided sample, not by identity: keyed by id, every volume built
        # and kept a base of its own.
        key = (
            "epi shot sense base",
            tuple(maps.shape),
            digest(maps[..., ::8, ::8].cpu().numpy()),
            digest(masks.cpu().numpy()),
            tuple(float(v) for v in voxel),
            str(context.device),
            _pics.POSED_MOVING_PHASE,
        )
        memoized = getattr(context, "memoized", None)
        if memoized is None:  # a bare context (offline calls, tests) keeps nothing
            return shot_sense_base(maps, masks, voxel, context.device)
        return memoized(
            key,
            lambda: shot_sense_base(maps, masks, voxel, context.device),
            what="EPI shot SENSE base",
        )

    def _motion(self, context, data, volume):
        """Return the ``(masks, voxel_size)`` of a segmented slab whose shot poses are fitted, ``voxel_size`` ``(z, y, x)`` in metres from its encoded space; ``None`` where ``shot_motion`` is off, the unit has fewer than two shots or the header states no encoded field of view."""
        if not self.shot_motion:
            return None
        masks = shot_masks(data.data, tuple(volume.shape[1:]))
        voxel = None if masks is None else _voxel_mm(context, data)
        return None if voxel is None else (masks, tuple(v / 1000.0 for v in voxel))

    def _shot_poses(self, volume, maps, sampled, motion, start, steps, context, l2):
        """Return the ``(masks, voxel_size, rotations, shifts)`` of a segmented slab and its conjugate-gradient image in those poses.

        ``motion`` is ``(masks, voxel_size)``. Each shot's pose relative to the
        first's is fitted together with the image, the object turning inside
        fixed coils under ``POSED_ENCODING = "shear"`` (motion-compensated
        SENSE, as mcSENSE: Chen, Wu and Chiew, Magn Reson Med 2024,
        doi:10.1002/mrm.30019), from ``start`` and from the previous slab's
        poses where it had as many shots
        (:func:`bartorch.tools.estimate_rigid_motion`,
        at most ``SHOT_MOTION_STEPS`` Gauss-Newton steps of
        ``SHOT_MOTION_ITERATIONS`` conjugate gradients on the central
        ``SHOT_MOTION_CENTRE`` of k-space (all of it by default), all of it where that centre keeps
        fewer than ``SHOT_MOTION_CENTRE_POINTS`` points along an axis,
        stopping once two steps move no
        voxel by ``SHOT_MOTION_TOLERANCE``). The image returned is then solved
        in the poses by ``steps`` conjugate-gradient steps from zero. Where that image leaves a relative data
        residual (:func:`data_residual`) of 1 or more, or none that is finite,
        it fits the data no better than no image: the poses are dropped with a
        warning, and ``None`` and the image solved at rest are returned.
        """
        from bartorch import tools

        begin = time.perf_counter()
        masks, voxel = motion
        previous = self.shot_poses
        rotations, shifts = (None, None)
        if previous is not None and previous[0].shape[0] == masks.shape[0]:
            rotations, shifts = previous
        fixed = _pics.POSED_ENCODING == "shear"
        moving = maps[0] if fixed and _pics.POSED_MOVING_PHASE == "coil0" else None
        centre = SHOT_MOTION_CENTRE
        if min(volume.shape[1:]) * centre < SHOT_MOTION_CENTRE_POINTS:
            centre = 1.0
        rotations, shifts, _, residual = tools.estimate_rigid_motion(
            volume,
            maps,
            masks,
            start,
            voxel,
            rotations,
            shifts,
            steps=SHOT_MOTION_STEPS,
            iterations=SHOT_MOTION_ITERATIONS,
            centre=centre,
            tolerance=SHOT_MOTION_TOLERANCE,
            fixed_coils=fixed,
            moving_phase=moving,
            device=context.device,
        )
        self.shot_poses = (rotations, shifts)
        posed = (masks, voxel, rotations, shifts)
        if _pics.POSED_ENCODING == "shear":
            posed = (*posed, self._shot_base(context, maps, masks, voxel))
        image = cg_sense(
            volume,
            maps,
            sampled,
            steps,
            context.device,
            l2=l2,
            motion=posed,
        )
        fit = data_residual(volume, maps, sampled, image, context.device, posed)
        if not np.isfinite(fit) or fit >= 1.0:
            _log.warning(
                "EPI slab solved in its fitted shot poses leaves a relative data "
                "residual of %.3g, no better than no image: the poses are dropped "
                "and the slab is solved at rest",
                fit,
            )
            self.shot_poses = None
            return None, cg_sense(volume, maps, sampled, steps, context.device, l2=l2)
        turns = np.degrees(
            np.arccos(np.clip((np.einsum("sii->s", rotations.numpy()) - 1) / 2, -1, 1))
        )
        _log.info(
            "EPI slab shot poses fitted jointly with its image: turn %s deg, "
            "shift %s mm, residual %.4f, %.1f s; image solved in them in %d steps "
            "from zero",
            np.round(turns, 3).tolist(),
            np.round(np.linalg.norm(shifts.numpy(), axis=1) * 1e3, 3).tolist(),
            residual,
            time.perf_counter() - begin,
            steps,
        )
        return posed, image

    def _grappa_filled(self, volume, device=None):
        """Return a slab's ``(coils, z, y, x)`` k-space with the samples its lattice skips filled by GRAPPA within its acquired range, or ``None`` where it is fully sampled or no forward slab calibration is held.

        The kernels of each lattice are fitted once (:func:`bartorch.tools.grappa_kernel`)
        and applied as :class:`bartorch.linop.Grappa`. Fit and fill run on
        ``device`` (the volume's own where ``None``); the filled k-space is
        returned on the volume's device.
        """
        import torch
        from bartorch import linop, tools

        sampled = volume.abs().sum(dim=0) > 0
        calibration = self.grappa_calibration
        if calibration is None or volume.shape[1] < 2 or bool(sampled.all()):
            return None
        home = volume.device
        on = torch.device(device) if device else home
        cell = tools.lattice_cell(sampled.cpu())
        key = (tuple(cell.shape), cell.numpy().tobytes(), str(on))
        kernels = self.grappa_kernels.get(key)
        if kernels is None:
            size = (_partition_kernel(cell.shape[0]), *EPI_GRAPPA_KERNEL)
            start = time.perf_counter()
            kernels = tools.grappa_kernel(
                torch.as_tensor(calibration).to(on, volume.dtype),
                cell,
                size,
                EPI_GRAPPA_LAMBDA,
            )
            self.grappa_kernels[key] = kernels
            _log.info(
                "EPI slab unfolded by GRAPPA: lattice cell %s, %d kernels of %s "
                "fitted in %.2f s",
                tuple(cell.shape),
                len(kernels),
                size,
                time.perf_counter() - start,
            )
        fill = linop.Grappa(kernels, cell, tuple(volume.shape))
        filled = fill(volume.to(on)) * _acquired_box(sampled).to(on)
        return filled.to(home)

    def _planes_grappa_filled(self, volume, data, bands, device=None):
        """Return a slice's or a multiband unit's ``(coils, planes, y, x)`` k-space with every plane filled by GRAPPA, or ``None`` where it is fully sampled or its calibration is not held.

        A multiband unit's bands are separated by split-slice GRAPPA trained on
        their single-band references, read with the unit's own lines and train
        (:func:`bartorch.tools.slice_grappa_kernel`), and returned on the
        unit's centred unitary band axis. The lines each plane skips in plane
        are then filled from its slice's calibration
        (:func:`bartorch.tools.grappa_kernel`, :class:`bartorch.linop.Grappa`).
        Kernels are fitted once per
        slice group and polarity, on ``device``; the k-space returns on the
        volume's device.
        """
        import torch
        from bartorch import fft, linop, tools

        sampled = volume.abs().sum(dim=0) > 0
        if bool(sampled.all()) or data.data is None:
            return None
        home = volume.device
        on = torch.device(device) if device else home
        reversed_ = int(data.counters.get("set", 0)) in REVERSED_SETS
        positions = plane_positions(
            data.data.reference, data.data.space, volume.shape[1]
        )
        planes = volume.to(on)
        if bands:
            planes = self._bands_separated(planes, sampled, positions, reversed_, on)
            if planes is None:
                return None
        filled = []
        for index, position in enumerate(positions):
            plane = planes[:, index]
            acquired = plane.abs().sum(dim=0) > 0
            if bool(acquired.all()):
                filled.append(plane)
                continue
            calibration = _slice_calibration(
                self.slice_calibrations, position, 1 if reversed_ else 0
            )
            if calibration is None:
                return None
            cell = tools.lattice_cell(acquired.cpu())
            key = ("plane", position, reversed_, cell.numpy().tobytes(), str(on))
            kernels = self.grappa_kernels.get(key)
            if kernels is None:
                kernels = tools.grappa_kernel(
                    torch.as_tensor(_acquired_region(calibration)).to(on, volume.dtype),
                    cell,
                    EPI_GRAPPA_KERNEL,
                    EPI_GRAPPA_LAMBDA,
                )
                self.grappa_kernels[key] = kernels
            plane = linop.Grappa(kernels, cell, tuple(plane.shape))(plane)
            filled.append(plane * _acquired_box(acquired).to(on))
        volume = torch.stack(filled, dim=1)
        if bands:
            volume = fft(volume, (1,), unitary=True)
        return volume.to(home)

    def _bands_separated(self, volume, sampled, positions, reversed_, device):
        """Return a multiband unit's ``(coils, bands, y, x)`` band planes in k-space, separated by split-slice GRAPPA on the lines it acquires (:class:`bartorch.linop.SliceGrappa`); ``None`` where a band's single-band reference is not held."""
        import torch
        from bartorch import fft, linop, tools

        lines = sampled.any(dim=(0, 2)).nonzero().flatten()
        partitions = sampled[:, lines].any(dim=2).to(torch.int8).argmax(dim=0)
        count = volume.shape[1]
        weights = fft(
            torch.eye(count, dtype=volume.dtype, device=device), (0,), unitary=True
        )
        encoding = weights[partitions.to(device)].T
        key = (
            "bands",
            tuple(positions),
            reversed_,
            tuple(lines.tolist()),
            tuple(partitions.tolist()),
            str(device),
        )
        kernels = self.grappa_kernels.get(key)
        if kernels is None:
            references = []
            for position in positions:
                reference = _slice_calibration(
                    [(s - SBREF_SET, a, k) for s, a, k in self.single_band_kspace],
                    position,
                    1 if reversed_ else 0,
                )
                if reference is None or reference.shape[-2:] != tuple(
                    volume.shape[-2:]
                ):
                    return None
                references.append(torch.as_tensor(reference)[:, lines.cpu()])
            kernels = tools.slice_grappa_kernel(
                torch.stack(references).to(device, volume.dtype),
                encoding,
                EPI_GRAPPA_KERNEL,
                EPI_GRAPPA_LAMBDA,
            )
            self.grappa_kernels[key] = kernels
        collapsed = volume[:, partitions.to(device), lines.to(device)]
        separate = linop.SliceGrappa(kernels, EPI_GRAPPA_KERNEL, tuple(collapsed.shape))
        separated = separate(collapsed.contiguous())
        separated = separated / encoding[:, None, :, None]
        planes = torch.zeros_like(volume)
        planes[:, :, lines.to(device)] = separated.transpose(0, 1)
        return planes

    def _unfolded(self, volume, maps, sampled, context, l2):
        """Return the unit's image by :class:`bartorch.apps.SenseUnfolding`, kept for later units of the same maps and sampling, or ``None`` where the lattice calls for conjugate gradients."""
        import collections

        grid = tuple(volume.shape[2:] if volume.shape[1] == 1 else volume.shape[1:])
        pattern = sampled.reshape(grid)
        key = (
            _fingerprint(maps),
            tuple(maps.shape),
            hash(pattern.numpy().tobytes()),
            float(l2),
            context.device,
        )
        cache = self.__dict__.setdefault("_unfoldings", collections.OrderedDict())
        if key in cache:
            cache.move_to_end(key)
            unfolding = cache[key]
        else:
            unfolding = self._unfolding(maps, pattern, grid, context, l2)
            cost = 0 if unfolding is None else unfolding.inverse.numel() * 8
            cache[key] = unfolding
            while len(cache) > 1 and sum(
                0 if u is None else u.inverse.numel() * 8 for u in cache.values()
            ) > max(EPI_UNFOLD_CACHE_BYTES, cost):
                cache.popitem(last=False)
        if unfolding is None:
            return None
        image = unfolding((volume * sampled).reshape(volume.shape[0], *grid))
        return image.to(volume.device).reshape(volume.shape[1:])

    def _unfolding(self, maps, pattern, grid, context, l2):
        """Return the :class:`bartorch.apps.SenseUnfolding` of a unit on the reconstruction's device, or ``None`` where its lattice exceeds ``EPI_UNFOLD_MAX_SET`` or ``EPI_UNFOLD_MAX_BYTES``."""
        import math

        import torch
        from bartorch import apps

        on = torch.device(context.device) if context.device else maps.device
        try:
            unfolding = apps.SenseUnfolding(
                maps.reshape(maps.shape[0], *grid).to(on),
                pattern.to(on),
                max(float(l2), CG_MIN_L2),
                max_set=min(
                    EPI_UNFOLD_MAX_SET, EPI_UNFOLD_MAX_BYTES // (8 * math.prod(grid))
                ),
            )
        except ValueError as error:
            _log.info("EPI unit solved by conjugate gradients: %s", error)
            return None
        _log.info(
            "EPI unit solved by SENSE unfolding: aliasing sets of %d voxels "
            "(periods %s)",
            unfolding.inverse.shape[-1],
            unfolding.periods,
        )
        return unfolding

    def _shot_phases(self, volume, maps, sampled, masks, templates, context, l2):
        """Return the ``(masks, phases)`` of a segmented unit and its conjugate-gradient image, or ``None`` and its image solved as one.

        The phase each shot adds to the image, relative to the first shot's,
        is fitted as a smooth function (:func:`fit_shot_phases`) against an
        image of the unit, from each of ``templates``, ``(name, image)``, in
        turn whose image has the unit's shape (its slice's SBRef, then its
        field pair's forward planes, :meth:`_pair_template`), or else from the
        SENSE image of its first shot alone (as MUSE starts), scaled onto the
        unit's solve as one by :func:`matched_template`. From each, the fit
        and the joint solve with the phases
        (:func:`bartorch.tools.shot_encoding`, ``SHOT_PHASE_CG_ITERATIONS``
        steps) alternate until an alternation lowers the data residual by
        less than ``SHOT_PHASE_TOLERANCE``, at most ``SHOT_PHASE_ITERATIONS``
        times. The phases of the start that leaves the least residual are kept
        where it is below that solve's. A unit whose solve as one leaves a
        residual of at most ``SHOT_PHASE_FLOOR``, or that no start improves,
        is solved as one. The fits and residuals run on ``context.device``,
        as the solves do; the phases and the image are returned on the host.
        """
        import torch
        from bartorch import tools

        begin = time.perf_counter()
        device = context.device
        on = torch.device(device) if device is not None else volume.device
        placed = (volume.to(on), maps.to(on), masks.to(on))
        steps = self.shot_iterations
        merged = cg_sense(volume, maps, sampled, steps, device, l2=l2)
        count = int(masks.shape[0])
        flat = torch.zeros((count, *volume.shape[1:]), device=on)
        before = tools.shot_residual(*placed, merged.to(on), flat)
        if before <= SHOT_PHASE_FLOOR:
            return None, merged
        basis = tools.shot_phase_basis(tuple(volume.shape[1:]), SHOT_PHASE_ORDER).to(on)

        def joint(phases):
            return cg_sense(
                volume,
                maps,
                sampled,
                steps,
                device,
                l2=l2,
                shots=(masks, torch.exp(1j * phases).cpu()),
            ).to(on)

        starts = [
            (name, image)
            for name, image in templates
            if image is not None and tuple(image.shape) == tuple(volume.shape[1:])
        ]
        if not starts:
            first = masks[0][..., None].expand(sampled.shape) & sampled
            starts = [
                (
                    "its first shot alone",
                    cg_sense(volume * first, maps, first, steps, device, l2=l2),
                )
            ]
        best = None
        for against, template in starts:
            image, phases = matched_template(template.to(on), merged.to(on)), flat
            residual = math.inf
            for _ in range(SHOT_PHASE_ITERATIONS):
                fitted = fit_shot_phases(*placed, image, phases, basis)
                solved = joint(fitted)
                lower = tools.shot_residual(*placed, solved, fitted)
                if lower >= residual:
                    break
                image, phases, previous, residual = solved, fitted, residual, lower
                if previous - residual < SHOT_PHASE_TOLERANCE * previous:
                    break
            _log.info(
                "shot phases of a unit of %d shots fitted against %s: data "
                "residual %.3f, %.3f solved as one",
                count,
                against,
                residual,
                before,
            )
            if best is None or residual < best[0]:
                best = (residual, phases, image, against)
        seconds = time.perf_counter() - begin
        if best is None or not best[0] < before:
            _log.info(
                "a unit of %d shots is solved as one%s (%.2f s)",
                count,
                "" if starts else ": it has no reference image",
                seconds,
            )
            return None, merged
        residual, phases, image, against = best
        phases, image = phases.cpu(), image.cpu()
        _log.info(
            "shot phases of a unit of %d shots kept, fitted against %s: data "
            "residual %.3f, %.3f solved as one, in %.2f s",
            count,
            against,
            residual,
            before,
            seconds,
        )
        return (masks, torch.exp(1j * phases).to(torch.complex64)), image

    def _maps(self, context, data, volume, segmented=False):
        """Return the unit's coil maps shaped as ``volume``: its slice's, its bands' slices', else fitted once to it and kept.

        Maps come from the calibration the scan opens with, fitted by nlinv
        and cropped to their support (:func:`epi_nlinv_estimate`). From a
        single-band slice's SBRef on, its maps are fitted by nlinv to every
        line of the reference (:func:`full_resolution_maps`), its lattice
        gaps filled by SPIRiT from the slice's calibration. A ``segmented``
        reference that holds every line is unfolded by its slice's
        calibration maps, and its maps are fitted once its shot phases are
        removed (:meth:`_maps_after_shots`).
        """
        estimate = _maps_estimate(context, data)
        try:
            maps = coil_maps(
                context, _polarity_of(data, volume), estimate=estimate
            ).reshape(volume.shape)
        except MissingCalibration as missing:
            bands = band_maps(context, data, volume.shape)
            if bands is not None:
                return bands
            plane = slab_plane_maps(context, data)
            if plane is not None and plane.shape == volume.shape:
                return plane
            key = (
                "epi own maps",
                int(data.counters.get("slice", 0)),
                int(data.counters.get("set", 0)),
                _id(context.noise),
                _id(context.coil_compression),
            )
            reason = missing

            def fitted():
                self._self_calibrated(context, data, reason)
                return estimate(volume)

            return context.memoized(key, fitted)
        if volume.shape[1] != 1:
            return maps
        location = int(data.counters.get("slice", 0))
        if location in self.full_resolution_maps:
            return self.full_resolution_maps[location]
        if int(data.counters.get("set", 0)) != SBREF_SET:
            return maps
        if not bool(volume.abs().any()):
            return maps
        encoded = fully_encoded(volume[:, 0])
        if encoded and segmented:
            return maps
        calibration = None
        if not encoded:
            calibration = self._slice_calibration(data)
            if calibration is None:
                return maps
        import torch

        start = time.perf_counter()
        refined = full_resolution_maps(
            volume[:, 0],
            None
            if calibration is None
            else torch.from_numpy(np.ascontiguousarray(calibration, np.complex64)),
            context.device,
            _voxel_mm(context, data),
        )[:, None].to(maps.device, maps.dtype)
        self.full_resolution_maps[location] = refined
        _log.info(
            "coil maps of slice %d fitted at full resolution to its %sSBRef in %.2f s",
            location,
            "" if calibration is None else "SPIRiT-filled ",
            time.perf_counter() - start,
        )
        return refined

    def _slice_calibration(self, data):
        """Return the ``(coils, y, x)`` calibration k-space of the unit's slice, set 0's where there are several; ``None`` where there is none."""
        if data.data is None:
            return None
        position = _along_slice(data.data.reference)
        found = [
            (entry_set != 0, values)
            for entry_set, along, values in self.slice_calibrations
            if abs(along - position) <= BAND_TOLERANCE_MM
        ]
        return min(found, key=lambda entry: entry[0])[1] if found else None

    def recon(self, context: ReconContext, branch: str, data: ReconData):
        del branch
        unit = self.unit_image(context, data)
        if unit is None:
            return None
        buffer, data, image = unit
        location = int(data.counters.get("slice", 0))
        polarity = int(data.counters.get("set", 0))
        if self.held_pairs and polarity not in FIELD_PAIR_SETS:
            self._release_pairs(context)
        if polarity in FIELD_PAIR_SETS:
            self.field_pair.setdefault(location, {})[polarity] = (
                self.pair_magnitudes.pop((location, polarity), np.abs(image)),
                buffer.space,
                buffer.reference,
                _train(buffer),
            )
            return None
        if self.field_pair:
            self._field_from_pair(context)
        if polarity in (1, SBREF_SET):
            # The reversed and the SBRef volumes are no images of
            # the series.
            return None
        return self._results(
            context, data, self._corrected(context, np.abs(image), location, buffer)
        )

    def _field_from_pair(self, context) -> None:
        """Estimate the stack's field from its field pair and keep it for the exam."""
        forward_set, reversed_set = FIELD_PAIR_SETS
        pairs = []
        train = None
        for location, by_set in sorted(self.field_pair.items()):
            if {forward_set, reversed_set} <= set(by_set):
                image, space, acquisition, train = by_set[forward_set]
                pairs.append(
                    (location, space, acquisition, image, by_set[reversed_set][0])
                )
        self.field_pair = {}
        if not pairs or self.hysco is not None:
            return
        self._estimate_field(pairs, "its field pair", getattr(context, "device", None))
        if self.field is not None:
            self.field = self.field._replace(train=train)
            context.exam.set(SUSCEPTIBILITY_FIELD, self.field)

    def _results(self, context, data, image):
        """Return the image's results, its geometry its own unit's whatever unit closed, the bands of a multiband unit each corrected in its plane."""
        corrections = self.corrections
        history = [
            "PULSERVER",
            "PYTHON",
            self.solver,
        ]
        planes = self._band_positions(data, image.shape[0]) if image.ndim == 3 else None
        if corrections is not None:
            image = corrections.unwarped(image, context, data, planes)
            history += corrections.applied()
        results = [
            ReconResult(
                np.abs(image),
                reference=data.data.reference,
                attributes={"ImageProcessingHistory": history},
            )
        ]
        if corrections is not None:
            if corrections.intensity is not None:
                self._prescribe_receive_field(data, np.shape(results[0].data))
            results = corrections.intensity_corrected(results, data, planes is not None)
        if self.diffusion is not None:
            results += self.diffusion.add(
                int(data.counters.get("slice", 0)),
                int(data.counters.get("repetition", 0)),
                results[0].data,
                data.data.reference,
            )
        return results

    def _estimate_field(self, pairs, against, device=None) -> None:
        """Estimate the stack's displacement field from pairs of images of opposite phase-encode polarity.

        ``pairs`` holds ``(slice, space, acquisition, image, reference)`` per
        slice of the stack, ``reference`` read with the phase encode reversed;
        ``against`` names the reference in the log. Every plane of the pairs,
        a slice, a band of a multiband group or a partition of a 3D volume, is
        placed at its position along the slice direction
        (:func:`plane_positions`); the planes are stacked in that order and
        corrected as one volume, the median spacing of their positions its
        third voxel size, and each slice takes the field of its own planes.
        """
        start = time.perf_counter()
        planes = []
        for location, space, acquisition, image, reference in pairs:
            if not space.recon_fov:
                self.hysco = "the header states no reconstruction field of view"
                return
            images = image if image.ndim == 3 else image[None]
            references = reference if reference.ndim == 3 else reference[None]
            for index, position in enumerate(
                plane_positions(acquisition, space, images.shape[0])
            ):
                planes.append(
                    (position, location, index, images[index], references[index])
                )
        planes.sort(key=lambda plane: plane[0])
        space = pairs[0][1]
        voxel = tuple(
            1e3 * fov / n
            for fov, n in zip(space.recon_fov, space.recon_matrix, strict=False)
        )[-2:]
        image = np.stack([plane[3] for plane in planes])
        reference = np.stack([plane[4] for plane in planes])
        if len(planes) == 1:
            image, reference = image[0], reference[0]
        else:
            spacing = float(np.median(np.diff([plane[0] for plane in planes])))
            voxel = (spacing, *voxel)
        try:
            field = susceptibility_field(
                image, reference, voxel, device, **self.pair_jacobian
            )
        except ImportError as error:
            self.hysco = f"PyHySCO is not installed ({error})"
            return
        except Exception:
            _log.exception(
                "the susceptibility distortion field could not be estimated; the "
                "images are sent uncorrected"
            )
            self.hysco = "its field could not be estimated"
            return
        field = field if field.ndim == 3 else field[None]
        fov = tuple(1e3 * float(f) for f in space.recon_fov[-2:])
        self.field = PlaneField(
            positions=np.array([plane[0] for plane in planes]),
            fields=np.asarray(field),
            voxel=tuple(voxel[-2:]),
            mm_per_hz=self.pair_geometry.pair_mm_per_hz(fov[0]),
            fov=fov,
            slice_dir=tuple(
                float(v) for v in getattr(pairs[0][2], "slice_dir", (0, 0, 1))
            ),
            train=None,
        )
        _log.info(
            "susceptibility displacement field of a stack of %d planes %s "
            "estimated in %.2f s against %s",
            len(planes),
            image.shape,
            time.perf_counter() - start,
            against,
        )

    def _corrected(self, context, image, location, buffer):
        """Return ``image`` corrected by the stack's field, the exam's where the stack has none, or as it is with the reason logged."""
        field = self.field
        if field is None and self.hysco is None:
            field = context.exam.get(SUSCEPTIBILITY_FIELD)
        if field is not None and self.hysco is None:
            planes = image if image.ndim == 3 else image[None]
            fov = tuple(1e3 * float(f) for f in buffer.space.recon_fov[-2:])
            mm_per_hz = self.pair_geometry.train_mm_per_hz(fov[0])
            displacement, reason = field.at(
                plane_positions(buffer.reference, buffer.space, planes.shape[0]),
                _train(buffer),
                getattr(buffer.reference, "slice_dir", (0, 0, 1)),
                planes.shape[-2:],
                mm_per_hz=mm_per_hz,
                fov=fov,
            )
            voxel = (
                field.voxel
                if mm_per_hz is None
                else (fov[0] / planes.shape[-2], fov[1] / planes.shape[-1])
            )
            if displacement is not None:
                if self.corrections is not None:
                    self.corrections.ran(
                        "HYSCO",
                        "susceptibility distortion of a %s image corrected by the "
                        "stack's displacement field",
                        image.shape,
                    )
                if image.ndim == 3:
                    depth = 1e3 * float(buffer.space.recon_fov[0]) / image.shape[0]
                    return undistorted(
                        image, displacement, (depth, *voxel), **self.jacobian
                    )
                return undistorted(image, displacement[0], voxel, **self.jacobian)
        elif self.hysco is not None:
            reason = self.hysco
        else:
            reason = "no field pair (sets 2 and 3) came before it"
        level = logging.DEBUG if reason in self._skips_logged else logging.WARNING
        self._skips_logged.add(reason)
        _log.log(
            level,
            "slice %d is not corrected for susceptibility distortion: %s",
            location,
            reason,
        )
        return image


class PlaneField(NamedTuple):
    """A susceptibility displacement field on the planes of a stack, at their positions along its slice direction.

    Attributes
    ----------
    positions : numpy.ndarray
        Position (mm) of each plane along ``slice_dir``, ascending.
    fields : numpy.ndarray
        Displacement (mm) along the phase encode of each plane, as
        :func:`susceptibility_field` gives it.
    voxel : tuple of float
        In-plane voxel size (mm), phase encode then readout.
    slice_dir : tuple of float
        Slice direction of the stack.
    train : tuple
        :func:`_train` of the field pair, which a series has to share to
        take the field, unless the pair states its geometry.
    mm_per_hz : float | None
        Displacement (mm) along the phase encode of the pair per Hz of
        field, from the geometry the header states for it
        (:class:`PairGeometry`); ``None`` where it states none.
    fov : tuple of float | None
        In-plane field of view (mm) of the pair, phase encode then readout.
    """

    positions: np.ndarray
    fields: np.ndarray
    voxel: tuple
    slice_dir: tuple
    train: tuple | None
    mm_per_hz: float | None = None
    fov: tuple | None = None

    def at(self, positions, train, slice_dir, shape, *, mm_per_hz=None, fov=None):
        """Return the displacement at the planes ``positions`` (mm) along ``slice_dir``, linear between this field's planes, and ``None`` with the reason where it holds none.

        A plane takes the nearest plane of the field within half the field's
        spacing beyond its end planes. A series sampled otherwise than the
        pair (``train``) takes the field where both state their geometry: its
        ``mm_per_hz`` along the phase encode and its in-plane ``fov`` (mm).
        The displacement is then rescaled by the ratio of the two
        ``mm_per_hz`` and resampled onto the series' grid of ``shape``
        (:func:`regridded`).
        """
        stated = None not in (self.mm_per_hz, self.fov, mm_per_hz, fov)
        resampled = stated and train != self.train
        if self.train is not None and train != self.train and not stated:
            return (
                None,
                "its phase-encode sampling or geometry differs from the field pair's",
            )
        if abs(abs(float(np.dot(slice_dir, self.slice_dir))) - 1.0) > 1e-3:
            return None, "its slices are not parallel to the field pair's"
        if self.fields.shape[-1] != shape[-1] and not resampled:
            return None, "its matrix differs from the field pair's"
        positions = np.asarray(positions, float)
        if len(self.positions) == 1:
            spacing = np.inf
        else:
            spacing = float(np.median(np.diff(self.positions)))
        margin = 0.5 * spacing if np.isfinite(spacing) else 0.5
        low, high = self.positions[0] - margin, self.positions[-1] + margin
        if np.any(positions < low - 1e-6) or np.any(positions > high + 1e-6):
            return None, "it lies outside the field pair's stack"
        if len(self.positions) == 1:
            planes = np.repeat(self.fields[:1], len(positions), axis=0)
        else:
            upper = np.clip(
                np.searchsorted(self.positions, positions), 1, len(self.positions) - 1
            )
            lower = upper - 1
            weight = (positions - self.positions[lower]) / (
                self.positions[upper] - self.positions[lower]
            )
            weight = np.clip(weight, 0.0, 1.0)[:, None, None]
            planes = (1 - weight) * self.fields[lower] + weight * self.fields[upper]
        if resampled:
            planes = (mm_per_hz / self.mm_per_hz) * regridded(
                planes, self.fov, fov, shape
            )
        return planes, None


def regridded(fields, fov, to_fov, shape):
    """Return the displacement ``fields`` ``(planes, n + 1, m)`` over the in-plane ``fov`` (mm) sampled on the grid of ``shape`` over ``to_fov``.

    The phase encode is sampled at the voxel edges, as
    :func:`susceptibility_field` gives it, the readout at the voxel centres,
    both grids centred as an FFT centres them (voxel ``n // 2`` at the
    centre); linear (:func:`bartorch.interpolate`), the field's outermost
    samples held beyond its grid.
    """
    import bartorch
    import torch

    lines, columns = fields.shape[-2] - 1, fields.shape[-1]
    edges = (np.arange(shape[-2] + 1) - shape[-2] // 2 - 0.5) * (to_fov[0] / shape[-2])
    centres = (np.arange(shape[-1]) - shape[-1] // 2) * (to_fov[1] / shape[-1])
    line = np.clip(edges * lines / fov[0] + lines // 2 + 0.5, 0, lines)
    column = np.clip(centres * columns / fov[1] + columns // 2, 0, columns - 1)
    coord = np.stack(np.broadcast_arrays(line[:, None], column[None, :]), axis=-1)
    sampled = bartorch.interpolate(
        torch.from_numpy(np.ascontiguousarray(fields, dtype=np.complex64)),
        torch.from_numpy(coord.astype(np.float32)),
        axes=(1, 2),
    )
    return sampled.real.numpy().astype(fields.dtype)


class PairGeometry(NamedTuple):
    """The geometry a field pair designed apart from its scan states, and the scan's own, from the header's user parameters.

    Attributes
    ----------
    echo_time : float | None
        ``FieldPairEchoTime`` (s), the pair's echo time, at which its field
        is fitted.
    echo_spacing, line_step : float | None
        ``FieldPairEchoSpacing`` (s) and ``FieldPairLineStep``, the lines
        between the pair's successive echoes.
    train_echo_spacing, train_line_step : float | None
        ``TrainEchoSpacing`` (s) and ``TrainLineStep``, the scan's.
    spin_echo : bool
        ``FieldPairSpinEcho``: the pair's echo is refocused, its signal not
        weighted by T2*, so its field is fitted with the full Jacobian.
    """

    echo_time: float | None = None
    echo_spacing: float | None = None
    line_step: float | None = None
    train_echo_spacing: float | None = None
    train_line_step: float | None = None
    spin_echo: bool = False

    @classmethod
    def from_header(cls, header) -> PairGeometry:
        """Read the user parameters; each one absent or not positive is ``None``."""

        def read(name):
            if header is None:
                return None
            try:
                value = float(user_parameter(header, name, 0.0))
            except (TypeError, ValueError):
                return None
            return value if value > 0.0 else None

        return cls(
            echo_time=read("FieldPairEchoTime"),
            echo_spacing=read("FieldPairEchoSpacing"),
            line_step=read("FieldPairLineStep"),
            train_echo_spacing=read("TrainEchoSpacing"),
            train_line_step=read("TrainLineStep"),
            spin_echo=read("FieldPairSpinEcho") is not None,
        )

    def pair_mm_per_hz(self, fov_mm) -> float | None:
        """Return the pair's displacement (mm) per Hz over a phase-encode field of view of ``fov_mm``."""
        if None in (self.echo_spacing, self.line_step):
            return None
        return self.echo_spacing / self.line_step * fov_mm

    def train_mm_per_hz(self, fov_mm) -> float | None:
        """Return the scan's displacement (mm) per Hz over ``fov_mm``, ``None`` unless the pair's is stated too."""
        if None in (
            self.echo_spacing,
            self.line_step,
            self.train_echo_spacing,
            self.train_line_step,
        ):
            return None
        return self.train_echo_spacing / self.train_line_step * fov_mm


def _train(buffer) -> tuple:
    """Return what a series shares with a field pair whose field it takes: in-plane matrix and field of view, dwell time and phase-encode line step."""
    profile = buffer.mask.reshape(-1, *buffer.mask.shape[-2:]).any(axis=(0, 2))
    lines = np.flatnonzero(profile)
    step = int(np.diff(lines).min()) if lines.size > 1 else 1
    space = buffer.space
    return (
        tuple(int(n) for n in space.recon_matrix[-2:]),
        tuple(round(float(f), 6) for f in space.recon_fov[-2:]),
        None if buffer.sample_time is None else round(float(buffer.sample_time), 9),
        step,
    )


def plane_positions(acquisition, space, count) -> list[float]:
    """Return the position (mm) along the slice direction of each of a unit's ``count`` planes.

    The reference acquisition's position is that of plane ``count // 2``, the
    voxel an FFT centres; the planes, the partitions of the unit's
    reconstruction space, are one voxel of that space's field of view apart.
    """
    centre = _along_slice(acquisition)
    if count == 1:
        return [centre]
    depth = 1e3 * float(space.recon_fov[0]) / count
    return [centre + (index - count // 2) * depth for index in range(count)]


#: Acceleration per joint solve (in-plane line step times partition step times
#: bands, over every shot of the unit) from which a stream is compressed to
#: ``EPI_VIRTUAL_COILS_ACCELERATED`` virtual channels instead of
#: ``virtual_coils``: a solve that unfolds this much needs more of the array's
#: sensitivity variation than the first six compressed channels carry.
EPI_ACCELERATED_SOLVE = 6.0
EPI_VIRTUAL_COILS_ACCELERATED = 12

#: Sobolev weight of the EPI coil maps on their calibration grid. Below
#: BART's, the maps follow the steep sensitivity next to the coil elements:
#: along the scalp of a close-fitting array, where the scalp is far brighter
#: than the brain and smoother maps fold it into the brain at R=3, and across
#: the end partitions of a slab whose signal reaches them and wraps onto each
#: other.
EPI_SOBOLEV = 1.0


#: Kernel extent, consistency weight and conjugate-gradient steps of the
#: SPIRiT reconstruction :func:`full_resolution_maps` draws coil maps from.
SPIRIT_KERNEL = 5
SPIRIT_WEIGHT = 1.0
SPIRIT_ITERATIONS = 100


#: ESPIRiT eigenvalue at and below which the nlinv coil maps of EPI
#: calibration and SBRef data are set to zero (:func:`bartorch.apps.nlinv_maps`
#: ``crop``), and the margin, in mm, by which that support is grown so that a
#: head moved by up to that much stays inside it. Maps that run on smoothly
#: into the air leave a band of residual in the low-signal background behind
#: the occiput, where an unfolding takes their extrapolation for signal;
#: ``None`` keeps the maps everywhere. Images are zero outside the grown
#: support.
EPI_MAP_CROP: float | None = 0.8
EPI_MAP_MARGIN_MM = 6.0


def full_resolution_maps(kspace, calibration, device, voxel_mm=None):
    """Return coil maps of a slice fitted by NLINV to every line of its SBRef.

    Where ``calibration`` is given, the lattice gaps of ``kspace`` are first
    filled coil by coil by SPIRiT, its kernel fitted to the slice's
    calibration. NLINV then fits the maps to every line
    (:func:`bartorch.apps.nlinv_maps`, at ``EPI_SOBOLEV``, cropped by
    :func:`map_crop`). Maps fitted to the calibration's few central lines are
    too smooth next to the elements of a close-fitting array, where the steep
    sensitivity of the bright scalp folds into the brain.

    Parameters
    ----------
    kspace : torch.Tensor
        ``(coils, y, x)`` centred k-space of a slice, zero where not sampled.
    calibration : torch.Tensor or None
        ``(coils, y, x)`` calibration k-space of the slice, zero outside its
        central lines; ``None`` where ``kspace`` holds every line.
    device : str or torch.device
        Device of the kernel fit, the SPIRiT solve and the NLINV fit.
    voxel_mm : tuple of float, default=None
        Voxel size in mm, for the margin of the crop.

    Returns
    -------
    torch.Tensor
        ``(coils, y, x)`` complex64 maps, of unit root-sum-of-squares inside
        their support, on ``device``.
    """
    import torch
    from bartorch import apps, linop, optim, tools

    kspace = kspace.to(device, torch.complex64)
    grid = tuple(kspace.shape[1:])
    shape = tuple(kspace.shape)
    if calibration is not None:
        lines = torch.nonzero(calibration.abs().sum(dim=(0, 2)) > 0)[:, 0]
        region = calibration[:, int(lines[0]) : int(lines[-1]) + 1]
        kernel = tools.spirit_kernel(
            region.to(device, torch.complex64).contiguous(), SPIRIT_KERNEL
        )
        sampling = linop.Diagonal(
            (kspace.abs().sum(dim=0, keepdim=True) > 0).to(torch.complex64), shape
        )
        solve = optim.CG(
            terms=optim.Tikhonov(
                SPIRIT_WEIGHT, operator=linop.spirit_consistency(kernel, grid)
            ),
            maxiter=SPIRIT_ITERATIONS,
        )
        kspace = solve(kspace, sampling).reshape(shape)
    fitted = apps.nlinv_maps(
        kspace, size=max(grid), sobolev=EPI_SOBOLEV, **map_crop(voxel_mm)
    )
    return fitted.reshape(shape).to(torch.complex64)


def fully_encoded(kspace):
    """Return whether ``(coils, y, x)`` k-space holds every phase-encode line of its grid."""
    return bool((kspace.abs().sum(dim=(0, 2)) > 0).all())


def _partition_kernel(period):
    """Return the GRAPPA kernel extent along the partition axis of a lattice with ``period`` partitions per cell: one where every partition is read."""
    return 1 if period == 1 else period + 1 + period % 2


def _slice_calibration(stored, position, polarity):
    """Return the ``(coils, y, x)`` k-space of ``stored`` ``(polarity, position, k-space)`` at a plane's position, of the given polarity or else the forward one; ``None`` where none is held."""
    for wanted in (polarity, 0):
        for entry, along, kspace in stored:
            if entry == wanted and abs(along - position) <= BAND_TOLERANCE_MM:
                return kspace
    return None


def _fingerprint(maps):
    """Return a hash of the values of ``maps``, at most 65536 of them evenly spaced.

    Identifies the maps an unfolding was built for by their contents: the
    storage of a unit's maps is freed after the unit, and the next unit's maps,
    another slice's, can be allocated at the same address.
    """
    flat = maps.reshape(-1)
    step = max(1, flat.numel() // 65536)
    return hash(flat[::step].detach().cpu().numpy().tobytes())


def _acquired_box(sampled):
    """Return the box of a ``(z, y, x)`` sampling mask's acquired range along every axis, as a mask."""
    import torch

    box = torch.ones(sampled.shape, dtype=torch.bool)
    for axis in range(sampled.ndim):
        others = tuple(a for a in range(sampled.ndim) if a != axis)
        lines = sampled.cpu().any(dim=others).nonzero().flatten()
        index = torch.arange(sampled.shape[axis])
        shape = [1] * sampled.ndim
        shape[axis] = -1
        box &= ((index >= lines.min()) & (index <= lines.max())).reshape(shape)
    return box


def _acquired_region(kspace):
    """Return ``(coils, *grid)`` calibration k-space cropped to the box its samples span."""
    acquired = np.abs(kspace).sum(axis=0) > 0
    spans = []
    for axis in range(acquired.ndim):
        others = tuple(a for a in range(acquired.ndim) if a != axis)
        lines = np.flatnonzero(acquired.any(axis=others))
        spans.append(slice(int(lines[0]), int(lines[-1]) + 1))
    return np.ascontiguousarray(kspace[(slice(None), *spans)])


def _voxel_mm(context, data):
    """Return the ``(z, y, x)`` voxel size in mm of the encoded space of ``data``; ``None`` where the header states none."""
    encodings = getattr(getattr(context, "header", None), "encoding", None) or ()
    reference = getattr(getattr(data, "data", None), "reference", None)
    if reference is None:
        reference = getattr(getattr(data, "ref", None), "reference", None)
    index = int(getattr(reference, "encoding_space_ref", 0) or 0)
    if index >= len(encodings):
        return None
    space = encodings[index].encodedSpace
    fov, matrix = space.fieldOfView_mm, space.matrixSize
    voxel = tuple(
        float(getattr(fov, axis) or 0) / max(int(getattr(matrix, axis) or 1), 1)
        for axis in ("z", "y", "x")
    )
    return None if min(voxel) <= 0 else voxel


def _maps_estimate(context, data):
    """:func:`epi_nlinv_estimate` with the voxel size of ``data`` for its crop."""
    return functools.partial(epi_nlinv_estimate, voxel_mm=_voxel_mm(context, data))


def map_crop(voxel_mm=None):
    """Return the ``crop`` and ``margin`` options of :func:`bartorch.apps.nlinv_maps` for ``EPI_MAP_CROP``.

    ``margin`` is ``EPI_MAP_MARGIN_MM`` in voxels of the smallest of
    ``voxel_mm``, rounded up; with no voxel size given, ``EPI_MAP_MARGIN_MM``
    over 2 mm. Empty where ``EPI_MAP_CROP`` is ``None``.
    """
    if EPI_MAP_CROP is None:
        return {}
    size = min(v for v in voxel_mm if v > 0) if voxel_mm else 2.0
    return {"crop": EPI_MAP_CROP, "margin": math.ceil(EPI_MAP_MARGIN_MM / size)}


def epi_nlinv_estimate(kspace, voxel_mm=None):
    """Return the coil maps of EPI calibration k-space by :func:`~pulserver.recon.handlers.pics.nlinv_estimate` at ``EPI_SOBOLEV``, cropped by :func:`map_crop`.

    A slab's maps are fitted without phase-pole correction: at ``EPI_SOBOLEV``
    the correction makes BART's fit of a 7T head calibration over ten times
    slower, and in a simulation of a 128 mm slab the images came out as close
    to the fully sampled gradient echo without it, with no dark spot.
    ``voxel_mm`` is the voxel size of ``kspace`` in mm.
    """
    slab = kspace.ndim == 4 and kspace.shape[1] > 1
    options = {} if EPI_SOBOLEV is None else {"sobolev": EPI_SOBOLEV}
    if slab:
        options["phase_pole"] = False
    return nlinv_estimate(kspace, **options, **map_crop(voxel_mm))


def band_maps(context, data, shape):
    """Return the coil maps of a multiband group, its bands' slices' maps stacked as its partitions; ``None`` where the stream holds no maps for some band.

    Band ``p`` of a group of ``shape[1]`` bands lies at the position of
    partition ``p`` (:func:`plane_positions`), and takes the maps the stream
    stored for the slice of that position and the unit's set, else of that
    position in set 0, within ``BAND_TOLERANCE_MM``.
    """
    import torch

    stored = []
    for key, maps in context.coil_maps.items():
        position = getattr(maps, "geometry", {}).get("position")
        normal = getattr(maps, "geometry", {}).get("slice_dir")
        if position is None or normal is None:
            continue
        key_set = key[1] if isinstance(key, tuple) else 0
        along = float(np.asarray(position) @ np.asarray(normal))
        stored.append((key_set, along, maps.maps))
    planes = _band_planes(stored, data, shape)
    return None if planes is None else torch.from_numpy(planes)


def _polarity_of(data, volume):
    """Return ``data``, or for a reversed volume of a slab a view of it counted in the slab calibration's reversed set.

    A slab's FLEET calibration stores maps for each phase-encode polarity,
    set 0 forward and set 1 reversed (:func:`coil_maps`). The field pair's
    reversed volume and the reversed SBRef are distorted as the
    calibration's reversed lines are, so they are unfolded by those maps.
    """
    polarity = int(data.counters.get("set", 0))
    if volume.shape[1] < 2 or data.ref is not None or polarity not in REVERSED_SETS:
        return data
    return dataclasses.replace(data, counters={**data.counters, "set": 1})


def slab_plane_maps(context, data):
    """Return the coil maps of a single-plane unit drawn from a slab's maps at its partition; ``None`` where the stream holds no slab through it.

    A slab's maps ``(coils, partitions, y, x)`` stored in the stream serve a
    plane parallel to the slab, on the same in-plane grid, lying within
    ``PARTITION_TOLERANCE`` of a partition's centre (:func:`plane_positions`).
    A plane of the reversed field-pair set takes the maps of the slab's
    reversed calibration (set 1) where the stream holds them, every other
    plane those of set 0.

    Returns
    -------
    torch.Tensor or None
        ``(coils, 1, y, x)`` complex64 maps on the host.
    """
    import torch

    buffer = data.data
    if buffer is None:
        return None
    reversed_set = FIELD_PAIR_SETS[1]
    wanted = 1 if int(data.counters.get("set", 0)) == reversed_set else 0
    along = _along_slice(buffer.reference)
    normal = np.asarray(getattr(buffer.reference, "slice_dir", (0, 0, 1)), float)
    plane = tuple(buffer.image_shape[-2:])
    found = {}
    for key, stored in context.coil_maps.items():
        maps = np.asarray(getattr(stored, "maps", None))
        geometry = getattr(stored, "geometry", {})
        extent = geometry.get("extent")
        if maps.ndim != 4 or maps.shape[1] < 2 or extent is None:
            continue
        if tuple(maps.shape[-2:]) != plane:
            continue
        slab_normal = np.asarray(geometry.get("slice_dir") or (0, 0, 1), float)
        if abs(abs(float(slab_normal @ normal)) - 1.0) > 1e-3:
            continue
        centre = float(np.asarray(geometry.get("position") or (0, 0, 0)) @ slab_normal)
        depth = float(extent[0]) / maps.shape[1]
        offset = (along * float(slab_normal @ normal) - centre) / depth
        index = round(offset) + maps.shape[1] // 2
        if abs(offset - round(offset)) > PARTITION_TOLERANCE or not (
            0 <= index < maps.shape[1]
        ):
            continue
        key_set = key[1] if isinstance(key, tuple) else 0
        found[key_set] = maps[:, index : index + 1]
    chosen = found.get(wanted, found.get(0))
    return None if chosen is None else torch.from_numpy(np.ascontiguousarray(chosen))


#: Fraction of a partition within which a plane lies on its centre.
PARTITION_TOLERANCE = 0.1


def _band_planes(stored, data, shape):
    """Return the entries of ``stored`` at the planes of a multiband unit, stacked as ``(coils, bands, y, x)``; ``None`` where a band has none.

    ``stored`` holds ``(set, position in mm, (coils, *plane) array)``. A
    band takes the entry of the unit's set at its plane's position within
    ``BAND_TOLERANCE_MM``, else that of set 0.
    """
    buffer = data.data
    if buffer is None or len(shape) != 4 or shape[1] < 2:
        return None
    polarity = int(data.counters.get("set", 0))
    planes = []
    for position in plane_positions(buffer.reference, buffer.space, shape[1]):
        found = None
        for key_set in (polarity, 0):
            found = next(
                (
                    values
                    for entry_set, along, values in stored
                    if entry_set == key_set
                    and abs(along - position) <= BAND_TOLERANCE_MM
                ),
                None,
            )
            if found is not None:
                break
        if found is None or found.shape[-2:] != tuple(shape[-2:]):
            return None
        planes.append(found.reshape(found.shape[0], *shape[-2:]))
    return np.ascontiguousarray(np.stack(planes, axis=1))


#: Distance (mm) within which a stored slice's position is a band's.
BAND_TOLERANCE_MM = 0.01


def _on_plane(image, shape):
    """Return a 2D complex ``image`` on a plane of ``shape``, Fourier-interpolated over the same field of view where its matrix differs."""
    import bartorch

    image = image.reshape(image.shape[-2:]) if image.dim() > 2 else image
    if tuple(image.shape) == tuple(shape):
        return image
    axes = (-2, -1)
    kspace = bartorch.resize(bartorch.fft(image, axes), tuple(shape))
    return bartorch.ifft(kspace, axes)


def _along_slice(acquisition) -> float:
    """Return an acquisition's position along its slice direction (mm)."""
    position = np.asarray(getattr(acquisition, "position", (0, 0, 0)), float)
    normal = np.asarray(getattr(acquisition, "slice_dir", (0, 0, 1)), float)
    return float(position @ normal)


def virtual_coils_for(virtual_coils: int, acceleration: float) -> int:
    """Return the virtual channels a stream is compressed to at an acceleration per joint solve.

    Parameters
    ----------
    virtual_coils : int
        Channels kept below ``EPI_ACCELERATED_SOLVE``.
    acceleration : float
        In-plane line step times partition step times bands of one imaging
        unit, over all its shots.

    Returns
    -------
    int
        ``EPI_VIRTUAL_COILS_ACCELERATED`` where ``acceleration`` is at least
        ``EPI_ACCELERATED_SOLVE`` and more than ``virtual_coils``,
        ``virtual_coils`` otherwise.
    """
    if acceleration >= EPI_ACCELERATED_SOLVE:
        return max(virtual_coils, EPI_VIRTUAL_COILS_ACCELERATED)
    return virtual_coils


def _fills_acquired_range(sampled: np.ndarray) -> bool:
    """Whether every line between the first and last acquired along each encoded axis was acquired."""
    lines = sampled.any(axis=-1)
    for axis in range(lines.ndim):
        profile = lines.any(axis=tuple(a for a in range(lines.ndim) if a != axis))
        acquired = np.flatnonzero(profile)
        if acquired.size and not profile[acquired[0] : acquired[-1] + 1].all():
            return False
    inside = np.ones(lines.shape, dtype=bool)
    for axis in range(lines.ndim):
        profile = lines.any(axis=tuple(a for a in range(lines.ndim) if a != axis))
        acquired = np.flatnonzero(profile)
        shape = [1] * lines.ndim
        shape[axis] = -1
        window = np.zeros(profile.size, dtype=bool)
        if acquired.size:
            window[acquired[0] : acquired[-1] + 1] = True
        inside = inside & window.reshape(shape)
    return bool(np.array_equal(lines, inside))


def _axes(volume):
    """Return the Fourier axes of ``(coils, z, y, x)`` k-space: ``(y, x)``, and ``z`` where it has more than one point."""
    return (-1, -2, -3) if volume.shape[1] > 1 else (-1, -2)


def coil_combined(kspace, maps):
    """Return the least-squares SENSE image ``sum_c conj(S_c) F^-1 y_c / sum_c |S_c|^2`` of ``(coils, z, y, x)`` k-space.

    The transform is centred and unitary over :func:`_axes`; the coil
    combination is the adjoint of the coil model
    (:class:`bartorch.linop.MultiplySum`). Where no coil is sensitive the
    image is zero.
    """
    import bartorch
    import torch
    from bartorch import linop

    coils = bartorch.ifft(kspace.to(torch.complex64), _axes(kspace), unitary=True)
    maps = maps.to(coils.device, coils.dtype).contiguous()
    model = linop.MultiplySum(maps, (1, *maps.shape[1:]), tuple(maps.shape))
    image = model.H(coils.contiguous())[0]
    weight = (maps.abs() ** 2).sum(dim=0)
    return torch.where(weight > 0, image / weight.clamp_min(1e-12), 0)


def data_residual(kspace, maps, sampled, image, device, motion=None):
    """Return ``|E x - y| / |y|`` of ``image`` ``x`` under the encoding :func:`cg_sense` solves with, ``motion`` included, for the ``sampled`` lines ``y`` of ``kspace``.

    The zero image leaves 1. A solve that leaves at least 1, or a residual
    that is not finite, fits the data no better than no image.
    """
    import torch

    grid = tuple(kspace.shape[2:] if kspace.shape[1] == 1 else kspace.shape[1:])
    pattern = sampled.reshape(grid).to(torch.complex64)
    encoding = sense_encoding(
        maps.reshape(maps.shape[0], *grid), pattern, device, motion
    )
    from bartorch import tools

    on = torch.device(device) if device is not None else kspace.device
    measured = (kspace * sampled).reshape(kspace.shape[0], *grid).to(on)
    predicted = encoding.forward(image.reshape(grid).to(on).to(torch.complex64))
    if not float(torch.linalg.vector_norm(measured)) > 0:
        return math.inf
    return tools.nrmse(measured.contiguous(), predicted.contiguous())


def cg_sense(
    kspace,
    maps,
    sampled,
    iterations,
    device,
    *,
    l2=0.0,
    shots=None,
    motion=None,
    x0=None,
):
    """Return the image ``(z, y, x)`` minimising ``|P F S x - y|^2 + l2 |x|^2``, ``l2`` at least ``CG_MIN_L2``, by conjugate gradients from the image ``x0``, zero where ``None``.

    The encoding is :class:`bartorch.linop.CartesianSense` of ``maps`` over
    the ``sampled`` lines, with ``shots``, the ``(masks, phases)`` of a
    segmented unit, each shot's phase in it
    (:func:`bartorch.tools.shot_encoding`), or with ``motion``, the
    ``(masks, voxel_size, rotations, shifts)`` of a segmented 3D unit, each
    shot's lines read in its rigid pose
    (:func:`bartorch.tools.rigid_encoding`); stopping after ``iterations``
    steps regularizes the solve. The data are scaled as ``pics`` scales them.
    The iteration runs on ``device`` (the host where ``None``), and the image
    is returned on the device of ``kspace``.
    """
    import bartorch
    import torch
    from bartorch import optim, tools

    grid = tuple(kspace.shape[2:] if kspace.shape[1] == 1 else kspace.shape[1:])
    pattern = sampled.reshape(grid).to(torch.complex64)
    measured = kspace * sampled
    encoding = sense_encoding(
        maps.reshape(maps.shape[0], *grid), pattern, device, motion
    )
    if shots is not None:
        encoding = tools.shot_encoding(encoding, *shots)
    on = torch.device(device) if device is not None else measured.device
    shifted = bartorch.fftmod(measured, axes=(-1, -2, -3), inverse=True)
    scaling = optim.data_scaling(
        shifted.reshape(kspace.shape[0], *grid).to(on), A=encoding
    )
    scaling = scaling or 1.0
    data = (measured * (1.0 / scaling)).reshape(kspace.shape[0], *grid)
    start = (
        {}
        if x0 is None
        else {"x0": (x0 * (1.0 / scaling)).reshape(grid).to(on, torch.complex64)}
    )
    solve = optim.CG(lambda_=max(float(l2), CG_MIN_L2), maxiter=int(iterations))
    image = scaling * solve(data.to(on), encoding, **start)
    return image.to(kspace.device).reshape(kspace.shape[1:])


#: Degree of the Legendre polynomials in plane, per partition, that a shot's
#: phase is fitted on (:func:`bartorch.tools.shot_phase_basis`). The fit error turns into frame-
#: to-frame magnitude change: in a 7T simulation of R2 x MB2 in 3 shots, 20
#: frames each with its own shot phase (0.04 to 0.2 rad across the head plus
#: blobs of 0.06 to 0.12 rad), brain tSNR was 73, 88, 93, 95 and 97 at degrees
#: 2, 3, 4, 6 and 8 against 99 with the true phases and 107 without shot
#: phase, single-volume NRMSE unchanged (0.069); degree 6 costs 3.4 s per
#: volume on an A40 against 3.1 s at degree 3 (21 s against 11 s on 4 CPU
#: threads).
SHOT_PHASE_ORDER = 6

#: Most alternations of the shot-phase fit and the joint solve of a segmented
#: unit, and the fraction by which an alternation must lower its data
#: residual for the next to run. In the 7T simulation an imaging unit fitted
#: against its SBRef settles after one; the 6-shot SBRef
#: of an MB2 x R2 x 3-shot scan, fitted against its field pair, came within
#: 0.03 of the reference without shot phase after six, against 0.06 after one.
SHOT_PHASE_ITERATIONS = 8
SHOT_PHASE_TOLERANCE = 0.02

#: Most Gauss-Newton steps of the joint fit of a segmented slab's image and
#: shot poses, the conjugate gradients of each, the fraction of k-space about
#: its centre the fit reads, and the largest displacement of a voxel, in voxels
#: of the fit's grid, by each of two successive steps at which the steps stop
#: (:meth:`EpiRecon._shot_poses`). On a cheap 2 mm slab read at R 2 x 4 in 4
#: shots, the head turning 2 deg and shifting 2 mm inside fixed coils within a
#: frame, noise-free, the fit on all of k-space read 0.97 of the turns and 0.99
#: of the shifts with fitted maps (1.00 with the simulated maps), on its central
#: half 0.92 and 0.97: the edges of k-space carry the turn.
SHOT_MOTION_STEPS = 30
SHOT_MOTION_ITERATIONS = 40
SHOT_MOTION_CENTRE = 1.0
SHOT_MOTION_TOLERANCE = 0.02
#: Fewest points along an axis the central ``SHOT_MOTION_CENTRE`` of k-space
#: keeps for the joint pose fit to run on it; a thinner slab is fitted on all
#: of its k-space. On a noise-free 8 x 32 x 32 slab of two still shots, the
#: central half (4 partitions) fitted a turn of 1.6 deg, all of it 0.003 deg.
SHOT_MOTION_CENTRE_POINTS = 8
#: Gauss-Newton steps of each shot-phase fit, and their Levenberg damping, a
#: fraction of the mean curvature.
SHOT_PHASE_STEPS = 2
SHOT_PHASE_DAMPING = 1e-3

#: Phase basis functions carried through the forward and adjoint model at
#: once while a shot's Gauss-Newton curvature is built. Each holds the coils
#: times the volume, so the peak memory of the fit grows with it.
SHOT_PHASE_TERMS_AT_ONCE = 28

#: Conjugate-gradient steps of each joint solve of a segmented unit with its
#: shot phases, the last of which is its image.
SHOT_PHASE_CG_ITERATIONS = 30

#: Conjugate-gradient steps of each coil's image with the shot phases removed
#: (:func:`shot_corrected`), which a segmented SBRef's maps are
#: fitted to.
SHOT_PHASE_COIL_STEPS = 20

#: Fraction of the peak magnitude of a segmented unit's solve as one above
#: which a template is matched to it (:func:`matched_template`).
SHOT_PHASE_TEMPLATE_SUPPORT = 0.15

#: Data residual of a segmented unit solved as one, relative to its k-space,
#: below which its shots agree and no shot phase is fitted.
SHOT_PHASE_FLOOR = 1e-3


def shot_masks(buffer, shape):
    """Return the ``(shots, z, y)`` lines each segment of a unit placed; ``None`` where fewer than two segments placed any.

    A line's segment is its acquisition's ``segment`` counter (``SEG``), and
    the shots are in increasing segment order, so the first is the reference
    every other shot's phase is fitted against. ``shape`` is the unit's
    ``(z, y, x)``; a unit without a partition axis is one partition.
    """
    import torch

    headers = getattr(buffer, "headers", None) or []
    if not headers or not hasattr(buffer, "axes"):
        return None
    axes = tuple(buffer.axes[1:-1])
    lines = {}
    for header in headers:
        where = dict(zip(axes, buffer.position(header), strict=True))
        segment = int(acquisition_label(header, "segment", 0) or 0)
        lines.setdefault(segment, []).append(
            (where.get("partition", 0), where.get("phase_encode", 0))
        )
    if len(lines) < 2:
        return None
    masks = np.zeros((len(lines), *shape[:2]), dtype=bool)
    for index, segment in enumerate(sorted(lines)):
        for partition, line in lines[segment]:
            masks[index, partition, line] = True
    return torch.from_numpy(masks)


def shot_corrected(kspace, masks, phases, iterations=SHOT_PHASE_COIL_STEPS):
    """Return ``(coils, z, y, x)`` k-space with the phase of each shot removed, coil by coil.

    Each coil's image ``u`` minimises ``sum_s |M_s F(c_s u) - y_s|^2`` over
    the shots' lines ``masks`` and unit-magnitude ``phases`` ``c_s``, by
    ``iterations`` conjugate-gradient steps from the coil image as read; the
    k-space returned is that of ``u``.
    """
    import torch
    from bartorch import linop, optim

    shape = tuple(kspace.shape)
    axes = (-1, -2, -3) if shape[1] > 1 else (-1, -2)
    transform = linop.FFT(shape, axes)
    shots = [
        linop.Diagonal(mask.to(kspace.dtype)[None, ..., None].contiguous(), shape)
        @ transform
        @ linop.Diagonal(phase[None].to(kspace.dtype).contiguous(), shape)
        for mask, phase in zip(masks, phases, strict=True)
    ]
    data = torch.stack([kspace * mask.to(kspace.dtype)[..., None] for mask in masks])
    images = transform.H(kspace.contiguous())
    solved = optim.CG(maxiter=int(iterations))(
        data.contiguous(), linop.stack(shots), x0=images
    )
    return transform(solved.reshape(shape).contiguous()).reshape(shape)


def matched_template(template, image):
    """Return ``template`` times the complex factor that matches it to ``image`` in the least-squares sense.

    The factor is fitted over the voxels where ``|image|`` exceeds
    ``SHOT_PHASE_TEMPLATE_SUPPORT`` of its peak. The first shot's phase is
    held at zero in the fit, so a global gain and phase between a template
    (another unit's image, such as the field pair's forward planes) and the
    unit would otherwise be carried into the later shots' phases.
    """
    support = image.abs() > SHOT_PHASE_TEMPLATE_SUPPORT * image.abs().max()
    t, m = template[support], image[support]
    power = (t.conj() @ t).real
    if not power > 0:
        return template
    return (t.conj() @ m) / power * template


def fit_shot_phases(kspace, maps, masks, image, phases, basis):
    """Return the ``(shots, z, y, x)`` phases (rad) each shot adds to ``image``, relative to the first shot's.

    :func:`bartorch.tools.estimate_shot_phases` with ``SHOT_PHASE_STEPS``
    Gauss-Newton steps, ``SHOT_PHASE_DAMPING`` and
    ``SHOT_PHASE_TERMS_AT_ONCE``; ``basis`` is
    :func:`bartorch.tools.shot_phase_basis`.
    """
    from bartorch import tools

    return tools.estimate_shot_phases(
        kspace,
        maps,
        masks,
        image,
        phases,
        basis,
        steps=SHOT_PHASE_STEPS,
        damping=SHOT_PHASE_DAMPING,
        terms_at_once=SHOT_PHASE_TERMS_AT_ONCE,
    )


def susceptibility_field(image, reverse, voxel_size, device=None, **jacobian):
    """Return the displacement field of ``image`` against its phase-encode-reversed ``reverse``.

    A slice is ``(phase encode, readout)`` and a volume ``(partition, phase
    encode, readout)``, with ``voxel_size`` in mm along the same axes. The
    field is PyHySCO's (:func:`bartorch.tools.correct_susceptibility`), in mm
    on the cell edges of the phase encode, in the axes of ``image``: one row
    (a volume: one phase-encode line) longer. A volume is corrected as one,
    its phase encode first, at the smoothness weight
    ``SLAB_FIELD_SMOOTHNESS``, and a slice in its plane, at
    ``SLICE_FIELD_SMOOTHNESS``. The estimate runs on ``device``, the CPU
    where it is ``None``. ``jacobian`` (:func:`jacobian_options`) weights
    the intensity term of the fit. The field is estimated from zero, without
    bartorch's uniform pre-alignment (``prealign=False``): the profiles it
    cross-correlates are drawn by fat displaced each way and by what wraps
    across the field of view, and on a 7T pair with fat its whole-voxel roll
    put a constant of about 90 Hz into the field.

    Raises
    ------
    ImportError
        If PyHySCO is not installed.
    """
    import torch
    from bartorch import tools

    image = np.asarray(image, dtype=np.float64)
    reverse = np.asarray(reverse, dtype=np.float64)
    scale = np.sum(image) / max(np.sum(reverse), 1e-30)
    if image.ndim == 2:
        smoothness = {"alpha": SLICE_FIELD_SMOOTHNESS}
        up, down, voxel = image, reverse, tuple(voxel_size)
    else:
        smoothness = {"alpha": SLAB_FIELD_SMOOTHNESS}
        # (partition, phase, readout) to (phase, readout, partition), the
        # outer partitions repeated so the smoothness penalty does not pull
        # the field of the end partitions towards zero.
        edges = ((FIELD_EDGE_PARTITIONS,) * 2, (0, 0), (0, 0))
        up = np.pad(image, edges, mode="edge").transpose(1, 2, 0)
        down = np.pad(reverse, edges, mode="edge").transpose(1, 2, 0)
        voxel = (voxel_size[1], voxel_size[2], voxel_size[0])
    corrected = tools.correct_susceptibility(
        torch.from_numpy(np.ascontiguousarray(up)),
        torch.from_numpy(np.ascontiguousarray(down * scale)),
        voxel_size=voxel,
        phase_encoding_axis=0,
        device=device,
        prealign=False,
        **smoothness,
        **jacobian,
    )
    field = corrected.field_map.detach().cpu().numpy()
    if image.ndim == 2:
        return field
    inner = slice(FIELD_EDGE_PARTITIONS, field.shape[2] - FIELD_EDGE_PARTITIONS)
    return field[:, :, inner].transpose(2, 0, 1)


#: Partitions repeated beyond each end of a volume whose field is estimated.
FIELD_EDGE_PARTITIONS = 2

#: PyHySCO smoothness weight of a volume's field, on the intensity scale of
#: :func:`bartorch.tools.correct_susceptibility`. In a noisy 7T simulation of
#: a 2 mm stack (R 2 to 4, partial Fourier 6/8), the unwarped scan is closest
#: to a fully sampled gradient echo in the same field near this weight, with
#: a gradient-echo or a spin-echo pair. Much looser the field takes up the
#: ventricles and the noise of the pair, and its steps draw dark lines in the
#: corrected image; much stiffer it recovers less of the displacement near
#: the sinuses. R 2 alone, with twice R 4's displacement, prefers a third of it.
SLAB_FIELD_SMOOTHNESS = 3000.0

#: PyHySCO smoothness weight of a slice's field, on the same scale. A slice
#: has no neighbours to constrain its field, and at PyHySCO's own weight the
#: field of a 3T spin-echo pair takes up the anatomy of the pair's images. In
#: a noisy 7T simulation of a 3-shot R 2 slice, a weight of 3000 leaves detail
#: along the phase encode in the field that the unwarping draws as bands
#: across the image; at this weight the bands are gone and the unwarped slice
#: is closer to a gradient echo in every case tried.
SLICE_FIELD_SMOOTHNESS = 10000.0


def undistorted(image, field, voxel_size, **jacobian):
    """Return ``image`` corrected for susceptibility distortion by its slice's displacement ``field``.

    ``field`` is :func:`susceptibility_field`'s, of the first image of the
    slice: the image is sampled at the displaced position along its phase
    encode and its intensity modulated by the field's derivative
    (:func:`bartorch.tools.apply_susceptibility`), weighted by ``jacobian``
    (:func:`jacobian_options`) as the field was fitted.
    """
    import torch
    from bartorch import tools

    image = np.asarray(image, dtype=np.float64)
    corrected = tools.apply_susceptibility(
        torch.from_numpy(np.ascontiguousarray(image)),
        torch.from_numpy(np.ascontiguousarray(field)),
        voxel_size=tuple(voxel_size),
        phase_encoding_axis=image.ndim - 2,
        **jacobian,
    )
    return np.clip(corrected.cpu().numpy(), 0.0, None)


def _pair_echo_time(header) -> float | None:
    """Return the echo time (s) of the scan's train, which its gradient-echo field pair shares, ``None`` where the header states none.

    The ``TrainEchoTime`` user parameter, else the first
    ``sequenceParameters.TE`` (ms).
    """
    if header is None:
        return None
    try:
        train = float(user_parameter(header, "TrainEchoTime", 0.0))
    except (TypeError, ValueError):
        train = 0.0
    if train > 0.0:
        return train
    echo_times = getattr(getattr(header, "sequenceParameters", None), "TE", None) or ()
    try:
        first = float(echo_times[0])
    except (IndexError, TypeError, ValueError):
        return None
    return 1e-3 * first if first > 0.0 else None


def jacobian_options(weight, t2star, echo_time):
    """Return the keywords that weight the Jacobian of :func:`bartorch.tools.correct_susceptibility` and :func:`bartorch.tools.apply_susceptibility`.

    ``weight`` given: that kappa. Else ``t2star`` and ``echo_time`` (s),
    bartorch deriving kappa = 1 - TE / T2* and clipping it.
    Empty, the full Jacobian, where neither is known: no ``t2star``, or no
    echo time (a spin-echo scan's pair is passed none, its refocused echo
    not weighted by T2*).
    """
    if weight is not None:
        return {"jacobian_weight": float(weight)}
    if t2star is None or echo_time is None:
        return {}
    return {"echo_time": float(echo_time), "t2star": float(t2star)}


#: ``SET`` of the forward and of the reversed volume of a field pair.
FIELD_PAIR_SETS = (2, 3)

#: Exam key of the last field pair's :class:`PlaneField`.
SUSCEPTIBILITY_FIELD = "susceptibility_field"

#: ``SET`` of the SBRef.
SBREF_SET = 4

#: ``SET`` of the volumes read with the phase encode reversed: the FLEET
#: calibration's second polarity, the field pair's and the reference's. They
#: are distorted the other way, and no forward image is their template.
REVERSED_SETS = (1, FIELD_PAIR_SETS[1], SBREF_SET + 1)

#: ``SET`` of the single-band references of each polarity.
SBREF_SETS = (SBREF_SET, SBREF_SET + 1)

#: The package PyHySCO installs, which the susceptibility correction imports.
PYHYSCO_PACKAGE = "EPI_MRI"

PLUGIN = EpiRecon()
