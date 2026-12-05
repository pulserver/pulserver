"""The Fourier engine: a phantom's tissue simulated as event streams, its images encoded along the trajectory."""

from __future__ import annotations

__all__ = ["FourierPlayer", "simulate"]

import dataclasses
import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .._devices import simulation_device
from ._girf import Girf
from ._motion import RigidMotion
from ._noise import ReceiveNoise
from ._physiology import PhysiologicalField
from ._timeline import Timeline
from ._tissue import Tissue

#: Dephasing across a voxel, in cycles, beyond which the net moment between two
#: events shifts the configuration states by one order. Half a cycle is the edge
#: of the k-space a voxel grid encodes, which a phase-encode prewinder reaches.
SHIFT_CYCLES = 0.5

#: Relative margin by which a dephasing exceeds :data:`SHIFT_CYCLES` to shift
#: the states: a moment to the edge of k-space, summed in floating point from
#: the moments before it, lands on either side of the threshold by rounding.
_SHIFT_MARGIN = 1e-6

#: Relative residual to which the signals of the tissue's classes are spanned
#: by a temporal basis across the readouts, and their decay and precession by
#: a basis across each readout's samples.
TOLERANCE = 1e-2

#: Most terms of either basis.
MAX_TERMS = 32

_log = logging.getLogger("pulserver.virtual")

#: Phase, in rad, an off-resonance accrues between neighbouring bins of the
#: field over the longest time from an excitation to an echo.
_PHASE_PER_BIN = 0.3

#: Bins of the field over the shortest interval between pulses with no shift
#: in it, across which a balanced sequence's response repeats.
_BINS_PER_PERIOD = 32

#: Narrowest and widest bins of the field, in Hz.
_FINEST_BIN, _COARSEST_BIN = 0.5, 16.0

#: Width of a bin of the transmit field, relative to its nominal amplitude.
_B1_BIN = 0.05

#: The flip angles across a pulse's band, relative to the one on resonance,
#: entries are grouped at: halving below a tenth, as a side lobe turns, and in
#: steps of a twentieth above.
_LEVELS = np.concatenate(
    [[0.0], 2.0 ** -np.arange(7, 3, -1), np.arange(0.1, 2.0001, 0.05)]
)

#: Share of the excited entries' density beyond which a group of their
#: flip angles is simulated as a train of its own; the entries of rarer groups
#: join the nearest of those that the same selectors turn.
_RARE = 1e-3

#: Gradients pulses may play under beyond which they select by frequency
#: alone: between them, pulses whose bands cover the object, as a ZTE scan's
#: are.
_GRADIENTS = 16

# The step a subject's pose is held to where it moves what a pulse selects,
# as a fraction of the thinnest slab or slice the scan selects or resolves along
# its selection axis, and the radius at which a turn moves a point by that step.
# A pose held to it is off by half a step at most: 1/16 of the slice, against a
# selection profile whose edge spans a good part of the slice. A finer step
# gives every excitation of a moving subject a selector of its own and splits
# the entries at the slices' edges into groups of their own, which costs the
# Bloch simulation many times its at-rest groups.
_POSE_FRACTION = 1.0 / 8.0
_POSE_RADIUS = 0.1

# Steps a subject's pose is held to where it places the points the receive
# coils see, in rad and m: a turn moves a point 0.1 m from the isocentre by the
# shift, 0.25 mm. A pose held to them is off by half a step at most along each
# component, over which the sensitivities of a head array of loops close about
# the head change by under one percent (rms over the head) with every
# component off at once. The readouts held to one pose are received through
# one set of sensitivities, each set a transform of the images of its own.
_COIL_TURN, _COIL_SHIFT = 2.5e-3, 2.5e-4

#: Widest steps, in Hz, of the frequencies the basis across a readout is
#: tabulated at and fitted to; and the cycles neighbouring frequencies part by
#: over the longest time the basis spans, from which the steps narrow.
_TABLE_STEP, _SVD_STEP = 0.5, 4.0
_TABLED_TURN, _FITTED_TURN = 0.015, 0.25

#: Most terms of the basis across a readout.
_READOUT_TERMS = 512

#: Largest spacing, in m, of the points the receive sensitivities are
#: evaluated at, between which they are interpolated.
_COIL_SPACING = 4e-3

#: How far past the widest k a station's grid reaches, and the fewest points
#: along each of its axes.
_OVERSAMPLING, _FEWEST_POINTS = 1.25, 16

#: Bytes of signals and of image batches held on the device at once.
_BUDGET = 1 << 28

#: Samples a span of the scan holds at least, unless it ends the scan.
_SPAN_SAMPLES = 1 << 18

#: Most samples acquired at once, ahead of the span asked for: a batch costs
#: one transform of the images whatever its samples, so batches grow from a
#: span to this as the scan plays.
_AHEAD_SAMPLES = 1 << 21

#: Entries whose weights the terms the images are of are fitted to.
_MIXED_SAMPLE = 1 << 16

#: Groups times atoms whose signals a temporal basis is fitted to where the
#: signals of all of them do not fit in :data:`_BUDGET`; the rest are
#: projected onto it.
_SKETCH = 4096

#: Singular value, relative to the largest, below which a row of the union
#: of two orthonormal bases adds no direction.
_INDEPENDENT = 1e-3

#: Deviation from the periodic state, relative to the equilibrium
#: magnetization, below which one period of a stream stands for every later
#: one: relaxation contracts the deviation by at least ``exp(-t / T1)``.
_SETTLED = 1e-3

#: Resolution, in rad, of the phase increments two periods of a stream are
#: compared by: a sequence file keeps a phase to about 1e-5.
_PHASE_STEP = 2.0 * math.pi / 2**16

#: Resolution, in s/m², of the b-values readouts share a temporal column at.
_B_STEP = 1e3

#: Values a period is tried at, from those the stream's middle TR recurs at.
_PERIODS = 64

#: The most classes of groups a station plays separate streams for.
_CLASSES = 6

#: What a cut of a class's stream costs, relative to the trains times events
#: of the stream played uncut: the parts after it run on the complex
#: kernel, which carries a state, and the state is copied to its children.
_CUT_COST = 1.0 / 16.0

# The cache's RF uses.
_EXCITATION = 1
_REFOCUSING = 2


class FourierPlayer:
    """The blocks the cache beside a sequence file plays, acquired of a phantom's tissue by the Fourier engine.

    A pulse turns an entry through its flip angle on resonance times the
    magnitude of the transmit field the entry sees, with the pulse's profile at
    the field the entry sees during it, about its axis turned as a pulse phase
    of minus the transmit field's phase turns it. A pulse under a gradient that changes along one axis, as a
    spectral-spatial pulse, has its profile across the field and the position
    along that axis, simulated over those the entries span. Between events, the
    net gradient moment across a voxel shifts the configuration states by one
    order where it dephases by more than :data:`SHIFT_CYCLES` cycles along the
    axes the tissue spans; its part that changes from one repetition to the
    next counts where the intervals between two pulses do not cancel it, and
    anything less is taken as balanced.

    Entries a pulse turns alike form a group, and the groups an excitation
    turns form a station. A station's signals are simulated by blochsim's
    extended phase graphs, in parts that each play a train per pattern of the
    groups' levels so far and continue from the states the part before kept,
    over each class of tissue, bin of
    the field and bin of the transmit field the entries interpolate between,
    and spanned by a temporal basis at each readout's echo, the sample nearest
    the centre of k-space. Across a readout, each entry decays with its T2 from
    the echo, dephases with its T2' over the time the magnetization has gone
    unrefocused, and precesses at its frequency from the echo; a basis of the
    samples' times spans this. The station's readouts encode one image per pair
    of terms, on a grid along the logical axes the trajectory encodes, at the
    resolution its widest k reaches, over the entries it excites, each entry a
    cube of uniform magnetization. Each image times each coil's sensitivity is
    transformed to the samples by bartorch's NUFFT.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the sequence's chain, beside its cache.
    tissue : Tissue
        The phantom's tissue.
    cache_ext : str, default='.pseg'
        The extension of the cache beside each file.
    rotation : np.ndarray, default=None
        ``(3, 3)`` rotation of the prescription from logical to physical axes;
        the identity by default.
    centre : np.ndarray, default=None
        ``(3,)`` the prescription's centre along the physical axes, in m; the
        isocentre by default. Pulse and receiver phases are taken in the frame
        of this centre.
    device : torch.device | str, default=None
        Where the simulation runs; by default a CUDA device where torch sees
        one and blochsim and bartorch can both run on it, the CPU otherwise.
        A CUDA device they cannot run on raises :class:`RuntimeError` naming
        the package to install.
    tolerance : float, default=TOLERANCE
        Relative residual to which the temporal and readout bases span the
        signals; :data:`TOLERANCE` by default.
    motion : RigidMotion, default=None
        How the subject moves: at each pulse's centre it places the slab the
        pulse selects in the subject, and at each readout's echo it moves the
        encoding and the points the receive coils see. The coils stay fixed in
        the physical frame: each readout is received with the sensitivities
        at the places its pose, held to :data:`_COIL_TURN` and
        :data:`_COIL_SHIFT`, moves the subject's points to. Relaxation and the
        transmit field follow the subject.
    girf : Girf, default=None
        The impulse response the gradients play through.
    noise : ReceiveNoise, default=None
        Receive noise added to every readout; none by default.
    physiology : PhysiologicalField, default=None
        Field offset common to the object, taken at each readout's excitation;
        none by default.
    keep : bool, default=False
        Keep the phantom's entries after the images are formed, so that
        :meth:`reimage` can form them under another transmit phase.
    pose_step : float, default=None
        Shift, in m, the pose that places each pulse's slab is held to; a turn
        is held to the step that moves a point at :data:`_POSE_RADIUS` by as
        much. By default :data:`_POSE_FRACTION` of the thinnest slab the
        excitations select or voxel the readouts resolve along its axis.

    Attributes
    ----------
    played
        The playout's blocks, as :func:`pulserver.ir.playout` records them.
    """

    def __init__(
        self,
        seq_path: Path | str,
        tissue: Tissue,
        cache_ext: str = ".pseg",
        *,
        rotation: np.ndarray | None = None,
        centre: np.ndarray | None = None,
        device: torch.device | str | None = None,
        tolerance: float = TOLERANCE,
        motion: RigidMotion | None = None,
        girf: Girf | None = None,
        noise: ReceiveNoise | None = None,
        physiology: PhysiologicalField | None = None,
        keep: bool = False,
        pose_step: float | None = None,
    ) -> None:
        self.device = simulation_device(device)
        self._timeline = timeline = Timeline(
            seq_path, cache_ext, rotation=rotation, device=self.device, girf=girf
        )
        self.played = timeline.played
        self._phases = _framed(timeline, centre)
        self._tolerance = tolerance
        self._coils = tissue.coils
        self._noise = noise
        pulses = timeline.pulses
        self._physiology = (
            None if physiology is None else _physiological(timeline, physiology)
        )
        events = _events(timeline)
        everything = _Entries.of(tissue, self.device)
        voxel = _voxel(timeline, everything, tissue.spacing)
        _warn_if_coarse(tissue, timeline.readouts.reach.max(axis=0, initial=0.0))
        spanned = _spanned(everything, tissue.axes, timeline.rotation, voxel)
        winds = np.linalg.norm((timeline.readouts.winding @ spanned) * voxel, axis=1)
        timeline.read_free_induction(np.flatnonzero(~_dephases(winds)))
        shifted = _shifted(timeline, events, voxel, spanned)
        self._receive = tissue.receive
        self._poses = self._receiving = None
        steps = None
        if motion is not None:
            steps = _pose_steps(timeline, pose_step)
            echoes = _echo_poses(timeline, motion)
            self._poses = _poses(timeline, echoes, self.device)
            if tissue.receive(np.zeros((1, 3))) is not None:
                self._receiving = _coil_poses(*echoes)
        at_rest = _Selection.of(pulses)
        station_of_pulse, _ = _selectors(pulses, at_rest)
        selection = at_rest if motion is None else _Selection.of(pulses, motion, steps)
        selector_of, selectors = _selectors(pulses, selection)
        excitations = np.unique(selector_of[pulses.use == _EXCITATION])
        self._entries, groups, group_of = _grouped(
            everything, selectors, pulses, selection, excitations
        )
        groups, group_of = _merged(groups, group_of, self._entries.density)
        del everything
        self._groups = groups.cpu().numpy()
        self._group_of = group_of
        self._stations, self._station_of = _stations(timeline, station_of_pulse)
        self._columns = {
            station: np.unique(selector_of[station_of_pulse == station])
            for station in self._stations
        }
        step = _field_step(timeline, events, shifted)
        self._atoms = _Atoms(self._entries, step)
        self._b = _b_values(timeline, self._entries, tolerance)
        self._bases = [
            self._temporal(station, events, shifted, selector_of)
            for station in self._stations
        ]
        self._readout = _ReadoutBasis(
            timeline, self._entries, tolerance, from_excitation=step is None
        )
        self._grids = [
            None if basis is None else self._image(basis, tissue, timeline.rotation)
            for basis in self._bases
        ]
        if not keep:
            del self._entries, self._atoms, self._group_of
        self._ends = self._span_ends()
        self._batch = _SPAN_SAMPLES
        self._acquired_ahead: tuple[int, int, np.ndarray] | None = None

    def reimage(self, tissue: Tissue) -> None:
        """Acquire from now on the same phantom with the transmit phase of ``tissue``.

        Only the phase of the transmit field may differ from the phantom the
        player was built for: its magnitude sets the flip angles the temporal
        bases hold, its phase only weighs each entry's image. The temporal and
        readout bases are kept; the images are formed anew. Needs a player
        built with ``keep=True``.
        """
        if not hasattr(self, "_entries"):
            raise RuntimeError("reimage needs a FourierPlayer built with keep=True")
        if tissue.transmit is not None:
            transmit = torch.as_tensor(
                np.asarray(tissue.transmit), dtype=torch.complex64, device=self.device
            )[self._entries.origin]
            if self._entries.transmit is not None and not torch.allclose(
                transmit.abs(), self._entries.transmit.abs(), rtol=1e-4, atol=1e-6
            ):
                raise ValueError("reimage takes a transmit field of the same magnitude")
            self._entries = dataclasses.replace(self._entries, transmit=transmit)
        self._grids = [
            None
            if basis is None
            else self._image(basis, tissue, self._timeline.rotation)
            for basis in self._bases
        ]
        self._acquired_ahead = None
        self._batch = _SPAN_SAMPLES

    @property
    def blocks(self) -> int:
        """Blocks in the scan."""
        return int(self.played["duration_us"].size)

    def boundary(self, block: int) -> int:
        """Return the first block from ``block`` on at which a span of the scan may end."""
        at = int(np.searchsorted(self._ends, block))
        return int(self._ends[min(at, self._ends.size - 1)])

    def readouts(self, first: int, last: int) -> Iterator[np.ndarray]:
        """Yield each readout of the blocks from ``first`` to before ``last``: ``(coils, samples)`` complex64, demodulated."""
        timeline = self._timeline
        start, stop = (
            int(at) for at in np.searchsorted(timeline.readouts.block, [first, last])
        )
        if stop <= start:
            return
        held = self._acquired_ahead
        if held is None or start < held[0] or stop > held[1]:
            ahead = self._ahead(start, stop)
            held = self._acquired_ahead = (start, ahead, self._acquired(start, ahead))
        begin, _, samples = held
        firsts = timeline.readouts.first - timeline.readouts.first[begin]
        for at in range(start, stop):
            readout = samples[:, firsts[at] : firsts[at + 1]]
            if self._physiology is not None:
                offset_hz, start_s, dwell_s = (row[at] for row in self._physiology)
                since = start_s + dwell_s * (np.arange(readout.shape[1]) + 0.5)
                readout = readout * np.exp(-2j * np.pi * offset_hz * since).astype(
                    np.complex64
                )
            if self._noise is not None:
                readout = readout + self._noise(at, readout.shape[1])
            yield readout

    def _ahead(self, start: int, stop: int) -> int:
        """Return the readout before which a batch from ``start`` acquires.

        Past ``stop``, to the batch's samples, which double from one batch to
        the next up to :data:`_AHEAD_SAMPLES`.
        """
        firsts = self._timeline.readouts.first
        reach = int(np.searchsorted(firsts, firsts[start] + self._batch, side="right"))
        self._batch = min(2 * self._batch, _AHEAD_SAMPLES)
        return max(stop, min(reach - 1, firsts.size - 1))

    def _temporal(self, station: int, events, shifted, selector_of) -> _Basis | None:
        """Return the basis spanning the signals of a station's groups and atoms at its readouts' echoes; None where it excites no entry."""
        from blochsim.sequence import TissueProperties

        readouts = np.flatnonzero(self._station_of == station)
        members = np.flatnonzero(
            (self._groups[:, self._columns[station]] > 0).any(axis=1)
        )
        member_t = torch.as_tensor(members, device=self.device)
        local = torch.nonzero(torch.isin(self._group_of, member_t)).reshape(-1)
        if not local.numel():
            return None
        atoms = torch.unique(self._atoms.index[local])
        held = self._atoms
        settle_us = min(
            1e6 * float(held.t1[atoms].max()) * math.log(1.0 / _SETTLED),
            float(self._timeline.starts_us[-1]),
        )
        # Each class of groups plays only the pulses of the selectors that
        # turn one of its groups: a pulse no group of a class sees leaves its
        # states as the interval it sits in does, so the stream without it
        # holds the same signals. The fat inversions of other slices, which
        # every station's fat sees, then stay out of its water's stream.
        rows = self._groups[members] > 0
        pulses_per = np.bincount(selector_of, minlength=self._groups.shape[1]).astype(
            np.float64
        )
        classes = []
        # Each class plays only the atoms its own entries hold: the fat's
        # groups none of the water's atoms, and the other way round.
        member_at = torch.searchsorted(member_t, self._group_of[local])
        atom_at = torch.searchsorted(atoms, held.index[local])
        whole = _stream(
            self._timeline,
            events,
            shifted,
            selector_of,
            rows.any(axis=0),
            readouts,
            self._phases,
        )
        for index, acting in _acting_classes(rows, pulses_per):
            in_class = torch.zeros(members.size, dtype=torch.bool, device=self.device)
            in_class[torch.as_tensor(index, device=self.device)] = True
            used = torch.zeros(atoms.numel(), dtype=torch.bool, device=self.device)
            used[atom_at[in_class[member_at]]] = True
            stream = _thinned(
                whole,
                (whole.kind != 1) | acting[np.maximum(whole.selector, 0)],
            )
            stream, column = _periodic(stream, settle_us)
            played = int(np.count_nonzero(stream.kind == 2))
            weigh, column = self._weighting(readouts, column, held)
            parted = _Parts.of(
                stream,
                self._groups[members[index]],
                self.device,
                self._timeline.pulses.waveforms,
            )
            _log.debug(
                "station %d: %d groups play %s trains over %s events",
                station,
                index.size,
                [part.trains for part in parted.parts],
                [len(part.description.events) for part in parted.parts],
            )
            classes.append(
                (
                    torch.as_tensor(index, device=self.device),
                    column,
                    played,
                    weigh,
                    parted,
                    _across(
                        [part.description for part in parted.parts],
                        held.b1[atoms],
                    ),
                    used,
                )
            )
        # Readouts that record the same played signal in every class share a column.
        combos, column = np.unique(
            np.stack([c[1] for c in classes], axis=1), axis=0, return_inverse=True
        )
        column = column.reshape(-1)
        width = combos.shape[0]
        sources = [
            torch.as_tensor(combos[:, at], device=self.device)
            for at in range(len(classes))
        ]
        count = members.size
        widest = max(width, max(c[2] for c in classes))
        # A batch also holds the states its parts carry; whether every atom's
        # signals fit is a question of the signals alone.
        fits = max(1, _BUDGET // max(8 * count * widest, 1))
        step = max(
            1,
            _BUDGET
            // max(8 * count * widest + max(c[4].state_bytes for c in classes), 1),
        )

        def simulated(chosen: torch.Tensor) -> torch.Tensor:
            """Return the signals of the chosen atoms, ``(groups, atoms, readouts)``."""
            parts = []
            for first in range(0, chosen.numel(), step):
                some = chosen[first : first + step]
                signal = None
                place = torch.searchsorted(atoms, some)
                for (
                    index,
                    _,
                    _,
                    weigh,
                    parted,
                    across,
                    used,
                ), source in zip(classes, sources, strict=True):
                    taken = torch.nonzero(used[place]).reshape(-1)
                    if not taken.numel():
                        continue
                    these = some[taken]
                    part = parted.play(
                        TissueProperties(
                            t1_ms=1e3 * held.t1[these],
                            t2_ms=1e3 * held.t2[these],
                            b0_hz=-held.frequency[these],
                            b1=held.b1[these],
                        ),
                        across,
                        self.device,
                    ).conj()
                    if weigh is not None:
                        part = weigh(part, these)
                    part = part[parted.pattern]
                    if signal is None:
                        signal = torch.zeros(
                            (count, some.numel(), width),
                            dtype=part.dtype,
                            device=self.device,
                        )
                    signal[index[:, None], taken[None, :]] = part[..., source]
                parts.append(signal)
            return torch.cat(parts, dim=1)

        carried = self._carried(local, atoms)
        sketched = max(1, _SKETCH // count)
        if atoms.numel() <= max(sketched, fits):
            signals = simulated(atoms)
            right = self._spanning(signals, carried, width)
            coefficients = signals @ right.mH
        else:
            generator = torch.Generator(device=self.device).manual_seed(0)
            order = (
                torch.multinomial(
                    carried**2, sketched, replacement=False, generator=generator
                )
                if int(torch.count_nonzero(carried)) >= sketched
                else torch.randperm(
                    atoms.numel(), device=self.device, generator=generator
                )[:sketched]
            )
            sample = atoms[order]
            right = self._spanning(simulated(sample), carried[order], width)
            coefficients = torch.empty(
                (count, atoms.numel(), right.shape[0]),
                dtype=torch.complex64,
                device=self.device,
            )
            for first in range(0, atoms.numel(), step):
                chosen = atoms[first : first + step]
                coefficients[:, first : first + step] = simulated(chosen) @ right.mH
        return _Basis(
            readouts=readouts,
            members=member_t,
            local=local,
            atoms=atoms,
            coefficients=coefficients,
            temporal=right,
            column=torch.as_tensor(column, device=self.device),
        )

    def _weighting(self, readouts: np.ndarray, column: np.ndarray, atoms: _Atoms):
        """Return what weighs a station's played signals with each readout's diffusion.

        Also returns the columns it writes. The weighting is None, and the
        columns are ``column``, where nothing diffuses.

        Each readout's signal is the played one's, times exp(-b D) at its own
        b-value: readouts that share a played signal and a b-value, to
        :data:`_B_STEP`, share a column.
        """
        if self._b is None:
            return None, column
        steps = np.round(self._b[readouts] / _B_STEP)
        pairs, column = np.unique(
            np.column_stack([column, steps]), axis=0, return_inverse=True
        )
        source = torch.as_tensor(pairs[:, 0].astype(np.int64), device=self.device)
        b = torch.as_tensor(
            _B_STEP * pairs[:, 1], dtype=torch.float32, device=self.device
        )

        def weigh(signal: torch.Tensor, some: torch.Tensor) -> torch.Tensor:
            decay = torch.exp(-atoms.diffusion[some][:, None] * b[None, :])
            return signal[..., source] * decay.to(signal.dtype)

        return weigh, column.reshape(-1)

    def _carried(self, local: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
        """Return the root of the summed squared magnetization each of ``atoms`` carries over the entries at ``local``.

        A basis spanning the atoms' signals weighted by it spans the images
        to the tolerance, however few entries a tissue class holds and
        however many classes share the rest.
        """
        density = self._entries.density[local].abs()[:, None]
        share = (self._atoms.weight[local] * density).reshape(-1) ** 2
        position = torch.searchsorted(atoms, self._atoms.index[local].reshape(-1))
        carried = torch.zeros(atoms.numel(), dtype=share.dtype, device=self.device)
        carried.index_add_(0, position, share)
        return carried.sqrt().to(torch.float32)

    def _spanning(
        self, signals: torch.Tensor, carried: torch.Tensor, width: int
    ) -> torch.Tensor:
        """Return orthonormal rows spanning the atoms' signals to the tolerance, both as each atom alone and as weighted by the magnetization it carries, ``(terms, width)``."""
        _, alone = _leading(signals.reshape(-1, width), self._tolerance)
        _, weighted = _leading(
            (signals * carried[None, :, None]).reshape(-1, width), self._tolerance
        )
        _, sigma, rows = torch.linalg.svd(
            torch.cat([alone, weighted]), full_matrices=False
        )
        kept = int(torch.count_nonzero(sigma > _INDEPENDENT * sigma[0]))
        return rows[: max(1, min(kept, MAX_TERMS))]

    def _image(self, basis: _Basis, tissue: Tissue, rotation: np.ndarray) -> _Grid:
        """Return the images a station's readouts encode.

        Each entry weighs every pair of a temporal and a readout term; the
        fewest combinations of those pairs spanning the weights of a sample of
        the entries, to :data:`TOLERANCE`, are the terms the images are of.
        Each entry is a cube of uniform magnetization: an image is the inverse
        transform of the entries' spectrum times the cube's, at the grid's
        frequencies. Entries sharing a position share one point of the
        transform.
        """
        import bartorch
        from bartorch import linop

        timeline = self._timeline
        turn = torch.as_tensor(rotation, dtype=torch.float32, device=self.device)
        logical = self._entries.positions[basis.local] @ turn
        reach = timeline.readouts.reach[basis.readouts].max(axis=0)
        edges = tissue.axes @ rotation
        grid = _Grid.of_lattice(logical, tissue.spacing, reach, edges) or _Grid.around(
            logical, tissue.spacing, reach
        )
        cells, shared = torch.unique(grid.cells(logical), dim=0, return_inverse=True)
        del logical
        count = basis.local.numel()
        generator = torch.Generator(device=self.device).manual_seed(0)
        sample = torch.randperm(count, device=self.device, generator=generator)
        _, mix = _leading(
            self._coefficients(basis, sample[:_MIXED_SAMPLE]), self._tolerance
        )
        grid.mix = mix
        terms = mix.shape[0]
        weights = torch.zeros(
            (cells.shape[0], terms), dtype=torch.complex64, device=self.device
        )
        chunk = max(1, _BUDGET // (8 * 8 * mix.shape[1]))
        for first in range(0, count, chunk):
            part = slice(first, first + chunk)
            weights.index_add_(
                0, shared[part], self._coefficients(basis, part) @ mix.mH
            )
        del shared
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if grid.lattice is not None:
            place = cells.round().long() + torch.as_tensor(
                grid.size // 2, device=self.device
            )
            strides = torch.as_tensor(
                np.concatenate([[1], np.cumprod(grid.size[:-1])]), device=self.device
            )
            images = torch.zeros(
                (terms, grid.points), dtype=torch.complex64, device=self.device
            )
            images[:, (place * strides).sum(dim=1)] = weights.T
            grid.images = images.reshape(terms, *grid.shape)
            grid.sensitivities = grid.coils(tissue.receive, rotation, self.device)
            return grid
        cube = grid.cube(edges, tissue.spacing, self.device)
        images = torch.empty(
            (terms, *grid.shape), dtype=torch.complex64, device=self.device
        )
        batch = max(1, min(terms, _BUDGET // (8 * grid.points)))
        spread = linop.NUFFT(-cells[None], (batch, *grid.shape), toeplitz=False)
        dims = tuple(range(1, 1 + len(grid.shape)))
        for first in range(0, terms, batch):
            last = min(first + batch, terms)
            held = torch.zeros(
                (batch, 1, cells.shape[0]), dtype=torch.complex64, device=self.device
            )
            held[: last - first, 0] = weights[:, first:last].T
            spectrum = spread.H(held)[: last - first]
            images[first:last] = bartorch.fft(
                spectrum * cube, dims, inverse=True, unitary=True
            ).reshape(spectrum.shape)
        grid.images = images
        grid.sensitivities = grid.coils(tissue.receive, rotation, self.device)
        return grid

    def _coefficients(self, basis: _Basis, part: slice | torch.Tensor) -> torch.Tensor:
        """Return the weight in each pair of terms of the entries of a station at ``part`` of them, ``(entries, rank * terms)``."""
        local = basis.local[part]
        rows = torch.searchsorted(basis.members, self._group_of[local])
        columns = torch.searchsorted(basis.atoms, self._atoms.index[local])
        gathered = basis.coefficients[rows[:, None], columns]
        temporal = (gathered * self._atoms.weight[local][..., None]).sum(1)
        across = self._readout.coefficients(local)
        entries = self._entries
        scale = entries.density[local].to(torch.complex64)
        if entries.transmit is not None:
            scale = scale * torch.exp(1j * torch.angle(entries.transmit[local]))
        mixed = temporal[:, :, None] * across[:, None, :]
        return mixed.reshape(local.numel(), -1) * scale[:, None]

    def _acquired(self, first: int, last: int) -> np.ndarray:
        """Return the samples of the readouts from ``first`` to before ``last``, ``(coils, samples)``."""
        timeline, device = self._timeline, self.device
        times, k, receiver = timeline._kspace(first, last)
        firsts = timeline.readouts.first
        readout = np.repeat(np.arange(first, last), np.diff(firsts[first : last + 1]))
        echo_phase = torch.as_tensor(timeline.readouts.receiver[readout], device=device)
        out = torch.zeros(
            (self._coils, times.numel()), dtype=torch.complex64, device=device
        )
        stations = self._station_of[readout]
        for index, station in enumerate(self._stations):
            every = np.flatnonzero(stations == station)
            if not every.size:
                continue
            grid, basis = self._grids[index], self._bases[index]
            if grid is None:
                continue
            # The signal weights hold a row per pair of temporal and readout
            # terms and the transforms a row per coil and image term, for
            # every sample: the samples are taken in batches that fit the budget.
            rows = max(
                basis.temporal.shape[0] * self._readout.terms,
                grid.images.shape[0] * grid.sensitivities.shape[0],
            )
            step = max(1, _BUDGET // (8 * rows))
            for held, coarse in self._received(grid, readout, every):
                for begin in range(0, held.size, step):
                    self._acquire_station(
                        out,
                        held[begin : begin + step],
                        readout,
                        grid,
                        basis,
                        coarse,
                        firsts,
                        first,
                        k,
                        receiver,
                        echo_phase,
                    )
        return out.cpu().numpy()

    def _received(
        self, grid: _Grid, readout: np.ndarray, every: np.ndarray
    ) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
        """Yield the samples ``every`` of a station by the pose they are received in, with the coils' sensitivities in it on the grid's coarse points.

        The coils stay in the physical frame while the subject moves; the
        grid lies in the subject's frame, where they are found at the places
        the pose moves its points to. Without motion, or with coils of
        uniform sensitivity, every sample is received through the
        sensitivities at rest.
        """
        if self._receiving is None:
            yield every, grid.sensitivities
            return
        held, turns, shifts = self._receiving
        poses = held[readout[every]]
        for pose in np.unique(poses):
            yield (
                every[poses == pose],
                grid.coils(
                    self._receive,
                    self._timeline.rotation,
                    self.device,
                    (turns[pose], shifts[pose]),
                ),
            )

    def _acquire_station(
        self,
        out,
        chosen,
        readout,
        grid,
        basis,
        coarse,
        firsts,
        first,
        k,
        receiver,
        echo_phase,
    ) -> None:
        """Add to ``out`` the samples ``chosen`` of one station, received with the coils' sensitivities ``coarse``, ``(coils, samples)``."""
        device = self.device
        where = torch.as_tensor(chosen, device=device)
        position = np.searchsorted(basis.readouts, readout[chosen])
        temporal = basis.temporal[
            :, basis.column[torch.as_tensor(position, device=device)]
        ]
        within = firsts[first] + chosen - firsts[readout[chosen]]
        across = self._readout.basis(readout[chosen], within)
        weights = grid.mix @ (temporal[:, None, :] * across[None, :, :]).reshape(
            -1, chosen.size
        )
        at = k[where]
        phase = receiver[where] - echo_phase[where]
        if self._poses is not None:
            turns, shifts = self._poses
            moved = torch.as_tensor(readout[chosen], device=device)
            phase = phase - 2.0 * math.pi * (at * shifts[moved]).sum(dim=1)
            at = torch.einsum("nij,nj->ni", turns[moved], at)
        centre = torch.as_tensor(grid.centre, dtype=at.dtype, device=device)
        phase = phase - 2.0 * math.pi * (at * centre).sum(dim=1)
        factor = (
            math.sqrt(grid.points) * grid.spectrum(at) * torch.exp(1j * phase)
        ).to(torch.complex64)
        traj = grid.trajectory(at).to(torch.float32)[None]
        terms = grid.images.shape[0]
        coils = coarse.shape[0]
        # A transform holds coils times image terms on the grid: whole coils
        # of every term where they fit in the budget, else one coil's terms
        # a batch at a time.
        fitting = max(1, _BUDGET // (8 * grid.points))
        per_coil = max(1, min(coils, fitting // terms))
        per_term = terms if fitting >= terms else fitting
        transforms = {}
        for c0 in range(0, coils, per_coil):
            c1 = min(c0 + per_coil, coils)
            sensitivity = grid.sensitivity(coarse, c0, c1)[:, None]
            summed = 0
            for t0 in range(0, terms, per_term):
                t1 = min(t0 + per_term, terms)
                if (per_coil, per_term) not in transforms:
                    transforms[per_coil, per_term] = _transform(
                        traj, (per_coil * per_term, *grid.shape)
                    )
                held = torch.zeros(
                    (per_coil, per_term, *grid.shape),
                    dtype=torch.complex64,
                    device=device,
                )
                held[: c1 - c0, : t1 - t0] = sensitivity * grid.images[None, t0:t1]
                transformed = transforms[per_coil, per_term](
                    held.reshape(-1, *grid.shape)
                ).reshape(per_coil, per_term, -1)[: c1 - c0, : t1 - t0]
                summed = summed + torch.einsum(
                    "ctn,tn->cn", transformed, weights[t0:t1]
                )
            out[c0:c1, where] = summed * factor

    def _span_ends(self) -> np.ndarray:
        """Return the blocks at which spans may end: after at least :data:`_SPAN_SAMPLES` samples, and the scan's end."""
        played = self.played
        acquired = np.where(played["adc"] != 0, played["adc_samples"], 0)
        total = np.cumsum(acquired.astype(np.int64))
        marks = np.arange(_SPAN_SAMPLES, int(total[-1]) + 1, _SPAN_SAMPLES)
        ends = np.searchsorted(total, marks) + 1
        return np.unique(np.concatenate([ends[ends < self.blocks], [self.blocks]]))


def _transform(traj: torch.Tensor, image_shape: tuple[int, ...]):
    """Return the NUFFT of images ``image_shape`` at ``traj`` ``(1, samples, axes)``, as a callable.

    bartorch transforms a trajectory whose kz is zero everywhere in 2D. A 3D
    image's transform on its kz = 0 plane is the 2D transform of its sum along
    z, scaled by one over the square root of the z points, which this returns
    for such a trajectory.
    """
    from bartorch import linop

    if len(image_shape) < 4 or traj.shape[-1] < 3 or bool(torch.any(traj[..., 2] != 0)):
        return linop.NUFFT(traj, image_shape, toeplitz=False)
    depth = image_shape[-3]
    flat = linop.NUFFT(
        traj[..., :2], (image_shape[0], *image_shape[-2:]), toeplitz=False
    )
    return lambda images: flat(images.sum(dim=-3) / math.sqrt(depth))


def simulate(
    seq_path: Path | str,
    tissue: Tissue,
    cache_ext: str = ".pseg",
    *,
    rotation: np.ndarray | None = None,
    centre: np.ndarray | None = None,
    device: torch.device | str | None = None,
    motion: RigidMotion | None = None,
    girf: Girf | None = None,
    noise: ReceiveNoise | None = None,
    physiology: PhysiologicalField | None = None,
    pose_step: float | None = None,
) -> list[np.ndarray]:
    """Return every readout the cache beside a sequence file acquires of a phantom's tissue.

    One ``(coils, samples)`` complex64 array per readout, in play order,
    demodulated, as :class:`FourierPlayer` acquires them with the same
    arguments.
    """
    player = FourierPlayer(
        seq_path,
        tissue,
        cache_ext,
        rotation=rotation,
        centre=centre,
        device=device,
        motion=motion,
        girf=girf,
        noise=noise,
        physiology=physiology,
        pose_step=pose_step,
    )
    return list(player.readouts(0, player.blocks))


def _physiological(
    timeline: Timeline, field: PhysiologicalField
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each readout's offset (Hz) at its excitation, its first sample's start from that excitation (s) and its dwell (s).

    A readout before the first excitation takes no offset.
    """
    readouts, pulses, played = timeline.readouts, timeline.pulses, timeline.played
    excitations = pulses.time_us[pulses.use == _EXCITATION]
    block = readouts.block
    start_us = timeline.starts_us[block] + played["adc_delay_us"][block]
    dwell_s = 1e-9 * played["adc_dwell_ns"][block].astype(np.float64)
    last = np.searchsorted(excitations, start_us, side="right") - 1
    excited = last >= 0
    fired_us = np.where(excited, excitations[np.clip(last, 0, None)], start_us)
    offset_hz = np.where(excited, field(1e-6 * fired_us), 0.0)
    return offset_hz, 1e-6 * (start_us - fired_us), dwell_s


def _echo_poses(
    timeline: Timeline, motion: RigidMotion
) -> tuple[np.ndarray, np.ndarray]:
    """Return the subject's pose at each readout's echo: ``R`` ``(n, 3, 3)`` and ``s`` ``(n, 3)`` in m, along the physical axes."""
    turns = np.empty((len(timeline.readouts), 3, 3))
    shifts = np.empty((len(timeline.readouts), 3))
    for at, echo_us in enumerate(timeline.readouts.echo_us):
        turns[at], shifts[at] = motion.transform(1e-6 * float(echo_us))
    return turns, shifts


def _coil_poses(
    turns: np.ndarray, shifts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return which pose each readout is received in, and those poses.

    Each readout's pose at its echo, ``turns`` ``(n, 3, 3)`` and ``shifts``
    ``(n, 3)`` physical, is held to whole steps of :data:`_COIL_TURN` along
    its rotation vector and of :data:`_COIL_SHIFT` along its shift; readouts
    held to the same steps share a pose. The poses are ``R`` ``(m, 3, 3)`` and
    ``s`` ``(m, 3)`` in m, physical.
    """
    from scipy.spatial.transform import Rotation

    if not len(turns):
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3, 3)), np.zeros((0, 3))
    steps = np.column_stack(
        [Rotation.from_matrix(turns).as_rotvec() / _COIL_TURN, shifts / _COIL_SHIFT]
    )
    held, of = np.unique(np.round(steps).astype(np.int64), axis=0, return_inverse=True)
    return (
        of.reshape(-1),
        Rotation.from_rotvec(_COIL_TURN * held[:, :3]).as_matrix().reshape(-1, 3, 3),
        _COIL_SHIFT * held[:, 3:].astype(np.float64),
    )


def _poses(
    timeline: Timeline, echoes: tuple[np.ndarray, np.ndarray], device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return what the subject's pose at each readout's echo, ``echoes`` as :func:`_echo_poses` gives them, does to its k-space locations, and widen the reach of each to cover them.

    A subject at ``R p + s`` acquires at k what the subject at rest acquires
    at ``R^T k``, times exp(-2 pi i k . s): per readout, ``R^T`` along the
    logical axes, ``(n, 3, 3)``, and ``s`` along them, ``(n, 3)`` in m.

    A slice its readout's k does not resolve, less than a cycle across it,
    takes no part of ``s`` along the slice: the spins it holds lie at its
    position whatever tissue :class:`_Selection` places there, so
    through-slice motion takes no encoding phase.
    """
    rotation = timeline.rotation
    readouts = timeline.readouts
    across = _selections(timeline)
    turns = np.empty((len(readouts), 3, 3))
    shifts = np.empty((len(readouts), 3))
    for at, echo_us in enumerate(readouts.echo_us):
        turn, shift = echoes[0][at], echoes[1][at]
        turns[at] = rotation.T @ turn.T @ rotation
        shifts[at] = rotation.T @ shift
        slab = across(float(echo_us))
        if slab is not None:
            direction, width = slab
            if float(readouts.reach[at] @ np.abs(direction)) * width < 1.0:
                shifts[at] -= (shifts[at] @ direction) * direction
    readouts.reach[:] = np.einsum("nij,nj->ni", np.abs(turns), readouts.reach)
    return (
        torch.as_tensor(turns, device=device),
        torch.as_tensor(shifts, device=device),
    )


def _selections(timeline: Timeline):
    """Return a lookup of the slab the last excitation at or before a time, in µs, selects.

    The slab is the logical unit axis the excitation selects along and its
    full width at half maximum, in m; None before the first excitation or
    where it selects none.
    """
    pulses = timeline.pulses
    excitations = np.flatnonzero(pulses.use == _EXCITATION)
    slabs = _slabs(timeline)
    times = pulses.time_us[excitations]

    def across(time_us: float):
        last = int(np.searchsorted(times, time_us, side="right")) - 1
        return slabs[last] if last >= 0 else None

    return across


def _slabs(timeline: Timeline, bands: bool = False) -> list:
    """Return the slab each excitation selects, in play order: its logical unit axis and full width at half maximum in m, or None.

    With ``bands``, the width is that of the narrowest band of the profile
    above half maximum, a single slice of a multiband pulse, rather than the
    span of all of them.
    """
    pulses, rotation = timeline.pulses, timeline.rotation
    excitations = np.flatnonzero(pulses.use == _EXCITATION)
    slabs = []
    for at in excitations:
        if pulses.trace[at] >= 0:
            axis = pulses.direction[at]
            width = pulses.traces[pulses.trace[at]].width
        else:
            gradient = pulses.gradient[at]
            strength = float(np.linalg.norm(gradient))
            if strength == 0.0:
                slabs.append(None)
                continue
            axis = gradient / strength
            detuning, ratio = pulses.profiles[pulses.profile[at]]
            above = np.flatnonzero(ratio >= 0.5)
            if not above.size:
                width = 0.0
            elif bands:
                runs = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
                width = (
                    min(float(detuning[r[-1]] - detuning[r[0]]) for r in runs)
                    / strength
                )
            else:
                width = float(detuning[above[-1]] - detuning[above[0]]) / strength
        slabs.append(None if not np.isfinite(width) else (rotation.T @ axis, width))
    return slabs


def _b_values(
    timeline: Timeline, entries: _Entries, tolerance: float
) -> np.ndarray | None:
    """Return each readout's b-value, in s/m²; None where nothing diffuses or no readout's weighting reaches ``tolerance``."""
    if entries.diffusion is None or not entries.diffusion.numel():
        return None
    b = timeline.readout_b_values()
    if float(b.max(initial=0.0)) * float(entries.diffusion.max()) < tolerance:
        return None
    return b


@dataclass(frozen=True, eq=False)
class _Entries:
    """A phantom's entries on the device: positions in m, frequencies in Hz, densities, relaxation times in s and transmit fields."""

    positions: torch.Tensor
    frequency: torch.Tensor
    density: torch.Tensor
    t1: torch.Tensor
    t2: torch.Tensor
    t2_prime: torch.Tensor
    transmit: torch.Tensor | None
    diffusion: torch.Tensor | None = None
    origin: torch.Tensor | None = None

    @classmethod
    def of(cls, tissue: Tissue, device: torch.device) -> _Entries:
        def put(values, dtype=torch.float32):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

        return cls(
            positions=put(tissue.positions),
            frequency=put(tissue.frequency),
            density=put(tissue.density),
            t1=put(tissue.t1),
            t2=put(tissue.t2),
            t2_prime=put(tissue.t2_prime),
            transmit=None
            if tissue.transmit is None
            else put(tissue.transmit, torch.complex64),
            diffusion=None if tissue.diffusion is None else put(tissue.diffusion),
            origin=torch.arange(len(tissue.density), device=device),
        )

    def subset(self, index: torch.Tensor) -> _Entries:
        return _Entries(
            positions=self.positions[index],
            frequency=self.frequency[index],
            density=self.density[index],
            t1=self.t1[index],
            t2=self.t2[index],
            t2_prime=self.t2_prime[index],
            transmit=None if self.transmit is None else self.transmit[index],
            diffusion=None if self.diffusion is None else self.diffusion[index],
            origin=None if self.origin is None else self.origin[index],
        )


@dataclass(frozen=True, eq=False)
class _Basis:
    """A station's readouts, groups, entries and atoms, and the temporal basis spanning their signals.

    Attributes
    ----------
    readouts
        The readouts it acquires.
    members
        Its groups, among all of them.
    local
        Its entries, among the excited ones.
    atoms
        Its atoms, among all of them.
    coefficients
        ``(groups, atoms, rank)`` each group's atoms' coefficients.
    temporal
        ``(rank, played)`` the basis, at the readouts the station's stream
        plays.
    column
        ``(readouts,)`` per readout, the played one whose signal it records.
    """

    readouts: np.ndarray
    members: torch.Tensor
    local: torch.Tensor
    atoms: torch.Tensor
    coefficients: torch.Tensor
    temporal: torch.Tensor
    column: torch.Tensor


@dataclass
class _Part:
    """A part of a class's stream, played once per pattern of its groups' levels over the selectors it and the parts before it play.

    Attributes
    ----------
    description, packed
        The part as blochsim plays it, a train per pattern, timed from the
        end of the part before.
    trains
        Its patterns.
    outputs
        Its readouts.
    parents
        ``(trains,)`` per pattern, the one of the part before whose state
        it continues; None for the first part.
    rows
        ``(patterns,)`` per pattern of the last part, its own among this
        part's.
    """

    description: object
    packed: object
    trains: int
    outputs: int
    parents: torch.Tensor | None
    rows: torch.Tensor


@dataclass
class _Parts:
    """A class's stream as the parts it plays in, the first from equilibrium and each later one from the state the one before kept.

    Attributes
    ----------
    parts
        The parts, in play order.
    pattern
        ``(groups,)`` each group's pattern among the last part's.
    nstates
        The orders the stream keeps played whole, which a state carried from
        one part to the next holds.
    """

    parts: list[_Part]
    pattern: torch.Tensor
    nstates: int

    @classmethod
    def of(
        cls,
        stream: _Stream,
        levels: np.ndarray,
        device,
        waveforms: tuple[tuple[np.ndarray, float], ...] = (),
    ) -> _Parts:
        """Return a stream cut where :func:`_cuts` cuts it, for groups at ``levels`` ``(groups, selectors)``."""
        from blochsim.sequence import EpgEngine, pack_description

        cuts = _cuts(stream, levels)
        last = np.unique(cuts[-1][1], return_index=True)[1]
        parts, start, before = [], 0, None
        for stop, pattern in cuts:
            representative = np.unique(pattern, return_index=True)[1]
            description = _description(
                _part(stream, start, stop), levels[representative], device, waveforms
            )
            parts.append(
                _Part(
                    description=description,
                    packed=pack_description(
                        description, repetitions=1, record="all", device=device
                    ),
                    trains=representative.size,
                    outputs=int(np.count_nonzero(stream.kind[start:stop] == 2)),
                    parents=None
                    if before is None
                    else torch.as_tensor(before[representative], device=device),
                    rows=torch.as_tensor(pattern[last], device=device),
                )
            )
            start, before = stop, pattern
        return cls(
            parts=parts,
            pattern=torch.as_tensor(cuts[-1][1], device=device),
            nstates=EpgEngine().default_nstates(*(part.description for part in parts)),
        )

    @property
    def state_bytes(self) -> int:
        """Bytes per atom the states carried between parts take at once: kept, indexed by their parents, laid out for the kernel, and the next kept."""
        if len(self.parts) < 2:
            return 0
        return 4 * 3 * 8 * self.nstates * max(part.trains for part in self.parts)

    def play(self, tissue, across, device) -> torch.Tensor:
        """Return the signals of the last part's patterns at ``tissue``'s atoms, ``(patterns, atoms, readouts)``."""
        from blochsim.sequence import EpgEngine

        atoms = int(tissue.t1_ms.numel())
        state, pieces = None, []
        for part in self.parts:
            carrying = {}
            if len(self.parts) > 1:
                carrying["return_state"] = part is not self.parts[-1]
                if state is None:
                    carrying["nstates"] = self.nstates
                else:
                    carrying["initial_state"] = state[part.parents]
            result = EpgEngine().simulate(
                part.description,
                tissue,
                record="all",
                across_slice=across,
                device=device,
                events=part.packed,
                **carrying,
            )
            state = result.state
            pieces.append(
                result.signal.reshape(part.trains, atoms, part.outputs)[part.rows]
            )
        return torch.cat(pieces, dim=-1)


@dataclass(frozen=True)
class _Events:
    """Pulses and readouts merged in play order: what each is, its index among its kind, its block and time."""

    kind: np.ndarray
    index: np.ndarray
    block: np.ndarray
    time_us: np.ndarray


def _events(timeline: Timeline) -> _Events:
    pulses, readouts = timeline.pulses, timeline.readouts
    kind = np.concatenate(
        [np.ones(pulses.block.size, np.int64), np.full(len(readouts), 2, np.int64)]
    )
    index = np.concatenate([np.arange(pulses.block.size), np.arange(len(readouts))])
    block = np.concatenate([pulses.block, readouts.block])
    time_us = np.concatenate([pulses.time_us, readouts.echo_us])
    order = np.lexsort((kind, time_us))
    return _Events(kind[order], index[order], block[order], time_us[order])


def _warn_if_coarse(tissue: Tissue, reach: np.ndarray) -> bool:
    """Warn, and return True, where a tissue whose field varies is sampled no finer than the voxel the readouts encode.

    Each entry precesses at one frequency, so its field is held over the
    entry's cube: a lattice as coarse as the voxel steps the field from voxel
    to voxel, and where an EPI's phase encode stretches the image the steps
    part into a comb (``BrainWeb.tissue`` at a fraction of a millimetre
    interpolates the field between its voxels).
    """
    frequency = np.asarray(tissue.frequency, dtype=float)
    with np.errstate(divide="ignore"):
        resolution = np.where(reach > 0.0, 0.5 / reach, np.inf)
    finest = float(resolution.min(initial=np.inf))
    if frequency.size < 2 or np.ptp(frequency) == 0.0:
        return False
    if tissue.spacing < finest * (1.0 - 1e-6):
        return False
    _log.warning(
        "the tissue's entries are %.3g mm apart, no finer than the %.3g mm voxel "
        "the readouts encode: its field steps from voxel to voxel, which an EPI "
        "can stretch into a comb along its phase encode; sample the tissue finer",
        1e3 * tissue.spacing,
        1e3 * finest,
    )
    return True


def _voxel(timeline: Timeline, entries: _Entries, spacing: float) -> np.ndarray:
    """Return the voxel along each logical axis, in m.

    The resolution the widest k reaches, the excited slab where k does not
    move, and the tissue's extent where neither bounds it.
    """
    reach = timeline.readouts.reach.max(axis=0, initial=0.0)
    if entries.positions.shape[0]:
        logical = entries.positions @ torch.as_tensor(
            timeline.rotation, dtype=torch.float32, device=entries.positions.device
        )
        voxel = (logical.amax(0) - logical.amin(0)).double().cpu().numpy() + spacing
    else:
        voxel = np.full(3, spacing)
    with np.errstate(divide="ignore"):
        voxel = np.minimum(voxel, np.where(reach > 0.0, 0.5 / reach, np.inf))
    pulses = timeline.pulses
    for at in np.flatnonzero(pulses.use == _EXCITATION):
        if pulses.trace[at] >= 0:
            # The slab a pulse under a changing gradient selects on resonance.
            width = pulses.traces[pulses.trace[at]].width
            logical = np.abs(pulses.direction[at] @ timeline.rotation)
            with np.errstate(divide="ignore", invalid="ignore"):
                voxel = np.minimum(
                    voxel, np.where(logical > 1e-12, width / logical, np.inf)
                )
            continue
        gradient = pulses.gradient[at] @ timeline.rotation
        detuning, ratio = pulses.profiles[pulses.profile[at]]
        half = detuning[ratio >= 0.5]
        width = float(half[-1] - half[0]) if half.size else 0.0
        with np.errstate(divide="ignore"):
            voxel = np.minimum(
                voxel, np.where(gradient != 0.0, width / np.abs(gradient), np.inf)
            )
    return voxel


def _spanned(
    entries: _Entries, axes: np.ndarray, rotation: np.ndarray, voxel: np.ndarray
) -> np.ndarray:
    """Return the projection onto the logical axes the tissue spans within a voxel, ``(3, 3)``.

    An axis is spanned where an entry's cube extends along it, or where the
    entries' positions spread across more than half a voxel along it.
    """
    cube = (np.abs(axes @ rotation) > 1e-6).any(axis=0)
    if entries.positions.shape[0]:
        logical = entries.positions @ torch.as_tensor(
            rotation, dtype=torch.float32, device=entries.positions.device
        )
        spread = (logical.amax(0) - logical.amin(0)).cpu().numpy()
    else:
        spread = np.zeros(3)
    return np.diag((cube | (spread > 0.5 * voxel)).astype(float))


def _dephases(cycles: np.ndarray) -> np.ndarray:
    """Return where a dephasing across a voxel, in cycles, shifts the configuration states."""
    return np.asarray(cycles) > SHIFT_CYCLES * (1.0 + _SHIFT_MARGIN)


def _shifted(
    timeline: Timeline, events: _Events, voxel: np.ndarray, spanned: np.ndarray
) -> np.ndarray:
    """Return, for each interval between consecutive events, by how many orders its moment shifts the configuration states.

    The moment dephases a voxel along the logical axes it spans, ``spanned``
    projecting onto them, and is read in cycles across the voxel. While the
    magnetization precesses freely from an excitation, the states shift by one
    order over the interval to the next pulse where k winds by
    more than :data:`SHIFT_CYCLES` by then, and each readout reads the pathway
    the timeline found it reads: the shifts fall before the readouts of the
    echoes of earlier intervals, as an SSFP-echo readout reads one, and after
    those of the free induction. Around a refocusing
    pulse, and between pulses that excite nothing, an interval's own moment
    counts: split, over the intervals at the same place in the repetitions
    the cache plays (the same pair of block positions of the same segments),
    into the mean and what changes about it, what changes being phase
    encoding where the intervals between consecutive pulses sum it to
    nothing, and counted where they do not, as the turned readout of a
    radial scan is. An interval shifts the states where the median over its
    place dephases by more than :data:`SHIFT_CYCLES`.
    """
    readouts = timeline.readouts
    played = timeline.played
    if events.kind.size < 2:
        return np.zeros(0, dtype=bool)
    since = events.time_us - timeline.starts_us[events.block]
    moment = timeline.moment(events.block, since)
    nets = (np.diff(moment, axis=0) @ spanned) * voxel
    place = np.column_stack(
        [played["segment"][events.block], played["position"][events.block], events.kind]
    )
    _, at = _rows(place)
    _, pair = _rows(np.column_stack([at[:-1], at[1:]]))
    pairs = int(pair.max()) + 1
    mean = np.zeros((pairs, 3))
    np.add.at(mean, pair, nets)
    mean /= np.bincount(pair, minlength=pairs)[:, None]
    changing = nets - mean[pair]
    interval = np.cumsum(events.kind == 1)[:-1]
    summed = np.zeros((int(interval.max()) + 1, 3))
    np.add.at(summed, interval, changing)
    cancelled = ~_dephases(np.linalg.norm(summed, axis=1))
    dephasing = mean[pair] + np.where(cancelled[interval][:, None], 0.0, changing)
    use = np.where(
        events.kind == 1,
        timeline.pulses.use[np.where(events.kind == 1, events.index, 0)],
        0,
    )
    excitation = use == _EXCITATION
    refocusing = use == _REFOCUSING
    every = np.arange(events.kind.size)
    last = np.maximum.accumulate(np.where(excitation, every, -1))
    turned = np.cumsum(refocusing)
    free = (last >= 0) & (turned == turned[np.clip(last, 0, None)])
    free_gap = free[:-1] & ~refocusing[1:]
    following = events.kind[1:]
    reading = free_gap & (following == 2)
    winding = free_gap & (following == 1) & ((events.kind[:-1] == 2) | excitation[:-1])
    wound = ((moment[1:] - moment[np.clip(last[:-1], 0, None)]) @ spanned) * voxel
    dephasing = np.where(winding[:, None], wound, dephasing)
    size = np.linalg.norm(dephasing, axis=1)
    order = np.lexsort((size, pair))
    counts = np.bincount(pair, minlength=pairs)
    firsts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ranked = size[order]
    typical = 0.5 * (ranked[firsts + (counts - 1) // 2] + ranked[firsts + counts // 2])
    shifts = _dephases(typical[pair]).astype(np.int64)
    pathway = np.where(
        events.kind == 2,
        readouts.pathway[np.where(events.kind == 2, events.index, 0)],
        0,
    )
    before = np.where(events.kind[:-1] == 2, pathway[:-1], 0)
    shifts = np.where(reading, np.clip(pathway[1:] - before, 0, None), shifts)
    return np.where(winding, np.clip(shifts - before, 0, None), shifts)


def _energy(values: torch.Tensor) -> torch.Tensor:
    """Return the summed squared magnitude of a tensor, accumulated in double precision."""
    return values.abs().square().sum(dtype=torch.float64)


def _leading(
    values: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fewest leading singular terms of a matrix that span it to a relative residual, as ``(left * sigma, right)``.

    At most :data:`MAX_TERMS`; from a randomized decomposition where the
    matrix is much larger than that.
    """
    if min(values.shape) <= 4 * MAX_TERMS:
        u, s, vh = torch.linalg.svd(values, full_matrices=False)
    else:
        q = min(MAX_TERMS + 8, min(values.shape))
        generator = torch.Generator(device=values.device).manual_seed(0)
        probe = torch.randn(
            (values.shape[1], q),
            dtype=values.dtype,
            device=values.device,
            generator=generator,
        )
        found = torch.linalg.qr(values @ probe).Q
        for _ in range(2):
            found = torch.linalg.qr(values @ (values.mH @ found)).Q
        small, s, vh = torch.linalg.svd(found.mH @ values, full_matrices=False)
        u = found @ small
    total = _energy(values)
    residual = 1.0 - torch.cumsum(s.double() ** 2, 0) / total.clamp_min(1e-300)
    rank = int(torch.count_nonzero(residual > tolerance**2)) + 1
    rank = max(1, min(rank, MAX_TERMS, s.numel()))
    return u[:, :rank] * s[:rank], vh[:rank]


def _range(
    blocks: Callable[[], Iterator[torch.Tensor]], guess: torch.Tensor
) -> torch.Tensor:
    """Return an orthonormal basis of ``guess`` after one power iteration of the columns ``blocks`` yields."""
    found = torch.linalg.qr(guess).Q
    powered = torch.zeros_like(guess)
    for block in blocks():
        powered += block @ (block.mH @ found)
    return torch.linalg.qr(powered).Q


def _span(
    blocks: Callable[[], Iterator[torch.Tensor]],
    rows: int,
    tolerance: float,
    device: torch.device,
) -> torch.Tensor:
    """Return an orthonormal basis of the fewest leading directions spanning the columns ``blocks`` yields, to a relative residual, ``(rows, terms)``.

    A randomized range finder with one power iteration, over column blocks
    generated as it goes, its sketch doubled until the residual is met or it
    reaches :data:`_READOUT_TERMS`.
    """
    sketch = min(64, rows, _READOUT_TERMS)
    generator = torch.Generator(device=device).manual_seed(0)
    while True:
        guess = torch.zeros((rows, sketch), dtype=torch.complex64, device=device)
        total = 0.0
        for block in blocks():
            total += float(_energy(block))
            if sketch < rows:
                guess += block @ torch.randn(
                    (block.shape[1], sketch),
                    dtype=torch.complex64,
                    device=device,
                    generator=generator,
                )
        if sketch >= rows:
            # The sketch spans every row; a QR of a rank-deficient square
            # complex64 sketch returns NaN.
            found = torch.eye(rows, dtype=torch.complex64, device=device)
        else:
            found = _range(blocks, guess)
        gram = torch.zeros((sketch, sketch), dtype=torch.complex64, device=device)
        for block in blocks():
            projected = found.mH @ block
            gram += projected @ projected.mH
        energy, directions = torch.linalg.eigh(gram)
        energy, directions = energy.flip(0).double(), directions.flip(1)
        residual = 1.0 - torch.cumsum(energy, 0) / max(total, 1e-300)
        rank = int(torch.count_nonzero(residual > tolerance**2)) + 1
        if rank < sketch or sketch >= min(rows, _READOUT_TERMS):
            rank = max(1, min(rank, sketch, rows))
            return found @ directions[:, :rank]
        sketch = min(2 * sketch, rows, _READOUT_TERMS)


def _rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct rows of a 2D array, in sorted order of their bytes, and which each row is."""
    values = np.ascontiguousarray(values)
    keys = values.view(np.dtype((np.void, values.dtype.itemsize * values.shape[1])))
    _, first, inverse = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    return values[first], inverse.reshape(-1)


def _selecting(pulses) -> np.ndarray:
    """Return the gradient each pulse selects under, ``(n, 3)``: zero for all where they play under more than :data:`_GRADIENTS`."""
    gradient = np.round(pulses.gradient, 3)
    if _rows(gradient)[0].shape[0] > _GRADIENTS:
        return np.zeros_like(gradient)
    return gradient


def _offsets(pulses) -> np.ndarray:
    """Return the frequency each pulse selects about, in Hz.

    Its own, except where pulses select by frequency alone under gradients
    they do not select under: a pulse prescribed off centre advances its
    frequency by ``g . r0`` to follow its gradient there, which, the gradient
    dropped, would move its band by as much. Their part ``g . r0``, ``r0``
    fitted by least squares with a common offset over them, is taken off, and
    what remains is rounded to a sixteenth of the step of the pulse's profile.
    """
    starts = np.array([profile[0][0] for profile in pulses.profiles])
    offset = pulses.band[:, 0] - starts[pulses.profile]
    dropped = pulses.gradient.any(axis=1) & ~_selecting(pulses).any(axis=1)
    if np.count_nonzero(dropped) < 4:
        return offset
    gradient = pulses.gradient[dropped]
    fitted, *_ = np.linalg.lstsq(
        np.column_stack([gradient, np.ones(len(gradient))]),
        offset[dropped],
        rcond=None,
    )
    steps = np.array(
        [
            (profile[0][1] - profile[0][0]) / 16.0 if profile[0].size > 1 else 1.0
            for profile in pulses.profiles
        ]
    )[pulses.profile[dropped]]
    offset = offset.copy()
    # Plus zero, so that no -0.0 keys a selector of its own.
    offset[dropped] = (
        steps * np.round((offset[dropped] - gradient @ fitted[:3]) / steps) + 0.0
    )
    return offset


@dataclass
class _Selection:
    """What each pulse selects in the frame of the subject at rest.

    ``gradients`` ``(n, 3)`` in Hz/m and ``offsets`` ``(n,)`` in Hz as
    :func:`_selecting` and :func:`_offsets` give them; ``directions``
    ``(n, 3)`` the axis a pulse under a changing gradient selects along, and
    ``along`` ``(n,)`` in m where along it the subject's origin lies.
    """

    gradients: np.ndarray
    offsets: np.ndarray
    directions: np.ndarray
    along: np.ndarray
    tables: dict = field(default_factory=dict)

    @classmethod
    def of(
        cls,
        pulses,
        motion: RigidMotion | None = None,
        steps: tuple[float, float] = (1e-3, 1e-4),
    ) -> _Selection:
        """Return what the pulses select, in a subject that moves as ``motion`` describes at each pulse's centre.

        A subject at ``R p + s`` sees a gradient ``g`` as ``R^T g`` and an
        offset ``g . s``: the slab moves through the subject at rest as the
        subject moves through the slab. Poses in the same whole ``steps``, a
        turn in rad and a shift in m as :func:`_pose_steps` gives them, are
        held in the first of them (:func:`_held_pose`).
        """
        gradients = _selecting(pulses).astype(np.float64)
        offsets = _offsets(pulses).astype(np.float64)
        directions = np.asarray(pulses.direction, dtype=np.float64).copy()
        along = np.zeros(len(offsets))
        if motion is None:
            return cls(gradients, offsets, directions, along)
        selecting = np.flatnonzero(gradients.any(axis=1) | (pulses.trace >= 0))
        held = {}
        for at in selecting:
            turn, shift = _held_pose(
                motion, 1e-6 * float(pulses.time_us[at]), steps, held
            )
            if pulses.trace[at] >= 0:
                along[at] = float(directions[at] @ shift)
                directions[at] = turn.T @ directions[at]
            else:
                offsets[at] -= float(gradients[at] @ shift)
                gradients[at] = turn.T @ gradients[at]
        return cls(gradients, offsets, directions, along)


def _held_pose(
    motion: RigidMotion, t: float, steps: tuple[float, float], held: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pose a subject at ``t`` is held in: the first pose ``held`` records in the same whole steps of ``steps``.

    ``steps`` are a turn in rad along the rotation vector and a shift in m.
    A pose in steps not yet held is recorded in ``held`` and returned as it
    is, so a subject that keeps one pose is held in it exactly.
    """
    from scipy.spatial.transform import Rotation

    turn, shift = motion.transform(t)
    turn = np.asarray(turn, dtype=np.float64)
    shift = np.asarray(shift, dtype=np.float64)
    key = tuple(
        np.round(
            np.concatenate(
                [Rotation.from_matrix(turn).as_rotvec() / steps[0], shift / steps[1]]
            )
        ).astype(np.int64)
    )
    return held.setdefault(key, (turn, shift))


def _pose_steps(timeline: Timeline, step: float | None = None) -> tuple[float, float]:
    """Return the steps a moving subject's pose is held to where it moves what a pulse selects: a turn in rad and a shift in m.

    The shift is ``step``, by default :data:`_POSE_FRACTION` of the thinnest
    of the slices the excitations select, a band of a multiband pulse each,
    and of the voxels the readouts resolve along their axes; the turn moves a point at :data:`_POSE_RADIUS`
    by as much. Without a slab, 0.1 mm.
    """
    if step is None:
        reach = timeline.readouts.reach.max(axis=0, initial=0.0)
        thinnest = math.inf
        for slab in _slabs(timeline, bands=True):
            if slab is None:
                continue
            direction, width = slab
            resolved = float(reach @ np.abs(direction))
            voxel = 0.5 / resolved if resolved * width >= 1.0 else math.inf
            thinnest = min(thinnest, width, voxel)
        step = (
            _POSE_FRACTION * thinnest
            if np.isfinite(thinnest) and thinnest > 0
            else 1e-4
        )
    return float(step) / _POSE_RADIUS, float(step)


def _selectors(
    pulses, selection: _Selection | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return which selector each pulse is, and each selector's first pulse.

    A selector is a gradient, a frequency and a profile, or the trace of a
    pulse under a gradient that changes along one axis and where along it the
    subject lies; the subject at rest by default.
    """
    if selection is None:
        selection = _Selection.of(pulses)
    keys = np.column_stack(
        [
            np.round(selection.gradients, 3),
            np.round(selection.offsets, 3),
            pulses.profile,
            np.round(selection.directions, 6),
            pulses.trace,
            np.round(selection.along, 7),
        ]
    )
    _, selector_of = _rows(keys)
    first = np.full(int(selector_of.max(initial=-1)) + 1, selector_of.size)
    np.minimum.at(first, selector_of, np.arange(selector_of.size))
    return selector_of, first


def _profiles(
    entries: _Entries,
    selectors: np.ndarray,
    pulses,
    selection: _Selection | None = None,
) -> torch.Tensor:
    """Return each entry's flip angle under each selector as a level of :data:`_LEVELS`.

    ``(entries, selectors)``: the nearest level of the angle over the one on
    resonance; zero outside the selector's band.
    """
    held = torch.zeros(
        (entries.positions.shape[0], selectors.size),
        dtype=torch.int8,
        device=entries.positions.device,
    )
    if selection is None:
        selection = _Selection.of(pulses)
    for at, pulse in enumerate(selectors):
        held[:, at] = _profile(entries, pulse, pulses, selection)
    return held


def _grouped(
    entries: _Entries,
    selectors: np.ndarray,
    pulses,
    selection: _Selection,
    excitations: np.ndarray,
) -> tuple[_Entries, torch.Tensor, torch.Tensor]:
    """Return the entries the selectors ``excitations`` turn, the distinct rows of their :func:`_profiles` in ascending order, and each one's row.

    The rows are told apart one selector at a time, so that no table of every
    entry under every selector is held.
    """
    excited = torch.zeros(
        entries.positions.shape[0], dtype=torch.bool, device=entries.positions.device
    )
    for at in excitations:
        excited |= _profile(entries, selectors[at], pulses, selection) > 0
    entries = entries.subset(torch.nonzero(excited).reshape(-1))
    count = entries.positions.shape[0]
    row_of = torch.zeros(count, dtype=torch.int64, device=excited.device)
    for pulse in selectors:
        level = _profile(entries, pulse, pulses, selection).long()
        row_of = torch.unique(row_of * _LEVELS.size + level, return_inverse=True)[1]
    rows = int(row_of.max()) + 1 if count else 0
    first = torch.full((rows,), count, dtype=torch.int64, device=excited.device)
    first.scatter_reduce_(
        0, row_of, torch.arange(count, device=excited.device), reduce="amin"
    )
    return (
        entries,
        _profiles(entries.subset(first), selectors, pulses, selection),
        row_of,
    )


def _profile(
    entries: _Entries, pulse: int, pulses, selection: _Selection
) -> torch.Tensor:
    """Return :func:`_profiles` under the selector whose first pulse is ``pulse``, ``(entries,)``."""
    device = entries.positions.device
    detuning, ratio = pulses.profiles[pulses.profile[pulse]]
    field = entries.frequency - float(selection.offsets[pulse])
    if pulses.trace[pulse] >= 0:
        if not entries.positions.shape[0]:
            return torch.zeros(0, dtype=torch.int8, device=device)
        along = entries.positions @ torch.as_tensor(
            selection.directions[pulse], dtype=torch.float32, device=device
        ) + float(selection.along[pulse])
        axes, table = _traced(entries, pulse, pulses, selection)
        return _level(_interpolated(axes, table, field, along))
    if np.any(selection.gradients[pulse]):
        gradient = torch.as_tensor(
            selection.gradients[pulse], dtype=torch.float32, device=device
        )
        field = field + entries.positions @ gradient
    step = float(detuning[1] - detuning[0]) if detuning.size > 1 else 1.0
    place = (field - float(detuning[0])) / step
    below = torch.floor(place)
    inside = (below >= 0) & (below < detuning.size - 1)
    index = below.clamp(0, max(detuning.size - 2, 0)).long()
    table = torch.as_tensor(ratio, dtype=torch.float32, device=device)
    upper = table[(index + 1).clamp(max=detuning.size - 1)]
    flip = table[index] + (place - below) * (upper - table[index])
    return _level(torch.where(inside, flip, 0.0))


def _traced(entries: _Entries, pulse: int, pulses, selection: _Selection):
    """Return the table of the trace ``pulse`` plays, over the fields and the positions along it of the entries under every pulse that plays it about the same frequency.

    One Bloch simulation serves every place a moving subject takes along the
    pulse's axis.
    """
    trace = int(pulses.trace[pulse])
    offset = float(selection.offsets[pulse])
    key = (trace, round(offset, 3))
    if key not in selection.tables:
        alike = np.flatnonzero(
            (pulses.trace == trace) & (np.round(selection.offsets, 3) == key[1])
        )
        placed = np.unique(
            np.column_stack([selection.directions[alike], selection.along[alike]]),
            axis=0,
        )
        positions = entries.positions.double()
        ends = []
        for row in placed:
            along = positions @ torch.as_tensor(
                row[:3], dtype=torch.float64, device=positions.device
            ) + float(row[3])
            ends += [float(along.min()), float(along.max())]
        frequency = entries.frequency.double() - offset
        axes, table = pulses.traces[trace].table(
            np.array([float(frequency.min()), float(frequency.max())]),
            np.array([min(ends), max(ends)]),
        )
        selection.tables[key] = (
            axes,
            torch.as_tensor(table, dtype=torch.float32, device=positions.device),
        )
    return selection.tables[key]


def _interpolated(
    axes: tuple[np.ndarray, np.ndarray],
    table: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    """Return ``table``, sampled on the uniform grid ``axes``, interpolated bilinearly at ``(first, second)``, clamped to the grid."""
    corners = []
    for grid, values in zip(axes, (first, second), strict=True):
        if grid.size == 1:
            below = torch.zeros_like(values, dtype=torch.int64)
            weight = torch.zeros_like(values)
        else:
            place = (values - float(grid[0])) / float(grid[1] - grid[0])
            below = torch.floor(place).clamp(0, grid.size - 2)
            weight = (place - below).clamp(0.0, 1.0)
            below = below.long()
        corners.append((below, (below + 1).clamp(max=grid.size - 1), weight))
    (f0, f1, wf), (s0, s1, ws) = corners
    return (1.0 - wf) * ((1.0 - ws) * table[f0, s0] + ws * table[f0, s1]) + wf * (
        (1.0 - ws) * table[f1, s0] + ws * table[f1, s1]
    )


def _level(flip: torch.Tensor) -> torch.Tensor:
    """Return the level of :data:`_LEVELS` nearest each flip angle ratio, as ``int8``."""
    levels = torch.as_tensor(_LEVELS, dtype=torch.float32, device=flip.device)
    return torch.searchsorted(levels[1:] + levels[:-1], 2.0 * flip.contiguous()).to(
        torch.int8
    )


def _merged(
    groups: torch.Tensor, group_of: torch.Tensor, density: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the groups that hold all but :data:`_RARE` of the entries' density, and each entry's group among them.

    A rarer group's entries join the kept group nearest in their flip angles
    among those the same selectors turn; where there is none, the first of
    them is kept and the others join it.
    """
    count = groups.shape[0]
    mass = torch.zeros(count, dtype=density.dtype, device=density.device)
    mass.index_add_(0, group_of, density)
    order = torch.argsort(mass, descending=True)
    share = torch.cumsum(mass[order], 0) / mass.sum().clamp_min(1e-30)
    held = (
        int(
            torch.searchsorted(
                share, torch.tensor(1.0 - _RARE, dtype=share.dtype, device=share.device)
            )
        )
        + 1
    )
    kept = np.zeros(count, dtype=bool)
    kept[order[:held].cpu().numpy()] = True
    rows = groups.cpu().numpy()
    flips = torch.as_tensor(_LEVELS[rows], dtype=torch.float32, device=groups.device)
    packed = np.packbits(rows > 0, axis=1)
    _, pattern = np.unique(
        packed.view(np.dtype((np.void, packed.shape[1]))).ravel(), return_inverse=True
    )
    target = np.arange(count)
    rare = np.flatnonzero(~kept)
    for turned in np.unique(pattern[rare]):
        alike = np.flatnonzero(kept & (pattern == turned))
        lone = rare[pattern[rare] == turned]
        if not alike.size:
            kept[lone[0]] = True
            target[lone[1:]] = lone[0]
            continue
        among = flips[torch.as_tensor(alike, device=flips.device)]
        chunk = max(1, _BUDGET // (4 * max(alike.size, 1) * max(rows.shape[1], 1)))
        for first in range(0, lone.size, chunk):
            some = lone[first : first + chunk]
            distance = torch.cdist(
                flips[torch.as_tensor(some, device=flips.device)], among, p=1.0
            )
            target[some] = alike[distance.argmin(dim=1).cpu().numpy()]
    place = np.cumsum(kept) - 1
    renumbered = torch.as_tensor(place[target], device=group_of.device)
    return groups[torch.as_tensor(kept, device=groups.device)], renumbered[group_of]


def _acting_classes(
    rows: np.ndarray, pulses: np.ndarray, most: int | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return classes of a station's groups and the selectors that act on each class, as ``(groups, acting)``.

    ``rows`` ``(groups, selectors)`` marks the selectors that turn each group
    and ``pulses`` ``(selectors,)`` how many pulses each plays. Groups that
    the same selectors turn start in one class; the pair of classes whose
    union costs least more, in groups times the pulses they play, joins until
    at most ``most``, :data:`_CLASSES` by default, remain.
    """
    most = _CLASSES if most is None else most
    patterns, of = np.unique(rows, axis=0, return_inverse=True)
    of = of.reshape(-1)
    sizes = np.bincount(of, minlength=patterns.shape[0]).astype(np.float64)
    patterns = list(patterns)
    members = [np.flatnonzero(of == at) for at in range(len(patterns))]

    def cost(pattern: np.ndarray) -> float:
        return float(pulses[pattern].sum())

    while len(patterns) > most:
        own = np.array([sizes[a] * cost(patterns[a]) for a in range(len(patterns))])
        best, pair = np.inf, (0, 1)
        for a in range(len(patterns)):
            for b in range(a + 1, len(patterns)):
                extra = (
                    (sizes[a] + sizes[b]) * cost(patterns[a] | patterns[b])
                    - own[a]
                    - own[b]
                )
                if extra < best:
                    best, pair = extra, (a, b)
        a, b = pair
        patterns[a] = patterns[a] | patterns[b]
        members[a] = np.concatenate([members[a], members[b]])
        sizes[a] += sizes[b]
        del patterns[b], members[b]
        sizes = np.delete(sizes, b)
    return [(np.sort(m), p) for m, p in zip(members, patterns, strict=True)]


def _stations(
    timeline: Timeline, selector_of: np.ndarray
) -> tuple[list[int], np.ndarray]:
    """Return the selectors whose excitations readouts follow, and each readout's; -1 before the first excitation."""
    pulses = timeline.pulses
    excitations = np.flatnonzero(pulses.use == _EXCITATION)
    last = (
        np.searchsorted(pulses.time_us[excitations], timeline.readouts.echo_us, "right")
        - 1
    )
    station_of = np.where(
        last >= 0, selector_of[excitations][np.clip(last, 0, None)], -1
    )
    return [int(s) for s in np.unique(station_of) if s >= 0], station_of


def _field_step(
    timeline: Timeline, events: _Events, shifted: np.ndarray
) -> float | None:
    """Return the width of a bin of the field the states are simulated in, in Hz; None where every interval between two pulses shifts them.

    Where every such interval shifts the states, the pathways a readout
    reads have all precessed for the time the magnetization has gone
    unrefocused, and the field turns the samples rather than the states.
    """
    pulses, readouts = timeline.pulses, timeline.readouts
    rf = np.flatnonzero(events.kind == 1)
    passed = np.concatenate([[0], np.cumsum(shifted)])
    balanced = passed[rf[1:]] == passed[rf[:-1]]
    if not balanced.any():
        return None
    excitations = pulses.time_us[pulses.use == _EXCITATION]
    step = _COARSEST_BIN
    if excitations.size and len(readouts):
        last = np.searchsorted(excitations, readouts.echo_us, side="right") - 1
        since = 1e-6 * (readouts.echo_us[last >= 0] - excitations[last[last >= 0]])
        if since.size and since.max() > 0.0:
            step = min(step, _PHASE_PER_BIN / (2.0 * math.pi * since.max()))
    periods = 1e-6 * (events.time_us[rf[1:]] - events.time_us[rf[:-1]])[balanced]
    periods = periods[periods > 0.0]
    if periods.size:
        step = min(step, 1.0 / (_BINS_PER_PERIOD * float(periods.min())))
    return float(np.clip(step, _FINEST_BIN, _COARSEST_BIN))


class _Atoms:
    """The classes of tissue, bins of the field and bins of the transmit field the entries interpolate between.

    Attributes
    ----------
    index, weight
        ``(entries, 4)`` the atoms each entry interpolates between, and its
        weights; ``(entries, 2)`` without bins of the field.
    t1, t2, frequency, b1
        Each atom's relaxation times in s, field in Hz and transmit field.
    diffusion
        Each atom's diffusion coefficient in m²/s; None where nothing diffuses.
    """

    def __init__(self, entries: _Entries, step: float | None) -> None:
        columns = [entries.t1, entries.t2, entries.t2_prime]
        if entries.diffusion is not None:
            columns.append(entries.diffusion)
        relaxation = torch.stack(columns, dim=1)
        classes, class_of = torch.unique(relaxation, dim=0, return_inverse=True)
        if step is None:
            lowest, step = 0.0, 1.0
            field_bin = torch.zeros_like(entries.frequency)
            field_weight = torch.zeros_like(entries.frequency)
            ups = (0,)
        else:
            lowest = (
                float(entries.frequency.min()) if entries.frequency.numel() else 0.0
            )
            field = (entries.frequency - lowest) / step
            field_bin = torch.floor(field)
            field_weight = field - field_bin
            ups = (0, 1)
        if entries.transmit is None:
            magnitude = torch.ones_like(entries.frequency)
        else:
            magnitude = entries.transmit.abs()
        weakest = float(magnitude.min()) if magnitude.numel() else 1.0
        strength = (magnitude - weakest) / _B1_BIN
        strength_bin = torch.floor(strength)
        strength_weight = strength - strength_bin
        field_bin, strength_bin = field_bin.long(), strength_bin.long()
        fields = int(field_bin.max()) + 2 if field_bin.numel() else 2
        strengths = int(strength_bin.max()) + 2 if strength_bin.numel() else 2
        keys, weights = [], []
        for up_field in ups:
            for up_strength in (0, 1):
                keys.append(
                    (class_of * fields + field_bin + up_field) * strengths
                    + strength_bin
                    + up_strength
                )
                weights.append(
                    (field_weight if up_field else 1.0 - field_weight)
                    * (strength_weight if up_strength else 1.0 - strength_weight)
                )
        unique, index = torch.unique(torch.stack(keys, dim=1), return_inverse=True)
        self.index = index
        self.weight = torch.stack(weights, dim=1)
        held_class, rest = unique // (fields * strengths), unique % (fields * strengths)
        self.t1 = classes[held_class, 0]
        self.t2 = classes[held_class, 1]
        self.diffusion = None if entries.diffusion is None else classes[held_class, 3]
        self.frequency = lowest + step * (rest // strengths).to(torch.float32)
        self.b1 = weakest + _B1_BIN * (rest % strengths).to(torch.float32)


@dataclass(frozen=True)
class _Stream:
    """A station's events in play order: its pulses and its readouts, and the shifts after each.

    ``selector`` is a pulse's selector and ``flip`` its nominal flip angle in
    rad, -1 and 0 for a readout; ``phase`` is a pulse's phase or a readout's
    receiver phase, in rad; ``orders`` shift the states at ``shift_us``;
    ``readout`` is a readout's index among the timeline's, -1 for a pulse;
    ``definition`` is one plus the swept waveform a pulse plays, 0 for one
    turned as a whole and for a readout.
    """

    kind: np.ndarray
    time_us: np.ndarray
    selector: np.ndarray
    flip: np.ndarray
    use: np.ndarray
    phase: np.ndarray
    orders: np.ndarray
    shift_us: np.ndarray
    readout: np.ndarray
    definition: np.ndarray

    def subset(self, chosen: np.ndarray) -> _Stream:
        return _Stream(
            *(getattr(self, name)[chosen] for name in self.__dataclass_fields__)
        )


def _framed(
    timeline: Timeline, centre: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return each pulse's phase and each readout's receiver phase at its echo, in the frame of the prescription's centre.

    A scanner playing a prescription centred at ``centre`` advances each
    pulse's phase by ``2 pi m . centre``, ``m`` the moment of the gradients
    from the start of the scan, in step with the magnetization there, and its
    receivers with it. The stream of events takes a moment that dephases less
    than a voxel as balanced, which holds at one place; taking off each pulse
    its own ``2 pi m . centre``, and off each readout that of the pulse before
    it, moves that place to the centre, and keeps what each readout encodes
    of it.
    """
    pulses, readouts = timeline.pulses, timeline.readouts
    if centre is None or not np.any(centre) or not pulses.block.size:
        return pulses.phase, readouts.receiver
    moment = timeline.moment(
        pulses.block, pulses.time_us - timeline.starts_us[pulses.block]
    )
    taken = 2.0 * math.pi * (moment @ timeline.rotation.T) @ np.asarray(centre, float)
    before = np.searchsorted(pulses.time_us, readouts.echo_us, side="right") - 1
    return pulses.phase - taken, readouts.receiver - np.where(
        before >= 0, taken[np.maximum(before, 0)], 0.0
    )


def _stream(
    timeline, events, shifted, selector_of, acting, readouts, phases
) -> _Stream:
    """Return the pulses that act on a station's groups, under the selectors ``acting`` marks, and its ``readouts``, up to the last of these.

    Between two of them, the states shift by as many orders as the interval
    between them does where they are consecutive in the scan, and by one
    where any interval of the scan between them shifts them.
    """
    pulses = timeline.pulses
    own = np.zeros(len(timeline.readouts), dtype=bool)
    own[readouts] = True
    pulse = events.kind == 1
    index = events.index
    kept = np.flatnonzero(
        np.where(
            pulse,
            acting[selector_of[np.where(pulse, index, 0)]],
            own[np.where(pulse, 0, index)],
        )
    )
    reading = np.flatnonzero(~pulse[kept])
    if reading.size:
        kept = kept[: reading[-1] + 1]
    passed = np.concatenate([[0], np.cumsum(shifted)])
    following = np.append(kept[1:], events.kind.size - 1)
    orders = passed[following] - passed[kept]
    orders = np.where(following - kept > 1, np.minimum(orders, 1), orders)
    if reading.size:
        orders[-1] = 0
    every = np.arange(shifted.size)
    first_shift = np.minimum.accumulate(
        np.where(shifted > 0, every, shifted.size)[::-1]
    )[::-1]
    gap = (
        first_shift[np.minimum(kept, max(shifted.size - 1, 0))]
        if shifted.size
        else kept
    )
    gap = np.minimum(gap, max(events.kind.size - 2, 0))
    shift_us = np.where(
        orders > 0,
        0.5
        * (
            events.time_us[gap]
            + events.time_us[np.minimum(gap + 1, events.kind.size - 1)]
        ),
        events.time_us[kept],
    )
    is_pulse = pulse[kept]
    at = index[kept]
    rf = np.where(is_pulse, at, 0)
    readout = np.where(is_pulse, -1, at)
    return _Stream(
        kind=events.kind[kept],
        time_us=events.time_us[kept],
        selector=np.where(is_pulse, selector_of[rf], -1),
        flip=np.where(is_pulse, pulses.flip[rf], 0.0),
        use=np.where(is_pulse, pulses.use[rf], 0),
        phase=np.where(
            is_pulse,
            phases[0][rf],
            phases[1][np.maximum(readout, 0)],
        ),
        orders=orders,
        shift_us=shift_us,
        readout=readout,
        definition=np.where(is_pulse, pulses.waveform[rf] + 1, 0),
    )


def _thinned(stream: _Stream, kept: np.ndarray) -> _Stream:
    """Return the events ``kept`` of a stream, each with the shifts of every interval up to the next one kept.

    A dropped pulse is one that turns none of the states the stream carries,
    so the states shift between two kept events by the orders of every
    interval between them, as they do in ``stream``. The shifts are taken at
    the first interval that shifts any.
    """
    at = np.flatnonzero(kept)
    if at.size == stream.kind.size:
        return stream
    passed = np.concatenate([[0], np.cumsum(stream.orders)])
    following = np.append(at[1:], stream.kind.size)
    orders = passed[following] - passed[at]
    shifting = np.flatnonzero(stream.orders > 0)
    first = np.searchsorted(shifting, at)
    first_shift = (
        shifting[np.minimum(first, max(shifting.size - 1, 0))] if shifting.size else at
    )
    shift_us = np.where(orders > 0, stream.shift_us[first_shift], stream.time_us[at])
    thinned = stream.subset(at)
    return dataclasses.replace(thinned, orders=orders, shift_us=shift_us)


def _signatures(stream: _Stream) -> np.ndarray:
    """Return what makes each event of a stream act as another does after the same history, ``(events, 8)``.

    A pulse's phase counts by its increase over the pulse before it, and a
    readout's by its increase over the last pulse's: two periods whose pulses
    and receivers differ by one phase throughout record the same signal.
    """
    count = stream.kind.size
    every = np.arange(count)
    pulse = stream.kind == 1
    last = np.maximum.accumulate(np.where(pulse, every, -1))
    before = np.where(pulse, np.concatenate([[-1], last[:-1]]), last)
    reference = np.where(before >= 0, stream.phase[np.maximum(before, 0)], 0.0)
    turns = 2**16
    increase = (
        np.round(np.mod(stream.phase - reference, 2.0 * math.pi) / _PHASE_STEP).astype(
            np.int64
        )
        % turns
    )
    step_ns = np.round(
        1e3 * np.diff(stream.time_us, append=stream.time_us[-1:])
    ).astype(np.int64)
    shift_ns = np.round(1e3 * (stream.shift_us - stream.time_us)).astype(np.int64)
    return np.stack(
        [
            stream.kind,
            stream.selector,
            np.round(stream.flip * 1e7).astype(np.int64),
            stream.use + 16 * stream.definition,
            increase,
            stream.orders,
            step_ns,
            shift_ns,
        ],
        axis=1,
    ).astype(np.int64)


def _hashed(rows: np.ndarray) -> np.ndarray:
    """Return a 64-bit hash of each row."""
    multipliers = np.array(
        [
            0x9E3779B97F4A7C15,
            0xC2B2AE3D27D4EB4F,
            0x165667B19E3779F9,
            0x27D4EB2F165667C5,
            0xFF51AFD7ED558CCD,
            0xC4CEB9FE1A85EC53,
            0x94D049BB133111EB,
            0xD6E8FEB86659FD93,
        ],
        dtype=np.uint64,
    )[: rows.shape[1]]
    with np.errstate(over="ignore"):
        mixed = (rows.astype(np.uint64) * multipliers).sum(axis=1, dtype=np.uint64)
        mixed ^= mixed >> np.uint64(31)
        mixed *= np.uint64(0xBF58476D1CE4E5B9)
        mixed ^= mixed >> np.uint64(29)
    return mixed


def _periodic(stream: _Stream, settle_us: float) -> tuple[_Stream, np.ndarray]:
    """Return the events of a stream to play and, per readout, the readout among them whose signal it records.

    What the magnetization goes through is the pulses, the increase of each
    one's phase over the one before, the time from each to the next and the
    shifts between them; a readout records it after the pulse before it. The
    longest stretch of pulses that recurs every ``q`` of them plays its first
    periods until ``settle_us`` has passed, its last ``(length mod q)``
    pulses, and none between. A readout after a skipped pulse records what
    the same readout of the last period played records: after each of its
    pulses, that period reads what any period of the stretch reads there,
    which leaves its pulses acting as they do. The events after the stretch
    play on from the last period, their times and phases moved back by what
    the skipped pulses took and turned through. Where no stretch is long
    enough to skip a period, or two periods read after the same pulse
    differently, every event plays.

    Returns
    -------
    _Stream
        The events that play, with ``readout`` -1 for those read only so that
        a skipped readout has one to record.
    numpy.ndarray
        ``(readouts,)`` per readout of the stream, its index among the played
        ones.
    """
    count = stream.kind.size
    reading = stream.kind == 2
    everything = stream, np.arange(int(reading.sum()))
    pulses = np.flatnonzero(stream.kind == 1)
    if pulses.size < 4:
        return everything

    rows = _signatures(stream)
    acting = rows[pulses].copy()
    acting[:, 5] = np.add.reduceat(stream.orders, pulses)
    following = np.append(stream.time_us[pulses[1:]], stream.time_us[-1])
    acting[:, 6] = np.round(1e3 * (following - stream.time_us[pulses])).astype(np.int64)
    acting[:, 7] = 0
    signature = _hashed(acting)
    middle = pulses.size // 2
    periods = np.unique(np.abs(np.flatnonzero(signature == signature[middle]) - middle))
    best = (0, 0, 0)
    for q in periods[periods > 0][:_PERIODS]:
        q = int(q)
        match = np.concatenate([[False], signature[q:] == signature[:-q], [False]])
        edges = np.flatnonzero(np.diff(match.astype(np.int8)))
        lengths = edges[1::2] - edges[::2]
        longest = int(np.argmax(lengths))
        if int(lengths[longest]) + q > best[0]:
            best = (int(lengths[longest]) + q, int(edges[2 * longest]), q)
        if best[0] >= pulses.size - q:
            break
    length, first, q = best
    if q == 0:
        return everything
    period_us = float(stream.time_us[pulses[first + q]] - stream.time_us[pulses[first]])
    settle = math.ceil(settle_us / max(period_us, 1e-9)) + 1
    whole, rest = divmod(length, q)
    if whole <= settle + 1 or not np.array_equal(
        acting[first : first + length - q], acting[first + q : first + length]
    ):
        return everything
    skip_from, skip_to = first + settle * q, first + length - rest

    # What each pulse reads before the next: each readout's offset, phase
    # increase, shifts and their offset; the same after the same pulse of
    # every period of the stretch, or nothing.
    owner = np.cumsum(stream.kind == 1) - 1
    after = np.arange(count) - np.searchsorted(owner, owner)
    owned = owner[reading]
    reads = rows[reading]
    relative = np.stack(
        [
            np.round(
                1e3
                * (
                    stream.time_us[reading]
                    - stream.time_us[pulses[np.maximum(owned, 0)]]
                )
            ).astype(np.int64),
            reads[:, 4],
            reads[:, 5],
            reads[:, 7],
        ],
        axis=1,
    )
    slots = int(after.max()) + 1
    with np.errstate(over="ignore"):
        powers = np.cumprod(
            np.full(slots, 0x100000001B3, dtype=np.uint64), dtype=np.uint64
        )
        pattern = np.zeros(pulses.size, dtype=np.uint64)
        led = owned >= 0
        np.add.at(
            pattern, owned[led], _hashed(relative[led]) * powers[after[reading][led]]
        )
    line = (np.arange(pulses.size) - first) % q
    rich = np.flatnonzero(pattern != 0)
    rich = rich[(rich >= first) & (rich < first + length)]
    lines, donors = np.unique(line[rich], return_index=True)
    donor_of = np.full(q, -1, dtype=np.int64)
    donor_of[lines] = rich[donors]
    if np.any(pattern[rich] != pattern[donor_of[line[rich]]]):
        return everything

    names = tuple(stream.__dataclass_fields__)
    chunks = [{name: getattr(stream, name)[: pulses[skip_from - q]] for name in names}]
    for at in range(skip_from - q, skip_from):
        own, stop = int(pulses[at]), int(pulses[at + 1])
        donor = int(donor_of[line[at]])
        if pattern[at] != 0 or donor < 0:
            chunks.append({name: getattr(stream, name)[own:stop] for name in names})
            continue
        lead = int(pulses[donor])
        tail = int(pulses[donor + 1]) if donor + 1 < pulses.size else count
        indices = np.concatenate([[own], np.arange(lead + 1, tail)])
        chunk = {name: getattr(stream, name)[indices].copy() for name in names}
        moved = stream.time_us[own] - stream.time_us[lead]
        chunk["orders"][0] = stream.orders[lead]
        chunk["shift_us"][0] = stream.shift_us[lead] + moved
        chunk["time_us"][1:] += moved
        chunk["shift_us"][1:] += moved
        chunk["phase"][1:] += stream.phase[own] - stream.phase[lead]
        chunk["readout"][1:] = -1
        chunks.append(chunk)
    natural = int(pulses[skip_from])
    resume = int(pulses[skip_to]) if skip_to < pulses.size else count
    later = {name: getattr(stream, name)[resume:].copy() for name in names}
    if resume < count:
        moved = stream.time_us[resume] - stream.time_us[natural]
        later["time_us"] -= moved
        later["shift_us"] -= moved
        later["phase"] -= (
            stream.phase[pulses[skip_to - 1]] - stream.phase[pulses[skip_from - 1]]
        )
    chunks.append(later)
    played = _Stream(
        **{name: np.concatenate([c[name] for c in chunks]) for name in names}
    )

    # A readout is keyed by the pulse before it, among the stream's, and its
    # place after that pulse; one after a skipped pulse by the same pulse of
    # the last period played.
    kept = np.concatenate([np.arange(skip_from), np.arange(skip_to, pulses.size)])
    played_owner = np.cumsum(played.kind == 1) - 1
    played_after = np.arange(played.kind.size) - np.searchsorted(
        played_owner, played_owner
    )
    read = played.kind == 2
    led = played_owner[read] >= 0
    played_keys = (
        np.where(led, kept[np.maximum(played_owner[read], 0)] + 1, 0) * slots
        + played_after[read]
    )
    source = np.where(
        (owned >= skip_from) & (owned < skip_to),
        skip_from - q + (owned - first) % q,
        owned,
    )
    wanted = (source + 1) * slots + after[reading]
    column = np.searchsorted(played_keys, wanted)
    found = column < played_keys.size
    if not found.all() or np.any(played_keys[column] != wanted):
        return everything
    return played, column


def _part(stream: _Stream, start: int, stop: int) -> _Stream:
    """Return the events ``start:stop`` of a stream, timed from the last event blochsim plays before them: the event before, or the last shift after it."""
    part = stream.subset(np.arange(start, stop))
    if start == 0:
        return part
    before = start - 1
    origin = (
        stream.shift_us[before] if stream.orders[before] > 0 else stream.time_us[before]
    )
    return dataclasses.replace(
        part, time_us=part.time_us - origin, shift_us=part.shift_us - origin
    )


def _cuts(stream: _Stream, levels: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Return where a class's stream is cut into the parts it plays in and, per part, the pattern each group plays.

    ``levels`` ``(groups, selectors)`` are the groups' levels. Groups whose
    levels agree under every selector a part and those before it play
    record the same signals there, so a part plays a train per pattern of
    those levels, each continued from the state its pattern of the part
    before kept. A cut falls where a selector first plays; the cuts are the
    ones that least play trains times events, with each cut charged
    :data:`_CUT_COST` of the stream played uncut.

    Returns
    -------
    list of (int, numpy.ndarray)
        Per part, the event it ends before, and ``(groups,)`` each group's
        pattern among the part's.
    """
    pulses = np.flatnonzero(stream.kind == 1)
    selectors = stream.selector[pulses]
    first = np.sort(np.unique(selectors, return_index=True)[1])
    pattern = np.zeros(levels.shape[0], dtype=np.int64)
    patterns = []
    for selector in selectors[first]:
        pattern = np.unique(
            pattern * _LEVELS.size + levels[:, selector], return_inverse=True
        )[1].reshape(-1)
        patterns.append(pattern)
    count = stream.kind.size
    if len(patterns) < 2:
        return [(count, patterns[-1] if patterns else pattern)]
    # The part ending at ``ends[b]`` plays the patterns of the first
    # ``b + 1`` selectors.
    ends = np.append(pulses[first[1:]], count)
    events = np.concatenate([[0], np.cumsum(1 + stream.orders)])[ends]
    trains = np.array([int(p.max()) + 1 for p in patterns], dtype=np.float64)
    charge = _CUT_COST * trains[-1] * events[-1]
    best = trains * events
    back = np.full(ends.size, -1)
    for b in range(1, ends.size):
        through = best[:b] + charge + trains[b] * (events[b] - events[:b])
        a = int(np.argmin(through))
        if through[a] < best[b]:
            best[b], back[b] = through[a], a
    chain = [ends.size - 1]
    while back[chain[-1]] >= 0:
        chain.append(int(back[chain[-1]]))
    return [(int(ends[b]), patterns[b]) for b in reversed(chain)]


def _description(
    stream: _Stream,
    groups: np.ndarray,
    device,
    waveforms: tuple[tuple[np.ndarray, float], ...] = (),
) -> object:
    """Return a stream as a TorchSim description, a train per group.

    Each pulse turns a group through its flip angle times the group's profile
    under the pulse's selector. A frequency-swept pulse plays its waveform
    instead, scaled by the group's profile, and blochsim integrates it at each
    atom's transmit field.
    """
    from blochsim.sequence import (
        AdcRole,
        EventAction,
        EventType,
        RfUse,
        SequenceDescription,
        SequenceEvent,
        ideal_rf_definition,
        rf_definition,
    )

    count = groups.shape[0]
    flips = _LEVELS[groups].astype(np.float32)
    amplitudes: dict[tuple[int, float], object] = {}
    definitions = {0: ideal_rf_definition()}
    areas = [0.0]
    for number, (b1_hz, dwell_s) in enumerate(waveforms, start=1):
        definitions[number] = rf_definition(
            b1_hz, dwell_s=dwell_s, bandwidth_hz=1.0, definition_id=number
        )
        areas.append(2.0 * math.pi * abs(complex(np.sum(b1_hz))) * dwell_s)

    def amplitude(selector: int, flip: float):
        key = (selector, flip)
        if key not in amplitudes:
            scaled = flip * flips[:, selector]
            amplitudes[key] = (
                float(scaled[0])
                if count == 1
                else torch.as_tensor(scaled, dtype=torch.float32, device=device)
            )
        return amplitudes[key]

    # The kernels play a pulse tagged as an inversion as an ideal
    # Mz -> -Mz on every isochromat; a played pulse is the rotation its
    # profile gives, so a spectrally selective inversion leaves water alone.
    uses = {int(use) for use in RfUse} - {int(RfUse.INVERSION)}
    events = []
    for kind, when, selector, flip, use, phase, orders, shift_us, swept in zip(
        stream.kind.tolist(),
        stream.time_us.tolist(),
        stream.selector.tolist(),
        stream.flip.tolist(),
        stream.use.tolist(),
        stream.phase.tolist(),
        stream.orders.tolist(),
        stream.shift_us.tolist(),
        stream.definition.tolist(),
        strict=True,
    ):
        if kind == 1:
            events.append(
                SequenceEvent.rf(
                    when,
                    swept,
                    RfUse(use)
                    if use in uses
                    else RfUse.OTHER
                    if use == RfUse.INVERSION
                    else RfUse.UNKNOWN,
                    amplitude(selector, areas[swept] if swept else flip),
                    phase,
                )
            )
        else:
            events.append(SequenceEvent.adc(when, AdcRole.SINGLE, phase))
        events.extend(
            SequenceEvent(EventType.WAIT, shift_us, (), EventAction.SHIFT_AFTER)
            for _ in range(orders)
        )
    return SequenceDescription(
        subsequence_index=0,
        tr_duration_us=float(stream.time_us[-1]) if stream.time_us.size else 0.0,
        events=tuple(events),
        rf_definitions=definitions,
    )


def _across(descriptions, b1: torch.Tensor):
    """Return where the swept pulses of descriptions played in turn are integrated: at the centre of their band alone, over the effective flips the atoms' transmit fields drive them to; None when they have none."""
    from blochsim.sequence import ExactSliceProfile

    swept = [
        event.params[2]
        for description in descriptions
        for event in description.events
        if event.params and event.type.name == "RF" and event.params[0] != 0
    ]
    if not swept:
        return None
    largest = max(float(torch.as_tensor(amp).abs().max()) for amp in swept)
    strongest = float(b1.max()) if b1.numel() else 1.0
    return ExactSliceProfile(
        points=torch.zeros(1),
        theta_max=max(2.0 * math.pi, 1.05 * largest * strongest),
    )


class _ReadoutBasis:
    """The decay and precession of each entry across a readout, from its echo, spanned by a basis of the samples' times.

    An entry decays with its T2 from the echo, and dephases with its T2' over
    the time the magnetization has gone unrefocused, which the extended phase
    graphs leave out. It precesses at its frequency from the echo where the
    states carry the field, and over the time the magnetization has gone
    unrefocused where they do not (``from_excitation``).
    """

    def __init__(
        self,
        timeline: Timeline,
        entries: _Entries,
        tolerance: float,
        *,
        from_excitation: bool,
    ) -> None:
        played, readouts = timeline.played, timeline.readouts
        device = entries.frequency.device
        self.device = device
        dwell = played["adc_dwell_ns"][readouts.block].astype(np.int64)
        counts = np.diff(readouts.first)
        unrefocused = np.nan_to_num(timeline.readout_unrefocused_us())
        shapes = np.column_stack(
            [dwell, counts, readouts.echo, np.round(unrefocused).astype(np.int64)]
        )
        unique, self._shape_of = _rows(shapes)
        self._offset = np.concatenate([[0], np.cumsum(unique[:, 1])])
        tau = np.concatenate([1e-9 * d * (np.arange(n) - e) for d, n, e, _ in unique])
        since = np.concatenate([np.full(n, 1e-6 * u) for _, n, _, u in unique]) + tau
        relaxation, relaxation_of = torch.unique(
            torch.stack([entries.t2, entries.t2_prime], dim=1),
            dim=0,
            return_inverse=True,
        )
        self._relaxation_of = relaxation_of
        self._frequency = entries.frequency
        turning = since if from_excitation else tau
        reach = max(float(np.abs(turning).max(initial=0.0)), 1e-6)
        self._step = min(_TABLE_STEP, _TABLED_TURN / reach)
        fitted = min(_SVD_STEP, _FITTED_TURN / reach)
        if entries.frequency.numel():
            low = float(entries.frequency.min())
            high = float(entries.frequency.max())
        else:
            low = high = 0.0
        self._lowest = low - self._step
        steps = math.ceil((high - self._lowest) / self._step) + 2

        def put(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        tau_t, since_t, turning_t = put(tau), put(np.abs(since)), put(turning)
        rates = (1.0 / relaxation.double()).float()

        def kernels(r: int, frequencies: torch.Tensor) -> torch.Tensor:
            decay = torch.exp(-rates[r, 0] * tau_t - rates[r, 1] * since_t)
            cycles = torch.remainder(frequencies[None, :] * turning_t[:, None], 1.0)
            return decay[:, None] * torch.exp(-2j * math.pi * cycles)

        columns = []
        for r in range(relaxation.shape[0]):
            held = entries.frequency[relaxation_of == r]
            cells = torch.unique(torch.round((held - low) / fitted))
            columns.append((r, low + fitted * cells))
        width = max(1, _BUDGET // (8 * max(tau.size, 1)))

        def blocks() -> Iterator[torch.Tensor]:
            for r, frequencies in columns:
                for first in range(0, frequencies.numel(), width):
                    yield kernels(r, frequencies[first : first + width])

        basis = _span(blocks, tau.size, tolerance, device)
        self.terms = basis.shape[1]
        self._basis = basis
        self._table = torch.empty(
            (relaxation.shape[0], steps, self.terms),
            dtype=torch.complex64,
            device=device,
        )
        table = self._lowest + self._step * torch.arange(
            steps, dtype=torch.float64, device=device
        )
        for r in range(relaxation.shape[0]):
            for first in range(0, steps, width):
                frequencies = table[first : first + width].float()
                self._table[r, first : first + width] = (
                    kernels(r, frequencies).T @ basis.conj()
                )

    def coefficients(self, local: torch.Tensor) -> torch.Tensor:
        """Return the coefficients in each term of the excited entries at ``local``, ``(n, terms)``, interpolated in frequency."""
        position = (self._frequency[local] - self._lowest) / self._step
        below = torch.floor(position)
        above = (position - below)[:, None]
        relaxation = self._relaxation_of[local]
        below = below.long()
        return (
            self._table[relaxation, below] * (1.0 - above)
            + self._table[relaxation, below + 1] * above
        )

    def basis(self, readout: np.ndarray, sample: np.ndarray) -> torch.Tensor:
        """Return each term at samples, given their readouts and their indices within them, ``(terms, n)``."""
        rows = self._offset[self._shape_of[readout]] + sample
        return self._basis[torch.as_tensor(rows, device=self.device)].T


def _encoded(reach: np.ndarray, extent: np.ndarray) -> np.ndarray:
    """Return the logical axes a grid spans.

    Those the trajectory encodes across the positions, and as many of the
    widest others as make two, which a transform takes at the least.
    """
    axes = np.flatnonzero(reach * extent >= 0.5)
    others = [axis for axis in np.argsort(-extent, kind="stable") if axis not in axes]
    return np.sort(np.concatenate([axes, others[: max(0, 2 - axes.size)]])).astype(
        np.int64
    )


class _Grid:
    """A grid along the logical axes a station's trajectory encodes, its images and its coils' sensitivities.

    Point ``i`` along an axis lies ``(i - size // 2) * delta`` from the
    grid's centre. On a grid of the entries' own ``lattice``, the images hold
    the entries' weights at their cubes' centres, and a cube's spectrum,
    with ``edges`` its edges along the logical axes, weighs each sample.
    """

    def __init__(self, axes, delta, size, centre, lattice=None, edges=None) -> None:
        self.axes = axes
        self.delta = delta
        self.size = size
        self.centre = centre
        self.lattice = lattice
        self.edges = edges
        self.shape = tuple(int(n) for n in size[::-1])
        self.points = int(np.prod(size))
        self.images: torch.Tensor | None = None
        self.sensitivities: torch.Tensor | None = None
        self.mix: torch.Tensor | None = None

    @classmethod
    def of_lattice(
        cls,
        logical: torch.Tensor,
        spacing: float,
        reach: np.ndarray,
        edges: np.ndarray,
    ) -> _Grid | None:
        """Return the grid of the lattice entries ``spacing`` apart lie on, where :meth:`around` would be finer along an axis; None where they do not lie on one along the logical axes.

        The spectrum of cubes on a lattice repeats, but for the cube's own,
        every ``1 / spacing`` in k: no k reads more of them than the
        lattice holds, however far it reaches.
        """
        low = logical.amin(0).double().cpu().numpy()
        high = logical.amax(0).double().cpu().numpy()
        extent = high - low + spacing
        axes = _encoded(reach, extent)
        with np.errstate(divide="ignore"):
            finest = np.minimum(
                0.5 / (_OVERSAMPLING * reach[axes]), extent[axes] / _FEWEST_POINTS
            )
        aligned = np.all((np.abs(edges) > 1e-6).sum(axis=1) == 1)
        if not np.any(finest < spacing) or not aligned:
            return None
        cells = (
            logical[:, axes].double()
            - torch.as_tensor(low[axes], device=logical.device)
        ) / spacing
        if float((cells - cells.round()).abs().max()) > 1e-2:
            return None
        count = np.round(extent[axes] / spacing).astype(np.int64)
        size = count + count % 2
        centre = 0.5 * (low + high)
        centre[axes] = low[axes] + (size // 2) * spacing
        return cls(
            axes,
            np.full(axes.size, spacing),
            size,
            centre,
            lattice=spacing,
            edges=edges,
        )

    def spectrum(self, k: torch.Tensor) -> torch.Tensor:
        """Return the spectrum of an entry's cube at k, ``(n, 3)`` logical in 1/m, one at zero; ones off a lattice."""
        out = torch.ones(k.shape[0], dtype=k.dtype, device=k.device)
        if self.lattice is None:
            return out
        for edge in self.edges:
            along = k @ torch.as_tensor(edge, dtype=k.dtype, device=k.device)
            out = out * torch.sinc(self.lattice * along)
        return out

    @classmethod
    def around(cls, logical: torch.Tensor, spacing: float, reach: np.ndarray) -> _Grid:
        """Return the grid over positions along the logical axes the widest k, ``reach`` in 1/m, encodes across them.

        Its frequencies reach :data:`_OVERSAMPLING` times past ``reach``, and
        at least :data:`_FEWEST_POINTS` points span the positions along each
        axis, so that k between two of its frequencies is read off enough of
        them.
        """
        low = logical.amin(0).double().cpu().numpy() - 0.5 * spacing
        high = logical.amax(0).double().cpu().numpy() + 0.5 * spacing
        extent = high - low
        axes = _encoded(reach, extent)
        with np.errstate(divide="ignore"):
            delta = np.minimum(
                0.5 / (_OVERSAMPLING * reach[axes]), extent[axes] / _FEWEST_POINTS
            )
        size = 2 * np.ceil(0.5 * (extent[axes] / delta + 2.0)).astype(np.int64)
        centre = 0.5 * (low + high)
        centre[axes] = np.round(centre[axes] / delta) * delta
        return cls(axes, delta, size, centre)

    def cells(self, logical: torch.Tensor) -> torch.Tensor:
        """Return positions in grid cells from the grid's centre, ``(n, axes)``, its first axis first."""
        axes = torch.as_tensor(self.axes, device=logical.device)
        centre = torch.as_tensor(
            self.centre[self.axes], dtype=torch.float32, device=logical.device
        )
        delta = torch.as_tensor(self.delta, dtype=torch.float32, device=logical.device)
        return (logical[:, axes] - centre) / delta

    def cube(self, axes: np.ndarray, spacing: float, device) -> torch.Tensor:
        """Return the spectrum of a cube ``spacing`` wide along ``axes``, ``(m, 3)`` logical, at the grid's frequencies, one at zero."""
        spectrum = torch.ones(self.shape, dtype=torch.float32, device=device)
        frequencies = [
            torch.as_tensor(
                (np.arange(int(n)) - int(n) // 2) / (float(n) * float(d)),
                dtype=torch.float32,
                device=device,
            )
            for n, d in zip(self.size, self.delta, strict=True)
        ]
        mesh = torch.meshgrid(*frequencies[::-1], indexing="ij")
        for axis in axes:
            along = sum(
                mesh[at] * float(axis[self.axes[len(self.axes) - 1 - at]])
                for at in range(len(mesh))
            )
            spectrum = spectrum * torch.sinc(spacing * along)
        return spectrum

    def trajectory(self, k: torch.Tensor) -> torch.Tensor:
        """Return k-space locations in the grid's units, ``(n, axes)``, its first axis first.

        On a lattice, within the period its spectrum repeats over.
        """
        size = torch.as_tensor(self.size, dtype=k.dtype, device=k.device)
        span = torch.as_tensor(self.size * self.delta, dtype=k.dtype, device=k.device)
        located = k[:, torch.as_tensor(self.axes, device=k.device)] * span
        if self.lattice is not None:
            located = located - size * torch.round(located / size)
        return located

    def coils(
        self,
        receive: Callable[[np.ndarray], np.ndarray | None],
        rotation: np.ndarray,
        device,
        pose: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> torch.Tensor:
        """Return each coil's sensitivity on a coarser grid spanning this one, ``(coils, *coarse)``.

        ``receive`` gives the sensitivities at physical points, as
        :attr:`Tissue.receive` does. A ``pose``, ``R`` and ``s`` physical,
        moves the subject's point ``p`` to ``R p + s``, where the coils,
        fixed in the physical frame, see it. Along an axis the grid does not
        span, every point is moved into the plane its centre is moved into,
        where the subject's excited spins lie.
        """
        extent = self.size * self.delta
        coarse = np.maximum(2, np.ceil(extent / _COIL_SPACING).astype(np.int64) + 1)
        lines = [
            self.centre[axis]
            + delta * np.linspace(-(size // 2), size - 1 - size // 2, int(n))
            for axis, n, delta, size in zip(
                self.axes, coarse, self.delta, self.size, strict=True
            )
        ]
        mesh = np.meshgrid(*lines, indexing="ij")
        logical = np.tile(self.centre, (mesh[0].size if mesh else 1, 1))
        for at, axis in enumerate(self.axes):
            logical[:, axis] = mesh[at].ravel()
        if pose is not None:
            turn, shift = pose
            physical = logical @ rotation.T @ turn.T + shift
            flat = np.setdiff1d(np.arange(3), self.axes)
            logical = physical @ rotation
            logical[:, flat] = ((rotation @ self.centre) @ turn.T + shift) @ rotation[
                :, flat
            ]
        received = receive(logical @ rotation.T)
        if received is None:
            received = np.ones((logical.shape[0], 1))
        values = np.asarray(received).reshape(*[int(n) for n in coarse], -1)
        values = np.moveaxis(values, -1, 0)
        values = np.transpose(values, (0, *range(len(self.axes), 0, -1)))
        return torch.as_tensor(
            values, dtype=torch.complex64, device=device
        ).contiguous()

    def sensitivity(self, coarse: torch.Tensor, first: int, last: int) -> torch.Tensor:
        """Return the sensitivities of coils ``first`` to before ``last`` on the grid, from those on its coarse points, ``coarse`` as :meth:`coils` gives them."""
        held = coarse[first:last]
        if held.shape[1:] == self.shape:
            return held
        mode = {1: "linear", 2: "bilinear", 3: "trilinear"}[len(self.shape)]

        def up(part: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.interpolate(
                part[None], size=self.shape, mode=mode, align_corners=True
            )[0]

        return torch.complex(up(held.real), up(held.imag))
