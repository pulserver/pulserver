"""Segmented playout of a cache over a backend that records what each stage sets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._accelerators import require
from ._convert import WaveBudget, _held, cache_path


@dataclass(frozen=True)
class Prescan:
    """The receive-gain calibration a playout plays instead of the scan.

    Attributes
    ----------
    subsequence
        The subsequence it plays, from its start, after the whole of a
        prescan-only subsequence other than it.
    readouts
        The readouts after which it ends, with the segment instance that
        completes them; 0 takes the number its sequence declares
        (``NumGainCalibrationReadouts``), whole repetitions of it.
    """

    subsequence: int = 0
    readouts: int = 0


def _prescan_options(prescan: Prescan | None) -> tuple[int, int]:
    if prescan is None:
        return (-1, 0)
    return (prescan.subsequence, prescan.readouts)


def playout(
    seq_path: Path | str,
    budget: WaveBudget | None = None,
    *,
    waveforms: bool = False,
    pulses: bool = True,
    prescan: Prescan | None = None,
    cache_ext: str = ".pseg",
) -> dict[str, Any]:
    """Simulate segmented scanner playout from the cache accompanying a sequence.

    The C library runs ``pulseg_playout_prepare`` and ``pulseg_playout_scan``
    against a recording backend instead of scanner hardware. The backend captures
    what preparation stores in waveform memory for each segment position, and the
    register values set by the scan loop for each block. Waveform memory follows
    :func:`plan_waves` for the supplied budget or uses the cache's own layout.

    Parameters
    ----------
    seq_path : Path | str
        Path to the first sequence file in the chain, alongside its cache.
    budget : WaveBudget, default=None
        Available waveform memory. None uses the layout stored in the cache.
    waveforms : bool, default=False
        Include played waveforms using the keys defined by :func:`played_blocks`.
    pulses : bool, default=True
        If ``waveforms`` is enabled, include the RF pulses.
    prescan : ``Prescan``, default=None
        Simulate receive-gain calibration instead of the scan.
    cache_ext : str, default='.pseg'
        Cache file extension, including the leading dot.

    Returns
    -------
    dict[str, Any]
        Records of waveform preparation and block playout; see Notes for the keys.

    Raises
    ------
    ValueError
        If the cache cannot load, the waves exceed the budget or load too late,
        or the prescan subsequence does not exist.

    Notes
    -----
    The returned dictionary contains:

    - ``mode``, ``memory_samples``, ``slots``: the waveform storage mode selected
      by :func:`plan_waves`, number of samples reserved per axis, and number of
      slots in a segment position's ring buffer.
    - ``positions``: records for each prepared segment position, in segment order.
      Each has ``segment`` and ``position`` indices and the following arrays:

      - For positions without waves, the prepared unit-amplitude gradient corners
        comprise ``event_time_us`` (time from block start) and ``event_shape``,
        with start and stop indices in ``event_span`` of shape ``(positions, 3, 2)``.
      - For positions with waves, ``slot_offset`` (shape ``(positions, slots, 3)``),
        ``slot_samples`` and ``slot_start_us`` describe their ring buffer. If the
        offsets are -1, the span applies to every resident wave at the position.
      - Prepared RF pulses have unit amplitude and are stored as ``rf_time_us``
        (time from block start) and ``rf_waveform_hz``, with start and stop
        indices in ``rf_span`` of shape ``(positions, 2)``.

    - ``blocks``: records for every played block, in execution order:

      - ``subsequence``, ``segment``, ``position`` and ``instance``, the number
        of preceding instances of the segment; ``slot``, the ring-buffer slot
        (-1 unless waves are streamed); and ``rotate`` (0 if NOROT suppresses
        prescription rotation).
      - ``await_trigger`` and ``trigger_channel`` identify the input trigger the
        instance waits for (Pulseq code 1 ``physio1``, 2 ``physio2``, -1 for no
        trigger). ``first_position`` gives the execution-stream index of the
        instance's first block, and ``duration_us`` gives the block duration.
      - Recorded scanner registers: ``rf_amp_hz``, ``rf_phase_rad``,
        ``rf_freq_hz``, ``rf_shim``, ``rf_use``, ``gradient_hz_per_m`` (shape
        ``(blocks, 3)``), ``adc``, ``adc_freq_hz``, ``adc_phase_rad`` and
        ``digitalout``. The ``gradient_variable`` and ``rf_freq_variable`` flags
        identify gradients whose amplitude and RF pulses whose frequency offset
        vary across repetitions, respectively.
      - ``wave``, the wave index (-1 without one), ``wave_amp_hz_per_m``, its
        amplitude, and ``wave_offset``, ``wave_samples``, ``wave_start_us``, the
        memory region it reads. ``wave_read`` contains the samples actually read
        when the block's registers are set; ``wave_read_span`` (shape
        ``(blocks, 3, 2)``) gives start and stop indices into those samples.
      - With ``waveforms=True``, the returned waveforms use the keys of
        :func:`played_blocks`: prepared RF at the block's amplitude, readout
        phase modulation, and either prepared gradient events scaled by the
        block amplitudes or the wave samples read at raster centres. For sampled
        waves, first and last values are held over the half intervals at the ends.
        With ``pulses=False``, the pulse appears only in its prepared position.

    - ``instances`` and ``loads``: played segment instances and waveform-memory
      loads, respectively.
    - ``overwrites`` counts loads that overwrite memory the current instance is
      reading; ``unloaded`` counts samples read from uninitialised regions.
      Both are zero when every block plays the samples loaded for it.
    - ``rf_shims``: complex RF shim channel weights for each subsequence. A
      block's ``rf_shim`` indexes the corresponding table.

    When ``prescan`` is supplied, the scan loop instead performs receive-gain
    calibration. It waits for no input trigger and sends no digital output.
    Gradients whose amplitudes vary across repetitions play at zero amplitude;
    RF pulses with variable frequency offsets use the mean offset
    (``rf_freq_mean_hz`` in :func:`played_blocks`).

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> from pulserver import ir
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    >>> seq = sequences.gre2D_sequence(system, n_x=32, n_y=8, n_acs_y=0, n_dummy=0)
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = Path(pp.io.write(seq, Path(directory.name) / "gre.seq")[0])
    >>> cache = ir.convert(path, system)
    >>> recorded = ir.playout(path)
    >>> recorded["mode"], len(recorded["blocks"]["duration_us"])
    ('none', 48)
    >>> directory.cleanup()
    """
    seq_path = Path(seq_path)
    return require("playout_from_cache")(
        str(cache_path(seq_path, cache_ext)),
        seq_path.stat().st_size,
        _held(budget),
        _prescan_options(prescan),
        waveforms,
        pulses,
    )


def channel_drives(
    seq_path: Path | str, prescan: Prescan | None = None, cache_ext: str = ".pseg"
) -> np.ndarray:
    """Return the largest drive each transmit channel receives in the scan, or in a prescan.

    A drive is the RF amplitude times the channel's waveform peak, times the
    channel's shim magnitude under a shim; a sequence holding any
    parallel-transmit RF plays a single waveform with no shim on every
    channel. Without ``prescan``, over every block of the scan; with it,
    over what that prescan plays: a prescan-only subsequence it plays first,
    then the calibration up to the instance completing its readouts. A
    prescan drives every channel as hard as the scan where no entry of
    ``channel_drives(path, prescan)`` is below ``channel_drives(path)``.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain; the cache is the file beside it.
    prescan : ``Prescan``, default=None
        The prescan to read the drives of; None reads the scan's.
    cache_ext : str, default='.pseg'
        Extension of the cache, dot included.

    Returns
    -------
    numpy.ndarray
        Per transmit channel, the largest drive in Hz; one entry without
        parallel-transmit RF.
    """
    seq_path = Path(seq_path)
    return require("channel_drives_from_cache")(
        str(cache_path(seq_path, cache_ext)),
        seq_path.stat().st_size,
        _prescan_options(prescan),
    )


def receive_calibration(
    seq_path: Path | str, cache_ext: str = ".pseg"
) -> dict[str, Any]:
    """Return the subsequence a prescan of the cache beside a sequence file calibrates the receive gain on.

    The calibration the host generated
    (:func:`receive_calibration_sequence`), which only a prescan plays, where
    the cache holds one that reads out; otherwise, where exactly one
    subsequence reads out, that subsequence from its start, after a generated
    subsequence that does not read out, the pTx tour, where the cache holds
    one.

    Parameters
    ----------
    seq_path : Path | str
        The first file of the chain; the cache is the file beside it.
    cache_ext : str, default='.pseg'
        Extension of the cache, dot included.

    Returns
    -------
    dict[str, Any]
        ``generated`` (True for the generated, prescan-only subsequence),
        ``lead`` (the prescan-only subsequence played before it, -1 for
        none),
        ``subsequence`` (-1 where neither holds) and ``readouts``, those it
        calibrates on.
    """
    seq_path = Path(seq_path)
    return require("receive_calibration_from_cache")(
        str(cache_path(seq_path, cache_ext)), seq_path.stat().st_size
    )
