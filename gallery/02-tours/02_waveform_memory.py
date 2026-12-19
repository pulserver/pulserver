"""
==================================================
Fitting a spiral scan into the waveform memory
==================================================

Spiral readouts require arbitrary gradient waveforms stored in the
scanner's finite waveform memory on each gradient axis. This tour
converts a 2D spiral gradient echo under specified memory and sequencer
constraints and inspects the resulting playout.

**Learning objectives**

- Describe a playout's waveform memory with ``WaveBudget``.
- Determine whether waveforms are stored simultaneously or streamed through
  slots with ``plan_waves``.
- Check that the waveforms of each segment instance load before execution.
- Inspect the slots read during execution using ``playout``.
- Verify that sequencer gaps do not change scan duration with
  ``SequencerTiming``.

**Prerequisites:** lesson 4 of the :doc:`course </examples/course>`.

The sequence is pypulseqpp's ``gre_spiral2d``, 16 interleaves, one per TR.
:doc:`/explanations/scanner-representation` explains segments and their
instances.
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_spiral2D_sequence import gre_spiral2d

from pulserver import ir

system = pp.Opts(
    max_grad=50,
    grad_unit="mT/m",
    max_slew=200,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
seq = gre_spiral2d(system, n_shots=16)
path = Path(pp.io.write(seq, Path(tempfile.mkdtemp()) / "spiral.seq")[0])

# %%
# Waves held at once
# ------------------
#
# A :class:`~pulserver.ir.WaveBudget` specifies the waveform memory capacity
# in samples per gradient axis and the associated raster.
# :func:`~pulserver.ir.convert` lays out the waveforms under these constraints;
# :func:`~pulserver.ir.plan_waves` retrieves that layout from the cache.
# When all waveforms fit, the layout is *resident*: each interleave
# occupies a dedicated memory region that is loaded before the scan.
large = ir.WaveBudget(max_samples=16384, raster_us=4.0)
ir.convert(path, system, wave_budget=large)
plan = ir.plan_waves(path)
print(f"{plan['mode']}: samples per axis x, y, z = {plan['samples']}")

# %%
# Waves streamed through slots
# ----------------------------
#
# When the memory cannot store all interleaves simultaneously, each segment's
# waveform position is assigned a circular buffer of ``slots`` memory regions.
# The n-th segment instance uses slot ``n % slots`` while subsequent waveforms load.
small = ir.WaveBudget(max_samples=4000, raster_us=4.0, slots=3)
ir.convert(path, system, wave_budget=small)
plan = ir.plan_waves(path)
print(f"{plan['mode']}: samples per axis x, y, z = {plan['samples']}")

# %%
# If neither layout fits the available memory, conversion fails and reports
# the waveform memory requirement.
try:
    ir.convert(path, system, wave_budget=ir.WaveBudget(max_samples=2000, raster_us=4.0))
except ValueError as error:
    print(error)

# %%
# Loading in time
# ---------------
#
# Streamed waveforms must be available before their segment instance starts.
# Given the transfer time per sample (``load_us_per_sample``), the plan checks
# the execution timeline scaled by ``headroom`` and reports the minimum spare
# time in µs. Conversion fails if the specified transfer rate is insufficient
# to load the waveforms within the available time.
for load_us in (1.0, 8.0):
    budget = ir.WaveBudget(
        max_samples=4000, raster_us=4.0, slots=3, load_us_per_sample=load_us
    )
    try:
        ir.convert(path, system, wave_budget=budget)
        plan = ir.plan_waves(path)
        print(f"{load_us} us per sample: least spare {plan['least_spare_us']:.0f} us")
    except ValueError as error:
        print(f"{load_us} us per sample: {error}")

# %%
# Waveform slots used during execution
# -----------------------
#
# The :func:`~pulserver.ir.playout` function executes the C library's playout
# stages with a backend that records blocks without hardware execution.
# The records identify the virtual segment, segment instance and waveform slot.
ir.convert(path, system, wave_budget=small)
played = ir.playout(path)
blocks = played["blocks"]
waves = np.asarray(blocks["wave"]) >= 0
instance = np.asarray(blocks["instance"])[waves]
slot = np.asarray(blocks["slot"])[waves]
print(f"{waves.sum()} blocks play a wave; slots used: {np.unique(slot).tolist()}")

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH, SERIES

fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH), layout="constrained")
shown = instance < 12
ax.plot(instance[shown], slot[shown], "o", color=SERIES[0], ms=4)
ax.set_xlabel("instance of the readout segment")
ax.set_ylabel("slot")
ax.set_yticks(range(small.slots))
plt.show()
# sphinx_gallery_end_ignore

# %%
# Sequencer gaps
# --------------
#
# The sequencer introduces a short gap after each segment instance, as specified
# by :class:`~pulserver.ir.SequencerTiming`. Conversion accounts for these
# gaps within the inactive interval at the end of the segment instance or the
# following delay to preserve the specified scan duration. If neither interval
# is sufficient, conversion fails.
for gap_us in (4, 200):
    ir.convert(path, system, timing=ir.SequencerTiming(gap_us=gap_us))
    played = ir.playout(path)
    duration = np.sum(played["blocks"]["duration_us"]) * 1e-6
    print(f"gap {gap_us} us: played {duration:.3f} s, file {seq.duration()[0]:.3f} s")

# %%
# Take-home
# ---------
#
# - ``WaveBudget`` describes the scanner's waveform memory; conversion
#   determines the memory layout within this constraint.
# - Waveforms that cannot be stored simultaneously are streamed through a
#   circular buffer of slots, with loading checked against the execution timeline.
# - Sequencer gaps are accounted for within existing inactive intervals and
#   delays to preserve the designed scan duration.
