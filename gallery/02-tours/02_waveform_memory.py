"""
==================================================
Fitting a spiral scan into the waveform memory
==================================================

A spiral readout is an arbitrary gradient waveform, and a scanner plays it
from a waveform memory of fixed size on each gradient axis. This tour converts
a 2D spiral gradient echo for a given memory and sequencer, and plays the
cache as the scanner's playout would.

**Learning objectives**

- Describe a playout's waveform memory with ``WaveBudget``.
- Read whether the waves are held at once or streamed through slots, with
  ``plan_waves``.
- Check that the waves of each segment instance load before it starts.
- Follow the slots the playout reads, with ``playout``.
- Check that the sequencer's gaps leave the scan time unchanged, with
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
# A :class:`~pulserver.ir.WaveBudget` states how many samples each gradient
# axis holds and at which raster. :func:`~pulserver.ir.convert` lays the
# waves out for it, and :func:`~pulserver.ir.plan_waves` reads the layout the
# cache carries. With room for every wave, the layout is *resident*: each
# interleave has its own region, loaded once before the scan.
large = ir.WaveBudget(max_samples=16384, raster_us=4.0)
ir.convert(path, system, wave_budget=large)
plan = ir.plan_waves(path)
print(f"{plan['mode']}: samples per axis x, y, z = {plan['samples']}")

# %%
# Waves streamed through slots
# ----------------------------
#
# With less memory the interleaves cannot all be held. Each segment position
# that plays waves then holds a ring of ``slots`` regions, and the n-th
# instance of a segment plays slot ``n % slots`` while the next ones load.
small = ir.WaveBudget(max_samples=4000, raster_us=4.0, slots=3)
ir.convert(path, system, wave_budget=small)
plan = ir.plan_waves(path)
print(f"{plan['mode']}: samples per axis x, y, z = {plan['samples']}")

# %%
# A memory that holds neither layout refuses the conversion, and the message
# states what the waves need.
try:
    ir.convert(path, system, wave_budget=ir.WaveBudget(max_samples=2000, raster_us=4.0))
except ValueError as error:
    print(error)

# %%
# Loading in time
# ---------------
#
# Streamed waves must be loaded before their instance starts. With a load
# rate (``load_us_per_sample``) the plan checks it, on the playout's
# timeline scaled by ``headroom``, and reports the least spare time, in µs.
# A load rate the TR cannot absorb refuses the conversion.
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
# Slots the playout reads
# -----------------------
#
# :func:`~pulserver.ir.playout` runs the C library's playout stages over a
# backend that plays nothing and records each block: its segment, the
# instance of that segment, and the slot its wave is read from.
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
# A sequencer takes a short gap after every segment instance. A
# :class:`~pulserver.ir.SequencerTiming` states it, and the conversion places
# each gap in the silence an instance ends on or in the delay that follows,
# so the scan keeps the duration its file states; where neither has room,
# the conversion is refused.
for gap_us in (4, 200):
    ir.convert(path, system, timing=ir.SequencerTiming(gap_us=gap_us))
    played = ir.playout(path)
    duration = np.sum(played["blocks"]["duration_us"]) * 1e-6
    print(f"gap {gap_us} us: played {duration:.3f} s, file {seq.duration()[0]:.3f} s")

# %%
# Take-home
# ---------
#
# - The waveform memory is a property of the scanner, stated by a
#   ``WaveBudget``; the conversion lays the waves out for it.
# - Waves that do not fit at once stream through a ring of slots; their
#   loading is checked against the playout's timeline.
# - Sequencer gaps are absorbed by the silence and the delays of the scan, so
#   the played duration equals the designed one.
