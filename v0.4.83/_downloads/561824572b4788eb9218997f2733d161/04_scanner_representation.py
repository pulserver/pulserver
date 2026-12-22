"""
==========================================
4. Safety checks and PulSeg representation
==========================================

Pulserver checks and converts the complete sequence chain before a scan.
Although this happens automatically on the scanner, the checks are useful
when developing a sequence offline. This lesson shows how to verify the
design and inspect its PulSeg representation.

**Learning objectives**

- Identify the checks and the diagnostic reported when a design violates a limit.
- Redesign a sequence at a lower slew rate after a PNS violation.
- Inspect how virtual segments and their instances represent a sequence of
  hundreds of blocks, and which parameters change between instances.

Previous: :doc:`03_evaluate`. Next: :doc:`05_fse_evaluate`.
"""

# sphinx_gallery_start_ignore
# sphinx_gallery_end_ignore

# %%
# The whole scan
# --------------
#
# Generate the 64 x 64 ``gre2d`` sequence from lesson 1 as a Pulseq file.
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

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

seq = gre2d(system, n_x=64, n_y=64)
path = Path(tempfile.mkdtemp()) / "gre2d.seq"
seq.write(path)
print(f"{seq.num_blocks} blocks, {seq.duration()[0]:.2f} s")

# %%
# Hardware checks
# ---------------
#
# :func:`~pulserver.ir.check_limits` checks the design on the physical gradient
# axes, oblique rotation included:
#
# - timing: rasters and dead times;
# - gradient amplitude and slew rate;
# - peripheral nerve stimulation (PNS) and mechanical resonances, under the
#   scanner's models;
# - acoustic noise, where the scanner has a model.
#
# The scanner sends its PNS model with its limits. An example
# rheobase-chronaxie model:
from pypulseqpp import safety

from pulserver import ir

coil = safety.ChronaxieModel(chronaxie=360e-6, rheobase=20, alpha=0.333)
limits = ir.CheckLimits(pns=coil)

problems = ir.check_limits(path, system, limits=limits)
print("\n".join(problems) or "no problems")

# %%
# The design raises a PNS violation. Pulserver's interactive design
# workflow can redesign at a lower slew rate, as demonstrated below. With
# ``strict_limits``, the plugin rejects the design instead
# (:doc:`/explanations/safety-checks`).
#
# Although gradient amplitudes and slew rates remain within their limits,
# the slice-selection rephasing gradient produces an estimated nerve
# response just above threshold.

# sphinx_gallery_start_ignore
from figure_style import MUTED, PAGE_WIDTH, SERIES

GAMMA = 42.576e6


def pns_trace(sequence):
    report = safety.check_pns(sequence, coil, trace=True)[1]
    return np.asarray(report.time), 100 * np.asarray(report.response)


tr = seq.definitions["TR"][0]
start = tr * (seq.duration()[0] // tr - 1)
window = (start, start + 0.012)
waves = seq.waveforms_and_times(time_range=window)[0]
fig, axes = plt.subplots(3, 1, figsize=(PAGE_WIDTH, 0.72 * PAGE_WIDTH), sharex=True)
for axis, (time, amplitude) in zip("xyz", waves[:3], strict=True):
    colour = SERIES["xyz".index(axis)]
    ms = (time - start) * 1e3
    axes[0].plot(ms, amplitude / GAMMA * 1e3, color=colour, label=f"G{axis}")
    slew = np.abs(np.diff(amplitude) / np.diff(time)) / GAMMA
    axes[1].step(ms[:-1], slew, where="post", color=colour)
time, response = pns_trace(seq)
shown = (time >= window[0]) & (time <= window[1])
axes[2].plot((time[shown] - start) * 1e3, response[shown], color=SERIES[0])
for ax, limit, label in zip(
    axes,
    (40, 150, 100),
    ("gradient (mT/m)", "slew rate (T/m/s)", "PNS (% of threshold)"),
    strict=True,
):
    ax.axhline(limit, color=MUTED, ls="--", lw=1)
    ax.set_ylabel(label)
axes[0].axhline(-40, color=MUTED, ls="--", lw=1)
axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
axes[2].set_xlabel("time in the TR (ms)")
axes[2].set_xlim(0, 12)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Design at a lower slew rate
# ---------------------------
#
# Reduce the design slew-rate limit and repeat the check against the same
# scanner limits. The scanner can specify this design constraint through
# ``design_max_slew``.
gentle = pp.Opts(
    max_grad=50,
    grad_unit="mT/m",
    max_slew=100,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)

seq = gre2d(gentle, n_x=64, n_y=64)
seq.write(path)
problems = ir.check_limits(path, system, limits=limits)
print("\n".join(problems) or "no problems")

# sphinx_gallery_start_ignore
time_gentle, response_gentle = pns_trace(seq)
fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 0.3 * PAGE_WIDTH))
for t, r, colour, label in (
    (time, response, SERIES[0], "150 T/m/s: refused"),
    (time_gentle, response_gentle, SERIES[2], "100 T/m/s: accepted"),
):
    shown = (t >= window[0]) & (t <= window[1])
    ax.plot((t[shown] - start) * 1e3, r[shown], color=colour, label=label)
ax.axhline(100, color=MUTED, ls="--", lw=1)
ax.set_xlim(0, 12)
ax.set_xlabel("time in the TR (ms)")
ax.set_ylabel("PNS (%)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
plt.show()
# sphinx_gallery_end_ignore

# %%
# TE and TR are unchanged; the estimated nerve response is below threshold.
#
# Segments
# --------
#
# :func:`~pulserver.ir.convert` identifies repeated block patterns and
# represents the sequence using reusable virtual segments and their
# instances in the execution stream. The converted sequence is stored in
# an IR cache. In this example the repetition corresponds to one TR:
print(ir.convert(path, system).name)

report = ir.segmentation(path, system, cache_ext=".pseg")
repetition = report["subsequences"][0]
print(
    f"{seq.num_blocks} blocks = {repetition['num_trs']} TRs "
    f"of {repetition['tr_size']} blocks"
)
for number, segment in enumerate(report["segments"]):
    kind = "a pure delay" if segment["pure_delay"] else "RF, gradients and ADC"
    print(f"segment {number}: {segment['num_blocks']} block(s), {kind}")

# %%
# Segment 0 contains excitation, encoding and readout; segment 1 contains the delay to the next TR:

# sphinx_gallery_start_ignore
played = ir.played_blocks(path)
blocks = repetition["tr_size"]
fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 1.3))
shown_trs = 4
for index in range(shown_trs * blocks):
    segment = int(played["segment"][index])
    ax.add_patch(
        plt.Rectangle(
            (index, 0), 0.92, 1, color=SERIES[0] if segment == 0 else SERIES[1]
        )
    )
for tr_index in range(shown_trs):
    ax.text(
        tr_index * blocks + blocks / 2,
        -0.35,
        f"TR {tr_index + 1}",
        ha="center",
        va="top",
        color=MUTED,
    )
ax.text(shown_trs * blocks + 0.5, 0.5, "...", va="center", color=MUTED)
ax.set_xlim(0, shown_trs * blocks + 2)
ax.set_ylim(-1, 1.2)
ax.set_axis_off()
ax.legend(
    handles=[
        plt.Rectangle((0, 0), 1, 1, color=SERIES[0], label="segment 0"),
        plt.Rectangle((0, 0), 1, 1, color=SERIES[1], label="segment 1 (delay)"),
    ],
    frameon=False,
    ncol=2,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.6),
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Changes between TRs
# -------------------
#
# A virtual segment describes a reusable block pattern; its instances can
# specify parameters for individual executions, including:
#
# - gradient amplitudes and rotation;
# - a replacement gradient waveform of the same timing;
# - RF amplitude, phase and frequency offsets, and channel shims;
# - ADC phase and frequency offsets, or no acquisition;
# - trigger waits and digital outputs.
#
# The :func:`~pulserver.ir.played_blocks` function uses the scanner's C library to traverse the IR cache:
gy = played["gradient_hz_per_m"][:, 1].reshape(-1, blocks)
phase_encoding = np.abs(gy).max(axis=0).argmax()
rf_phase = played["rf_phase_rad"].reshape(-1, blocks)[:, 0]
acquires = played["adc"].reshape(-1, blocks).any(axis=1)

# sphinx_gallery_start_ignore
fig, (top, middle, bottom) = plt.subplots(
    3, 1, figsize=(PAGE_WIDTH, 0.6 * PAGE_WIDTH), sharex=True
)
top.plot(gy[:, phase_encoding] / GAMMA * 1e3, ".", ms=4, color=SERIES[0])
top.set_ylabel("phase encoding\n(mT/m)")
middle.plot(np.degrees(rf_phase) % 360, ".", ms=4, color=SERIES[2])
middle.set_ylabel("RF phase\n(deg)")
bottom.step(np.arange(len(acquires)), acquires, where="mid", color=SERIES[1])
bottom.set_yticks([0, 1], ["off", "on"])
bottom.set_ylabel("ADC")
bottom.set_xlabel("TR")
plt.show()
# sphinx_gallery_end_ignore

# %%
# During dummy repetitions, segment 0 is executed without phase encoding
# or ADC. The imaging repetitions then traverse 64 phase-encoding lines
# with the 117° quadratic RF spoiling schedule. Reusing these virtual
# segments avoids preparing a separate block pattern for every line (:doc:`/explanations/scanner-representation`).
#
# Take-home
# ---------
#
# - ``ir.check_limits`` checks the design in the physical gradient frame
#   against the scanner's limits and reports any violations.
# - ``ir.convert`` represents the scan as virtual segments and their instances.
# - In this sequence, amplitudes, phases, offsets and ADC enablement vary between instances.
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Design pypulseqpp's gre2d at 64 x 64 for a 50 mT/m, 200 T/m/s scanner with GE rasters and
#    check it with pulserver.ir.check_limits against a chronaxie PNS model
#    (chronaxie 360 us, rheobase 20 T/m/s, alpha 0.333). If it is refused,
#    redesign it at 100 T/m/s and check again. Convert the accepted design
#    with pulserver.ir.convert, report its segments, and plot the
#    phase-encoding amplitude and RF phase of every TR from pulserver.ir.played_blocks.

# %%
# API reference
# -------------
#
# - :func:`~pulserver.ir.check_limits` and :class:`~pulserver.ir.CheckLimits` for offline verification.
# - :func:`~pulserver.ir.convert`, :func:`~pulserver.ir.segmentation` and :func:`~pulserver.ir.played_blocks` for conversion and inspection.
# - :doc:`/explanations/scanner-representation` for the underlying representation.
