"""
======================================
8. Per-readout processing with gadgets
======================================

In lesson 7 your recon plugin waited for the last line of the slice, then
did everything in ``recon``. On a scanner the readouts arrive one by one
over the whole scan, and the reconstruction host has time between them. A
product reconstruction uses it: it decorrelates the receive channels,
compresses them to a few virtual channels and crops the readout
oversampling on every readout as it arrives, so that when the last line
lands, ``recon`` only has to solve, on a buffer a fraction of the size.

In pulserver that per-readout work is the plugin's **gadgets**, run by
``receive()`` on every readout before it is placed in k-space. This lesson
builds that chain on a 32-channel head coil.

**Learning objectives**

- Use the noise prescan of lesson 2 to prewhiten every readout.
- Compress 32 channels to 8 virtual channels as the readouts arrive.
- Write a gadget of your own, and see what each stage hands on.
- Keep ``recon`` to the solve.

Previous: :doc:`07_recon_plugin`. This is the last lesson of the course; the
:doc:`tours </examples/tours>` follow.
"""

# sphinx_gallery_start_ignore
import logging
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pulserver import virtual
from pulserver.protocol import UIParam, format_values, parse_listing

logging.disable(logging.WARNING)

work = Path(tempfile.mkdtemp())
(work / "sequences").mkdir()
PLUGIN_SOURCE = '''
import math

import pypulseqpp as pp
from pypulseqpp.sequences import steady_state_dummies

from pulserver.design import IntParam, SequencePlugin
from pulserver.protocol import UIParam

def receive_dwell(system, bandwidth_hz):
    """Dwell time in s of a receive bandwidth (1 / dwell) in Hz, on the ADC raster."""
    raster = system.adc_raster_time
    return raster * round(1 / (bandwidth_hz * raster))


def gre2d(
    system,
    *,
    flip_deg=12.0,
    te=None,
    tr=None,
    n_lines=128,
    n_readout=128,
    fov=0.22,
    readout_bandwidth_hz=100e3,
    slice_thickness=5e-3,
    n_dummy=None,
    lines=None,
):
    """2D RF-spoiled gradient echo, one TR per phase-encode line.

    te, tr: in s; None plays the shortest the events allow.
    fov: in m, square in-plane.
    readout_bandwidth_hz: receive bandwidth 1 / dwell of the 2x oversampled readout.
    n_dummy: TRs without ADC before the first line; None reaches the steady state.
    lines: the phase-encode lines to play; all of them by default.
    """
    # Events every TR shares
    rf, gz, gz_rephase = pp.make_sinc_pulse(
        math.radians(flip_deg), duration=1e-3, slice_thickness=slice_thickness,
        return_gz=True, system=system, use="excitation")  # fmt: skip
    dwell = receive_dwell(system, readout_bandwidth_hz)
    readout = pp.make_trapezoid(
        "x", flat_area=n_readout / fov, flat_time=2 * n_readout * dwell, system=system
    )
    adc = pp.make_adc(  # 2x oversampled
        2 * n_readout, dwell=dwell, delay=readout.rise_time, system=system
    )
    prephase = pp.make_trapezoid("x", area=-readout.area / 2, duration=1e-3, system=system)
    spoiler = pp.make_trapezoid("z", area=2 * n_readout / fov, duration=2e-3, system=system)
    # The largest phase encode, line 0; every line plays it scaled.
    phase = pp.make_trapezoid(
        "y", area=-n_lines / 2 / fov, duration=1e-3, system=system
    )

    # Shortest TE: from the RF centre to the centre of the readout.
    raster = system.block_duration_raster
    te_min = (
        pp.calc_duration(rf, gz) - rf.delay - pp.calc_rf_center(rf)[0]
        + pp.calc_duration(gz_rephase, prephase)
        + adc.delay + adc.num_samples / 2 * adc.dwell
    )  # fmt: skip
    te_min = raster * math.ceil(te_min / raster - 1e-6)
    if te is None:
        te = te_min
    if te < te_min - 1e-9:
        raise ValueError(
            f"the requested TE of {te * 1e3:.3f} ms is shorter than the "
            f"{te_min * 1e3:.3f} ms this readout can achieve"
        )
    te_fill = pp.make_delay(raster * round((te - te_min) / raster))

    # Shortest TR: the blocks of one TR, back to back.
    busy = (pp.calc_duration(rf, gz) + pp.calc_duration(gz_rephase, prephase)
            + pp.calc_duration(te_fill) + pp.calc_duration(readout, adc)
            + pp.calc_duration(spoiler))  # fmt: skip
    if tr is None:
        tr = busy
    if tr < busy - 1e-9:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{busy * 1e3:.3f} ms one TR takes at this TE"
        )
    fill = pp.make_delay(raster * round((tr - busy) / raster))  # the rest of the TR

    if n_dummy is None:
        n_dummy = steady_state_dummies(tr, flip_deg)
    if lines is None:
        lines = range(n_lines)
    plays = [None] * n_dummy + list(lines)  # None: a dummy TR
    rf_phases = pp.make_rf_spoiling_schedule(len(plays), increment=math.radians(117))

    seq = pp.Sequence(system)
    for line, rf_phase in zip(plays, rf_phases, strict=True):
        rf.phase_offset = adc.phase_offset = rf_phase  # RF spoiling
        scale = 0.0 if line is None else 1 - 2 * line / n_lines
        encode = pp.scale_grad(phase, scale)
        seq.add_block(rf, gz)  # excite the slice
        seq.add_block(gz_rephase, prephase, encode)  # encode the line
        seq.add_block(te_fill)
        if line is None:
            seq.add_block(readout)  # dummy: no ADC
        else:
            seq.add_block(readout, adc, pp.make_label(type="SET", label="LIN", value=line))
        seq.add_block(spoiler, pp.scale_grad(encode, -1))  # rewind, spoil
        seq.add_block(fill)

    seq.set_definition("FOV", [fov, fov, slice_thickness])
    seq.set_definition("Matrix", [n_readout, n_lines, 1])
    seq.set_definition("Name", "gre2d")
    seq.set_definition("TE", te)
    seq.set_definition("TR", tr)
    return seq


def noise_scan(system, readout_bandwidth_hz=100e3, n_readouts=32, n_samples=256):
    seq = pp.Sequence(system)
    dwell = receive_dwell(system, readout_bandwidth_hz)
    adc = pp.make_adc(n_samples, dwell=dwell, system=system)
    noise = pp.make_label(type="SET", label="NOISE", value=True)
    for _ in range(n_readouts):
        seq.add_block(adc, noise)
    seq.set_definition("Name", "noise")
    return seq


class Gre2D(SequencePlugin):
    app = gre2d
    protocol = {UIParam.NY: IntParam("n_lines", range_min=32, range_max=512, range_incr=2)}

    def generate(self, system, protocol):
        args = protocol.arguments
        return [noise_scan(system), gre2d(system, **args)]
'''
(work / "sequences" / "my_gre.py").write_text(PLUGIN_SOURCE)

system = """[Limits]
B0: 3.0
max_grad: 40
grad_unit: mT/m
max_slew: 150
slew_unit: T/m/s
[Limits End]
"""
store = work / "designs"
console = virtual.Console(plugins=[work / "sequences"], limits=system, store=store)
listing = console.design("list", "my_gre")["reply"]
entries = parse_listing(listing[listing.index("[Protocol]") :])
values = {key: entry.value for key, entry in entries.items()}
values[UIParam.NY] = 64
generated = console.design("generate", "my_gre", format_values(values, entries))
scan, design = generated["scan"], generated["design"]

phantom = virtual.Phantom(
    [
        virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.065), t1=0.8, t2=0.08),
        virtual.Ellipse(
            (0.03, 0.01, 0.0), (0.015, 0.015), intensity=-0.5, t1=0.8, t2=0.08
        ),
        virtual.Ellipse(
            (-0.035, -0.015, 0.0), (0.01, 0.02), intensity=0.6, t1=1.5, t2=0.2
        ),
    ]
)
tissue = phantom.tissue(2e-3, field_t=3.0, coil=virtual.COILS["head8/head32"])
noise = virtual.ReceiveNoise.of_tissue(tissue, std=2e-6)
readouts = virtual.simulate(store / scan / design / "sequence.seq", tissue, noise=noise)
series = work / "series.h5"
virtual.record(series, scan, design, readouts)
# sphinx_gallery_end_ignore
# %%
# Simulated series
# ----------------
#
# The virtual scanner records the plugin of lesson 3 at 64 lines, on a
# phantom inside a 32-channel head array, with thermal noise correlated
# between the channels the way an array's is (the code is in the notebook).
# The stream opens with the 32 readouts of the noise scan, then the 64 lines;
# the dummies acquire nothing. Every readout carries 32 channels of 256
# samples, twice the matrix along the readout.
import ismrmrd

dataset = ismrmrd.Dataset(str(series), "dataset", create_if_needed=False)
first = dataset.read_acquisition(0)
print(f"{dataset.number_of_acquisitions()} readouts")
print(f"each: {first.data.shape[0]} channels x {first.data.shape[1]} samples")
dataset.close()

# %%
# Gadget chain
# ------------
#
# Three gadgets pulserver ships, in this order, each calling bartorch:
#
# 1. :class:`~pulserver.recon.Prewhiten` collects the noise readouts and
#    consumes them. At the first readout that is not noise it computes the
#    matrix :math:`W` that turns the channels' noise covariance
#    :math:`\Psi` into the identity, :math:`W \Psi W^H = I`
#    (:func:`bartorch.tools.whiten`), and from then on multiplies every
#    readout by it. After it, every channel carries noise of unit variance,
#    uncorrelated with the others, which is what a least-squares solver and
#    a root sum of squares assume.
# 2. :class:`~pulserver.recon.CompressChannels` projects the whitened
#    channels onto 8 virtual channels (:func:`bartorch.tools.cc`). The basis
#    comes from the readouts up to the centre of k-space, which it holds
#    until then; every later readout is projected as it arrives.
# 3. :class:`~pulserver.recon.RemoveReadoutOversampling` crops each readout
#    to the field of view, 128 samples.
#
# The order matters. Whitening comes first, so the compression ranks
# channels by signal over *white* noise; the crop comes after both, which
# act on all the samples.
#
# A custom gadget
# ---------------
#
# A gadget is a class with a ``__call__(acquisition, data)`` that returns
# the samples to hand on, or ``None`` to drop the readout. Here is one that
# changes nothing: it notes the shape of what passes, so you can put a copy
# after every stage and watch the chain work.
from pulserver import recon
from pulserver.mrd import AcquisitionFlag

seen = {}


class Watch(recon.Gadget):
    def __init__(self, stage):
        self.stage = stage

    def __call__(self, acquisition, data):  # noqa: ARG002
        shapes = seen.setdefault(self.stage, [])
        shapes.append(data.shape)
        return data


# %%
# The recon plugin
# ----------------
#
# The gadgets do the per-readout work; ``recon`` only estimates the coil
# maps with nlinv (:func:`bartorch.apps.nlinv_maps`) on the 8 virtual
# channels, and solves with ``pics``, as in lesson 7.
import time

import torch
from bartorch import apps, priors

timing = {}


class Pics(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[
                Watch("arrived"),
                recon.Prewhiten(required=True),
                Watch("whitened"),
                recon.CompressChannels(8),
                Watch("compressed"),
                recon.RemoveReadoutOversampling(),
                Watch("cropped"),
            ],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):  # noqa: ARG002
        start = time.perf_counter()
        kspace = torch.from_numpy(data.data.kspace)[:, None]  # (coils, z, y, x)
        maps = apps.nlinv_maps(kspace)
        image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.002))
        timing["recon"] = time.perf_counter() - start
        timing["buffer"] = data.data.kspace.shape, data.data.kspace.nbytes
        return recon.ReconResult(image.abs().squeeze(0).numpy())


outputs = Pics().run(str(series), store=str(store))
image = np.squeeze(
    next(output for output in outputs if isinstance(output, ismrmrd.Image)).data
)

for stage, shapes in seen.items():
    channels, samples = shapes[-1]
    print(f"{stage:>10}: {len(shapes):3d} readouts, {channels} x {samples}")

# %%
# Read it from the top. All 96 readouts arrive with 32 channels. The 32
# noise readouts never get past the prewhitening, which consumed them to
# estimate :math:`W`. The 64 lines leave the compression with 8 channels and
# the crop with 128 samples.
shape, size = timing["buffer"]
print(f"buffer recon receives: {shape}, {size / 1e6:.2f} MB")
print(f"recon after the last line: {timing['recon']:.2f} s")

# sphinx_gallery_start_ignore
from figure_style import PAGE_WIDTH

from pulserver.mrd import has_acquisition_flag


def correlation(samples):
    """Magnitude of the channel correlation coefficients, for display."""
    covariance = samples @ samples.conj().T / samples.shape[1]
    scale = np.sqrt(np.real(np.diag(covariance)))
    return np.abs(covariance / np.outer(scale, scale))


noise_samples = []
whitening = {}


class KeepNoise(recon.Gadget):
    def __call__(self, acquisition, data):
        if has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT"):
            noise_samples.append(np.array(data))
        return data


class KeepW(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[KeepNoise(), recon.Prewhiten()],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):  # noqa: ARG002
        whitening["W"] = context.noise.matrix
        return None


KeepW().run(str(series), store=str(store))
raw = np.concatenate(noise_samples, axis=1)
whitened = whitening["W"] @ raw

fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.36 * PAGE_WIDTH))
for ax, matrix, title in (
    (axes[0], correlation(raw), "noise, as received"),
    (axes[1], correlation(whitened), "noise, whitened"),
):
    ax.imshow(matrix, vmin=0, vmax=1, cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("channel")
axes[0].set_ylabel("channel")
axes[2].imshow(
    image, cmap="gray", aspect=2
)  # 64 lines over the same FOV as 128 samples
axes[2].set_title("image, 8 virtual channels")
axes[2].set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# Left, the correlation between the 32 channels' noise as the scanner sends
# it: neighbouring loops share noise through the sample they both see. In the
# middle, the same noise readouts after :math:`W`: the identity, each channel
# its own. Right, the image ``recon`` returns.
#
# The buffer ``recon`` receives holds 8 channels of 128 samples instead of
# 32 of 256, an eighth of the raw data, and it is filled while the scan is
# still running. On a long scan, or a time series that reconstructs a volume
# every TR, that is the difference between a reconstruction that keeps up
# with the scanner and one that does not.
#
# Exercise
# --------
#
# Move ``RemoveReadoutOversampling`` to the front of the chain and run again.
# What changes in the stages' shapes, and why would you still keep it last?
#
# Take-home
# ---------
#
# - Work that needs one readout at a time goes in gadgets, which run as the
#   readouts arrive; ``recon`` keeps what needs the whole slice: maps and the
#   solve.
# - Prewhitening needs noise readouts: that is why the sequence plays a
#   noise prescan.
# - Compress first in the chain, after whitening: everything downstream works
#   on 8 channels.
# - A gadget is a ``__call__`` that hands on samples or drops a readout;
#   use it to look inside the chain too.
#
# Task statement
# --------------
#
# .. code-block:: text
#
#    Write a pulserver recon plugin for the gre2d plugin of lesson 3 with
#    gadgets, in order: Prewhiten(required=True) on the noise prescan,
#    CompressChannels(8), RemoveReadoutOversampling(); trigger on
#    LAST_IN_SLICE. In recon, estimate maps with bartorch.apps.nlinv_maps and
#    solve with bartorch.apps.pics and a wavelet prior. Show the shape after
#    each gadget with a pass-through gadget, the channel noise correlation
#    before and after whitening, and the size of the buffer recon receives.
