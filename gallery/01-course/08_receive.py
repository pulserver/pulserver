"""
======================================
8. Per-readout processing with gadgets
======================================

Readouts arrive one by one over the whole scan. A product reconstruction
whitens, compresses and crops each one as it arrives, so ``recon`` only
solves, on a much smaller buffer. In pulserver that work is the plugin's
**gadgets**. This lesson builds the chain for a 32-channel head coil.

**Learning objectives**

- Prewhiten every readout with the noise prescan of lesson 2.
- Compress 32 channels to 8 as readouts arrive.
- Write a gadget and see what each stage hands on.
- Keep ``recon`` to the solve.

Previous: :doc:`07_recon_plugin`. Last lesson; the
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

from pulserver.design import SequencePlugin, TypeInInt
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
    protocol = {
        UIParam.NY: TypeInInt(
            "n_lines", default=128, range_min=32, range_max=512, range_incr=2
        )
    }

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
noise = virtual.ReceiveNoise.from_tissue(tissue, std=2e-6)
readouts = virtual.simulate(store / scan / design / "sequence.seq", tissue, noise=noise)
series = work / "series.h5"
virtual.write_series(series, scan, design, readouts)
# sphinx_gallery_end_ignore

# %%
# Simulated series
# ----------------
#
# The plugin of lesson 3 at 64 lines, in a 32-channel head array with
# correlated noise. The stream holds 32 noise readouts, then 64 lines, each
# 32 channels of 256 samples.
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
# Three shipped gadgets, in order, each calling bartorch:
#
# 1. :class:`~pulserver.recon.Prewhiten` consumes the noise readouts and
#    computes :math:`W` with :math:`W \Psi W^H = I` for the noise
#    covariance :math:`\Psi` (``bartorch.tools.whiten``), then applies it
#    to every readout.
# 2. :class:`~pulserver.recon.CompressChannels` projects onto 8 virtual
#    channels (``bartorch.tools.cc``), with a basis from the readouts up
#    to the k-space centre.
# 3. :class:`~pulserver.recon.RemoveReadoutOversampling` crops to 128
#    samples.
#
# Whitening first, so compression ranks channels against white noise.
#
# A custom gadget
# ---------------
#
# A gadget's ``__call__(acquisition, data)`` returns the samples to hand on,
# or ``None``. This one only records the shape passing through:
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
# ``recon`` estimates coil maps (``bartorch.apps.nlinv_maps``) on the 8
# virtual channels and solves with ``pics``.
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


outputs = Pics().reconstruct_file(str(series), store=str(store))
image = np.squeeze(
    next(output for output in outputs if isinstance(output, ismrmrd.Image)).data
)

for stage, shapes in seen.items():
    channels, samples = shapes[-1]
    print(f"{stage:>10}: {len(shapes):3d} readouts, {channels} x {samples}")

# %%
# 96 readouts arrive with 32 channels. Prewhitening consumes the 32 noise
# readouts. The 64 lines leave with 8 channels and 128 samples.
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


KeepW().reconstruct_file(str(series), store=str(store))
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
# Left: noise correlation between neighbouring loops. Middle: after
# :math:`W`, the identity. Right: the image.
#
# ``recon`` receives an eighth of the raw data, filled during the scan. On a
# long scan or a time series, that decides whether the reconstruction keeps
# up.
#
# Exercise
# --------
#
# Move ``RemoveReadoutOversampling`` to the front. What changes, and why
# keep it last?
#

# %%
# Readout gadgets
# ---------------
#
#
# Two gadgets bring readouts to the reconstruction matrix, in this order.
# :class:`~pulserver.recon.ZeroFillAsymmetricEcho` zero-fills a partial echo to be
# symmetric about ``center_sample`` and marks the zeros discarded.
# :class:`~pulserver.recon.RemoveReadoutOversampling` crops to the readout field
# of view. A gadget states the echo it returns through ``center_sample``,
# ``discard_pre`` and ``discard_post`` of its (copied) acquisition:
#
# .. code-block:: pycon
#
#    >>> import ismrmrd
#    >>> from pulserver import recon
#    >>> acquisition = ismrmrd.Acquisition()
#    >>> acquisition.resize(5, 2)
#    >>> acquisition.center_sample = 1
#    >>> full = recon.ZeroFillAsymmetricEcho()(acquisition, np.ones((2, 5), dtype=np.complex64))
#    >>> full.shape[-1], acquisition.discard_pre, acquisition.center_sample
#    (8, 3, 4)
#
#
#

# %%
# Coil sensitivities, noise and compression
# -----------------------------------------
#
#
# :func:`~pulserver.recon.coil_maps` returns a unit's coil sensitivities, a
# complex torch tensor ``(coils, [z,] y, x)`` on the host, estimated from
# ``data.ref`` by the function passed, or taken from the stream or the exam
# (:doc:`/developer-guide/internals/calibration`).
# :class:`~pulserver.recon.Prewhiten` is a gadget,
# :class:`~pulserver.recon.CoilCompression` a step called from ``recon``, and
# :class:`~pulserver.recon.CompressChannels` a gadget that compresses readouts
# on arrival. All compute with bartorch.
#
# .. code-block:: python
#
#    # recon/gre.py
#    import torch
#
#    from bartorch import apps, priors
#    from pulserver import mrd, recon
#
#
#    class Pics(recon.ReconPlugin):
#        def __init__(self):
#            super().__init__(
#                gadgets=[
#                    recon.Prewhiten(),
#                    recon.ZeroFillAsymmetricEcho(),
#                    recon.RemoveReadoutOversampling(),
#                ],
#                triggers={"imaging": mrd.AcquisitionFlag.LAST_IN_SLICE},
#            )
#            self.compression = recon.CoilCompression(6)
#
#        def recon(self, context, branch, data):
#            data = self.compression(context, data)
#            maps = recon.coil_maps(context, data, estimate=apps.nlinv_maps)
#            if data.data is None:  # a unit of calibration readouts only
#                return None
#            kspace = torch.from_numpy(data.data.kspace)
#            image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
#            return recon.ReconResult(image.abs().numpy())
#
#
#    PLUGIN = Pics()
#
#
# ``Prewhiten`` whitens every readout with the stream's noise readouts, or the
# exam's noise covariance. Without either it passes readouts unchanged and warns
# once; ``Prewhiten(required=True)`` raises.
#
# ``CoilCompression(n)`` keeps ``n`` virtual channels, with one basis per slice
# location from its first unit's calibration (or imaging) k-space;
# ``by_slice=False`` keeps one basis per stream. Compress before requesting maps.
#
# ``CompressChannels(n)`` goes after ``Prewhiten`` and before ``ZeroFillAsymmetricEcho``. Its
# basis comes from:
#
# - the leading calibration readouts of the first contrast, held until the first
#   imaging readout;
# - otherwise, for Cartesian scans, the readouts up to the k-space centre line;
# - otherwise, with ``leading=m``, the first ``m`` readouts. Without it a
#   non-Cartesian scan passes unchanged, for a ``CoilCompression`` step.
#
# Navigator and phase-reference readouts are projected with their neighbours.
# ``batch=b`` projects up to ``b`` readouts at once on ``context.device``.
#

# %%
# Per-series memoization
# ----------------------
#
#
# :meth:`~pulserver.recon.ReconContext.memoized` computes a value once per
# stream and key, such as a slice's coil maps, a density compensation or an
# encoding's largest eigenvalue. The key names what the value depends on:
#
# .. code-block:: python
#
#    def recon(self, context, branch, data):
#        location = (data.counters.get("slice", 0), data.counters.get("set", 0))
#        maps = context.memoized(
#            ("maps", *location), lambda: estimate(data), what="coil maps"
#        )
#
#
# ``what`` logs the computation once at ``INFO`` with its time.
#
# ``apps.pics`` computes where the maps are. An encoding built with
# ``device=context.device``, such as ``bartorch.linop.CartesianSense``, runs on the
# GPU with the data kept on the host.
#
# A calibration unit (``data.data`` is ``None``) stores maps for its slice. A
# calibration series leaves maps to the exam through
# ``context.coil_sensitivities``; a noise series leaves its whitening with
# :meth:`~pulserver.recon.Prewhiten.publish`:
#
# .. code-block:: python
#
#    class Calibration(recon.ReconPlugin):
#        def recon(self, context, branch, data):
#            recon.coil_maps(context, data, estimate=apps.nlinv_maps)
#            context.coil_sensitivities = context.coil_maps[data.counters["slice"]]
#
#
#    class Noise(recon.ReconPlugin):
#        def __init__(self):
#            super().__init__(gadgets=[recon.Prewhiten()])
#
#        def recon(self, context, branch, data):
#            return None
#
#        def finish(self, context):
#            self.gadget(recon.Prewhiten).publish()
#
#
# A later series receives the exam's maps where they apply; otherwise
# :class:`~pulserver.recon.MissingCalibration` names each source and why it
# failed, and the client shows it. ``required=False`` returns ``None``.

# %%
# Exam images, encoding spaces and labels
# ---------------------------------------
#
# A calibration series stores an image under the exam as an
# :class:`~pulserver.recon.ExamImage` (a B1 map, say) with the geometry it was
# measured on. A later series reads it resampled onto its own grid with
# ``context.b1_map.resample_to_unit(context, data)``, from the two geometries
# alone and without registration.
#
# :class:`~pulserver.mrd.EncodingSpace` describes the buffer layout of one
# encoding space of the MRD header, and
# :func:`~pulserver.mrd.acquisition_label` reads one label of an acquisition by
# its MRD field name, the way a gadget does:
#
# .. code-block:: pycon
#
#    >>> import pulserver.mrd as mrd
#    >>> space = mrd.EncodingSpace(
#    ...     index=0, coils=4, readout=64, phase_encodes=32, partitions=1,
#    ...     loops=("slice",), loop_sizes=(2,), recon_matrix=(32, 32),
#    ... )
#    >>> space.shape
#    (4, 2, 32, 64)

# %%
# Take-home
# ---------
#
# - Per-readout work goes in gadgets; ``recon`` keeps maps and the solve.
# - Prewhitening needs the noise prescan.
# - Compress right after whitening, so everything downstream has 8 channels.
# - A gadget hands on samples or drops a readout.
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
