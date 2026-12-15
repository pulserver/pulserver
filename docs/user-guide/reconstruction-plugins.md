# Writing a reconstruction plugin

A recon plugin is a file, `<name>.py` in a proxy `--plugins` directory,
holding a {class}`~pulserver.recon.ReconPlugin` subclass and a module-level
`PLUGIN` instance. This one runs `pics` on ESPIRiT maps:

```python
# recon/gre.py
import bartorch.tools as bt
import torch

from bartorch import apps, priors
from pulserver import recon


class Pics(recon.ReconPlugin):
    def recon(self, context, branch, data):
        kspace = torch.from_numpy(data.data.kspace)  # (coils, y, x)
        maps = bt.ecalib(kspace, maps=1)
        image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
        return recon.ReconResult(image.abs().numpy())


PLUGIN = Pics()
```

`data` is one reconstruction unit, a {class}`~pulserver.recon.ReconData`.
`data.data.kspace` is `(coils, ..., readout)`, with axes named by
`data.data.axes`. Readouts are placed by their echo and their encoding
counters ({ref}`reconstruction-placement`), which a sequence sets with
{class}`pypulseqpp.sequences.Labels` or `pp.make_label`. A readout placed over
another raises a warning.

The proxy runs the plugin in one worker per series, on an enriched stream
({doc}`../explanations/reconstruction-session`). The client's config names the
plugin, independently of the sequence plugin. Extra packages go in the
{ref}`site-packages`.

## Reconstruction units

A unit is the readouts reconstructed together
({doc}`../explanations/reconstruction`). It closes when its branch's `triggers`
flag has arrived at every position along its `axes` and `merge` counters;
`recon` is then called once ({ref}`reconstruction-units`).

With `recon_in_worker = True`, `recon` runs in a worker thread, one unit at a
time in closing order, while later readouts keep arriving. At most
`RECON_BACKLOG` closed units wait. An exception in `recon` stops the stream
there and drops the units behind it.

| Argument | Sets |
| --- | --- |
| `gadgets` | {class}`~pulserver.recon.Gadget` steps run over each readout before it is placed |
| `triggers` | `{branch: flag}`: the {class}`~pulserver.mrd.AcquisitionFlag` closing a unit, combined with `\|`. The first branch receives every readout not routed elsewhere. `{"imaging": LAST_IN_MEASUREMENT}` by default |
| `axes` | Counters that become axes of a unit instead of separating units |
| `merge` | Counters whose readouts fill one k-space, such as the echo-train position (`contrast`, `ECO`); the unit waits for its flag at each value |
| `require_flags`, `reject_flags` | Flags an acquisition must all carry; flags any one of which excludes it |
| `buffered` | `False`: readouts are not placed; read `data.acquisitions`; a unit closes at its first flag |

`recon` receives the unit as a {class}`~pulserver.recon.ReconData`:

| Attribute | Holds |
| --- | --- |
| `data` | Imaging k-space, a {class}`~pulserver.recon.ReconBuffer`, or `None` |
| `ref` | Calibration k-space, laid out as `data` but only over the lines it covers, from `ref.origin` on the grid of `data`; or `None` |
| `counters` | Image counters not in `axes`, by MRD name |
| `waveforms` | Waveforms received since the previous unit closed |
| `acquisitions` | Every readout of the unit, in arrival order |

`IS_PARALLEL_CALIBRATION` readouts go to `ref`,
`IS_PARALLEL_CALIBRATION_AND_IMAGING` to both, `IS_PHASECORR_DATA` to neither
unless also calibration.

## Plugin hooks

The runtime calls three hooks over one stream:

| Hook | Called |
| --- | --- |
| {meth}`~pulserver.recon.ReconPlugin.startup` | once, before any acquisition |
| {meth}`~pulserver.recon.ReconPlugin.recon` | for each unit, as it closes |
| {meth}`~pulserver.recon.ReconPlugin.finish` | once, after the last unit |

Only `recon` is required. {meth}`~pulserver.recon.ReconPlugin.receive`, not
overridden, filters each acquisition by flags, runs the gadgets, adds it to
the unit of the branch {meth}`~pulserver.recon.ReconPlugin.branch_for` names,
and calls `recon` on closed units. Noise readouts get no branch; navigators
get none unless `triggers` declares `"navigator"`; the rest go to the first
branch.

```pycon
>>> import numpy as np
>>> import bartorch as bt
>>> import torch
>>> import pulserver.mrd as mrd
>>> import pulserver.recon as recon
>>> class DropNoise(recon.Gadget):
...     def __call__(self, acquisition, data):
...         noise = mrd.has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT")
...         return None if noise else data
>>> class RootSumOfSquares(recon.ReconPlugin):
...     def __init__(self):
...         super().__init__(
...             gadgets=[DropNoise()],
...             triggers={"imaging": mrd.AcquisitionFlag.LAST_IN_SLICE},
...         )
...     def recon(self, context, branch, data):
...         kspace = torch.from_numpy(data.data.kspace)
...         image = bt.ifft(kspace, axes=(-2, -1))
...         return recon.ReconResult(bt.rss(image, axes=0))
>>> PLUGIN = RootSumOfSquares()

```

A {class}`~pulserver.recon.ReconResult` becomes an MRD image; the plugin
builds no header. The field of view is the unit's encoding space; position,
orientation and physiology stamps come from `data.data.reference`, the
readout nearest the k-space centre; the time stamp is the unit's earliest.
`reference=<acquisition>` overrides the geometry source. The array is stored as
returned, `float32` or `complex64`, unscaled. `dicom=True` sends DICOM
({ref}`dicom-pixel-values`).

Each series runs its own copy of `PLUGIN`
({meth}`~pulserver.recon.ReconPlugin.spawn`); hooks reach gadgets through
`self.gadget(kind)`. `context.exam`, an {class}`~pulserver.recon.ExamCache`,
is shared across an exam; values reach the next series pickled, without their
`cleanup`. `context.device` is the series' GPU, such as `"cuda:0"`, or `None`.
A child process started with `spawn` can run only functions from importable
modules, not from the plugin file.

## Readout gadgets

Two gadgets bring readouts to the reconstruction matrix, in this order.
{class}`~pulserver.recon.AsymmetricEcho` zero-fills a partial echo to be
symmetric about `center_sample` and marks the zeros discarded.
{class}`~pulserver.recon.RemoveReadoutOversampling` crops to the readout field
of view. A gadget states the echo it returns through `center_sample`,
`discard_pre` and `discard_post` of its (copied) acquisition:

```pycon
>>> import ismrmrd
>>> acquisition = ismrmrd.Acquisition()
>>> acquisition.resize(5, 2)
>>> acquisition.center_sample = 1
>>> full = recon.AsymmetricEcho()(acquisition, np.ones((2, 5), dtype=np.complex64))
>>> full.shape[-1], acquisition.discard_pre, acquisition.center_sample
(8, 3, 4)

```

## Non-Cartesian data

A buffer holds the trajectory beside the k-space: k along the logical x, y
and z axes, in 1/m. {meth}`~pulserver.recon.ReconBuffer.grid_trajectory`
returns it in the grid units `bartorch.linop.NUFFT` takes, coils as a batch
axis:

```python
import torch

from bartorch.linop import NUFFT

buffer = data.data
nufft = NUFFT(
    torch.from_numpy(buffer.grid_trajectory()),
    image_shape=(buffer.coils, *buffer.image_shape),
)
coil_images = nufft.adjoint(torch.from_numpy(buffer.kspace))
```

Partitions of a stack of spokes or spirals are placed by
`kspace_encode_step_2` and carry no kz. Partition `p` of `n` is kz encode
`p - n // 2`. With that kz the stack is one 3D encoding, which
`bartorch.linop.NoncartesianSense` decouples by an FFT along the partitions
when they share the in-plane trajectory. `pics_noncart` fits the maps once in
3D and solves the volume at once.

## Coil sensitivities, noise and compression

{func}`~pulserver.recon.coil_maps` returns a unit's coil sensitivities, a
complex torch tensor `(coils, [z,] y, x)` on the host, estimated from
`data.ref` by the function passed, or taken from the stream or the exam
({doc}`../developer-guide/internals/calibration`).
{class}`~pulserver.recon.Prewhiten` is a gadget,
{class}`~pulserver.recon.CoilCompression` a step called from `recon`, and
{class}`~pulserver.recon.CompressChannels` a gadget that compresses readouts
on arrival. All compute with bartorch.

```python
# recon/gre.py
import torch

from bartorch import apps, priors
from pulserver import mrd, recon


class Pics(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[
                recon.Prewhiten(),
                recon.AsymmetricEcho(),
                recon.RemoveReadoutOversampling(),
            ],
            triggers={"imaging": mrd.AcquisitionFlag.LAST_IN_SLICE},
        )
        self.compression = recon.CoilCompression(6)

    def recon(self, context, branch, data):
        data = self.compression(context, data)
        maps = recon.coil_maps(context, data, estimate=apps.nlinv_maps)
        if data.data is None:  # a unit of calibration readouts only
            return None
        kspace = torch.from_numpy(data.data.kspace)
        image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
        return recon.ReconResult(image.abs().numpy())


PLUGIN = Pics()
```

`Prewhiten` whitens every readout with the stream's noise readouts, or the
exam's noise covariance. Without either it passes readouts unchanged and warns
once; `Prewhiten(required=True)` raises.

`CoilCompression(n)` keeps `n` virtual channels, with one basis per slice
location from its first unit's calibration (or imaging) k-space;
`by_slice=False` keeps one basis per stream. Compress before requesting maps.

`CompressChannels(n)` goes after `Prewhiten` and before `AsymmetricEcho`. Its
basis comes from:

- the leading calibration readouts of the first contrast, held until the first
  imaging readout;
- otherwise, for Cartesian scans, the readouts up to the k-space centre line;
- otherwise, with `leading=m`, the first `m` readouts. Without it a
  non-Cartesian scan passes unchanged, for a `CoilCompression` step.

Navigator and phase-reference readouts are projected with their neighbours.
`batch=b` projects up to `b` readouts at once on `context.device`.

## Per-series memoization

{meth}`~pulserver.recon.ReconContext.memoized` computes a value once per
stream and key, such as a slice's coil maps, a density compensation or an
encoding's largest eigenvalue. The key names what the value depends on:

```python
def recon(self, context, branch, data):
    location = (data.counters.get("slice", 0), data.counters.get("set", 0))
    maps = context.memoized(
        ("maps", *location), lambda: estimate(data), what="coil maps"
    )
```

`what` logs the computation once at `INFO` with its time.

`apps.pics` computes where the maps are. An encoding built with
`device=context.device`, such as {func}`bartorch.linop.CartesianSense`, runs on
the GPU and streams k-space, maps and solver vectors from the host one coil at
a time. Non-Cartesian `apps.pics` computes where the trajectory is.

A calibration unit (`data.data` is `None`) stores maps for its slice. A
calibration series leaves maps to the exam through
`context.coil_sensitivities`; a noise series leaves its whitening with
{meth}`~pulserver.recon.Prewhiten.publish`:

```python
class Calibration(recon.ReconPlugin):
    def recon(self, context, branch, data):
        recon.coil_maps(context, data, estimate=apps.nlinv_maps)
        context.coil_sensitivities = context.coil_maps[data.counters["slice"]]


class Noise(recon.ReconPlugin):
    def __init__(self):
        super().__init__(gadgets=[recon.Prewhiten()])

    def recon(self, context, branch, data):
        return None

    def finish(self, context):
        self.gadget(recon.Prewhiten).publish()
```

A later series receives the exam's maps where they apply; otherwise
{class}`~pulserver.recon.MissingCalibration` names each source and why it
failed, and the client shows it. `required=False` returns `None`.

## DICOM output

`dicom=True` stores pixels as 16-bit integers under one rescale per series,
set with `RescaleSlope` and `RescaleIntercept` ({ref}`dicom-pixel-values`):

```python
return recon.ReconResult(
    image,
    dicom=True,
    attributes={"RescaleSlope": 1e-4, "RescaleIntercept": 0.0},
)
```

A plot reaches the scanner as an RGB secondary capture, a `(y, x, 3)` array
of 0 to 255, drawn from a matplotlib figure by `figure_rgb`:

```python
return recon.ReconResult(
    recon.figure_rgb(figure),
    image_type="rgb",
    series_index=10,
    dicom=True,
    attributes={"SeriesDescription": "T1 fit"},
)
```

## Recon parameters

A sequence passes values to its reconstruction with
{func}`pulserver.design.recon_parameters`. The proxy copies each into the MRD
header as a user parameter string of the same name:

```python
from pulserver import mrd

anatomy = int(float(mrd.user_parameter(context.header, "QsmAnatomy", 0)))
```

The shipped reconstructions read `QsmAnatomy` (`qsm`), `KSpaceFilter`,
`GradientUnwarp`, `IntensityCorrection` and `IntensityCorrectionLevels`
({ref}`shipped-reconstructions`).

## Diffusion tables

{func}`pulserver.mrd.diffusion_table` returns the design's table from the
header: per volume, the b-value in s/mm² and the unit direction along the
logical readout, phase and slice axes (zero at b = 0). Row `i` is
`repetition` `i`:

```python
from pulserver import mrd

b, g = mrd.diffusion_table(context.header)
```

DICOM results state `DiffusionBValue`, `DiffusionGradientOrientation` (in
the patient frame) and `DiffusionDirectionality`, which dcm2niix turns into
`.bval` and `.bvec` and MRtrix reads directly.

`epi_2d` and `epi_3d` also send, per slice, a trace-weighted image of each
shell above b = 0, the geometric mean of its directions (series
`TRACE_SERIES`), and the ADC map of a log-linear fit (series `ADC_SERIES`, in
`ADC_UNIT` mm²/s).

## Logging

Log with `logging.getLogger(__name__)`. Under the proxy, output goes to
`--logfile`, stamped with time, process ID, level and logger.

(offline-reconstruction)=
## Offline reconstruction

{meth}`~pulserver.recon.ReconPlugin.run` reconstructs an ISMRMRD HDF5 file
in the calling process. A file saved by `--save-data` is already enriched. A
raw file, such as `pulserver scan --mrd raw.h5` writes, is enriched first from
its design, found in a store or given as its sequence file:

```python
images = PLUGIN.run("raw.h5", store="designs")
images = PLUGIN.run("raw.h5", design="designs/scan/9c74a8aa28527cf231/sequence.seq")
```

`pulserver replay` does the same from the command line
({ref}`series-replay`).

Calling the plugin on an {class}`~pulserver.mrd.AcquisitionBucket` runs all
hooks and returns the last output. The header needs only the encoded space and
the receiver channels:

```pycon
>>> from types import SimpleNamespace
>>> matrix = SimpleNamespace(matrixSize=SimpleNamespace(x=8, y=4, z=1))
>>> header = SimpleNamespace(
...     encoding=[SimpleNamespace(encodedSpace=matrix, reconSpace=matrix)],
...     acquisitionSystemInformation=SimpleNamespace(receiverChannels=2),
... )
>>> bucket = mrd.AcquisitionBucket.from_arrays(
...     np.ones((4, 2, 8), dtype=np.complex64),
...     labels={"kspace_encode_step_1": np.arange(4)},
... )
>>> result = PLUGIN(bucket, recon.ReconContext.offline(header))
>>> tuple(result.data.shape)
(4, 8)

```

## Shipped reconstructions

The shipped plugins are listed in {doc}`../api/zoo`; a client names one, such
as `pics_noncart`, with no file.

Each corrects every image in three steps, in this order. A recon parameter of
0, `off`, `false` or `no` turns a step off; any other number, `on`, `true` or
`yes` turns it on; otherwise the plugin argument decides (default on).

| Correction | Recon parameter | Argument |
| --- | --- | --- |
| Fermi filter | `KSpaceFilter` | `kspace_filter` |
| Gradient nonlinearity | `GradientUnwarp` | `gradient_unwarp` |
| Receive-field (N4) intensity correction | `IntensityCorrection` | `intensity_correction` |

`IntensityCorrectionLevels` sets the receive-field fitting levels. For vial
phantoms whose intensity ratios matter, use 2, or `IntensityCorrection` 0:

```python
from pulserver.design import recon_parameters

recon_parameters(seq, IntensityCorrectionLevels=2)
```

A site turns a step off with the plugin argument:

```python
from pulserver.recon.handlers.pics import PicsRecon

PLUGIN = PicsRecon(intensity_correction=False)
```

Methods: {doc}`../developer-guide/internals/shipped-recons`.

## See also

* {doc}`../explanations/reconstruction`: units, images and the calibration context.
* {doc}`../api/recon`: the plugin interface.
* {doc}`../api/mrd`: acquisitions, flags, counters and images.