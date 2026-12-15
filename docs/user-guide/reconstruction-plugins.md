# Writing a reconstruction plugin

A reconstruction plugin is a file, `<name>.py` in a `--plugins` directory of the
reconstruction proxy, holding a {class}`~pulserver.recon.ReconPlugin` subclass
and a module-level `PLUGIN` instance. This one is `bart pics` on ESPIRiT maps:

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

`data` is the {class}`~pulserver.recon.ReconData` of one reconstruction unit,
and `data.data` its k-space, `(coils, ..., readout)`, with the axes
`data.data.axes` names. Readouts are placed by their echo along the readout and
by their encoding counters along the encoded axes ({ref}`reconstruction-placement`); a
sequence sets the counters with {class}`pypulseqpp.sequences.Labels` or
`pp.make_label` as in PyPulseq, and a readout placed over another raises a
warning.

The proxy runs the plugin in a worker process, one per series, over an MRD
stream enriched from the sequence's design
({doc}`../explanations/reconstruction-session`). The client names the plugin of
a series in its config ({doc}`../developer-guide/internals/reconstruction-client`), independently of the
scanner-sequence plugin the series was played from. Packages a plugin needs
beyond the managed environment are installed as described in
{ref}`site-packages`.

## Reconstruction units

A reconstruction unit is the set of readouts reconstructed together
({doc}`../explanations/reconstruction`): those of one branch and one encoding
space that share their slice, contrast, cardiac phase, repetition, set and
average counters. A counter named in `axes` becomes an axis of the unit's
k-space instead, so that the echoes or averages of an image are one unit. A unit
closes when the flag `triggers` names for its branch has arrived at every
position along its `axes` and `merge` counters, and `recon` is called with it
once. The rules are specified in
{ref}`reconstruction-units`.

A plugin that sets `recon_in_worker = True` has `recon` run in one worker
thread, a unit at a time in the order the units closed, while the readouts that
follow run through the gadgets and into their units. At most `RECON_BACKLOG`
closed units wait for the worker. An exception raised in `recon` stops the
stream where that unit's output would have left, and the units behind it are
dropped.

| Argument | Sets |
| --- | --- |
| `gadgets` | {class}`~pulserver.recon.Gadget` steps run over each readout before it is placed |
| `triggers` | `{branch: flag}`, the {class}`~pulserver.mrd.AcquisitionFlag` closing a unit of the branch, several combined with `\|`. The first branch receives every readout `branch_for` does not route elsewhere. `{"imaging": LAST_IN_MEASUREMENT}` by default |
| `axes` | The counters that are axes of a unit instead of separating units |
| `merge` | The counters that neither separate units nor are axes: a unit waits for its closing flag at each of their values, and their readouts fill one k-space, as the place in an echo train or an inversion shot (`contrast`, `ECO`) does |
| `require_flags`, `reject_flags` | The flags an acquisition must all carry, and those any one of which excludes it |
| `buffered` | Whether readouts are placed in `data.data` and `data.ref`; with `False`, a plugin reads `data.acquisitions` and a unit closes at its first flag, whatever its `axes` |

`recon` receives the unit as a {class}`~pulserver.recon.ReconData`:

| Attribute | Holds |
| --- | --- |
| `data` | The k-space of the imaging readouts, a {class}`~pulserver.recon.ReconBuffer`, or `None` when the unit placed none |
| `ref` | The k-space of the parallel-imaging calibration readouts, laid out as `data` but holding only the phase-encode and partition lines its readouts cover, starting at `ref.origin` on the grid of `data`; `None` when the unit has none |
| `counters` | The unit's image counters not in `axes`, by MRD name |
| `waveforms` | The waveforms received since the previous unit closed |
| `acquisitions` | Every readout the unit received, in arrival order |

A readout flagged `IS_PARALLEL_CALIBRATION` is placed in `ref` only, one flagged
`IS_PARALLEL_CALIBRATION_AND_IMAGING` in both, and one flagged
`IS_PHASECORR_DATA` in neither unless it is also a calibration readout.

## Plugin hooks

The runtime calls three hooks over one stream:

| Hook | Called |
| --- | --- |
| {meth}`~pulserver.recon.ReconPlugin.startup` | once, before any acquisition |
| {meth}`~pulserver.recon.ReconPlugin.recon` | for each unit, as it closes |
| {meth}`~pulserver.recon.ReconPlugin.finish` | once, after the last unit |

Only `recon` has to be written. The runtime passes every acquisition to
{meth}`~pulserver.recon.ReconPlugin.receive`, which is not overridden: it
applies `require_flags` and `reject_flags`, runs the `gadgets` over the
readout, adds it to the unit of the branch
{meth}`~pulserver.recon.ReconPlugin.branch_for` names, and calls `recon` for
each unit that closes. `branch_for` returns no branch for a noise measurement,
nor for a navigator readout unless `triggers` declares a `"navigator"` branch;
every other readout belongs to the first branch `triggers` declares.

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

A {class}`~pulserver.recon.ReconResult` is packaged as an MRD image, so a
plugin builds no image header. The field of view is that of the unit's encoding
space, the position, orientation and physiology time stamps are those of the
unit's reference acquisition, `data.data.reference`, and the time stamp is the
earliest of the unit's acquisitions. `reference=<acquisition>` takes the
geometry from another acquisition. The MRD image holds the array as returned,
`float32` or `complex64`, with no scale applied. `dicom=True` sends the result
as DICOM instead ({ref}`dicom-pixel-values`).

Each series runs on its own copy of `PLUGIN`
({meth}`~pulserver.recon.ReconPlugin.spawn`), and a hook reaches its gadgets
through `self.gadget(kind)`. `context.exam`, an
{class}`~pulserver.recon.ExamCache`, is shared by the series of one exam, such
as for a coil calibration; under the proxy a stored value reaches the next
series pickled, as a copy without its `cleanup`. `context.device` is the GPU
the proxy gave the series, such as `"cuda:0"`, or `None`. The shipped plugins
keep a unit's k-space, maps and solver vectors on the host and build their
encoding on that device, which brings a coil at a time over as it applies. A
child process started with the `spawn` method runs functions from importable
modules, not from the plugin file.

## Readout gadgets

Readouts are placed by their echo along the readout and by their encoding
counters along the encoded axes, as {ref}`reconstruction-placement` specifies.
Two gadgets bring the readouts to the reconstruction matrix, run in this order.
{class}`~pulserver.recon.AsymmetricEcho` zero-fills a partial echo to the full
echo that is symmetric about its `center_sample`, and declares the zeros
discarded so that they are not placed.
{class}`~pulserver.recon.RemoveReadoutOversampling` crops a full echo to the
readout field of view of the reconstruction. A gadget states the echo of the
readout it returns by assigning `center_sample`, `discard_pre` and
`discard_post` of the acquisition it is given, which is a copy of the one the
stream delivered:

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

A buffer holds the trajectory of its samples beside the k-space, as the
acquisitions carry it: k along the sequence's x, y and z gradient axes, in 1/m.
{meth}`~pulserver.recon.ReconBuffer.grid_trajectory` returns it in the grid
units and layout `bartorch.linop.NUFFT` takes, with the coils of the buffer's
`kspace` as a batch axis of the image:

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

The partitions of a stack of spokes or spirals are placed by their
`kspace_encode_step_2` counter and carry no kz. Partition `p` of `n` is the kz
encode `p - n // 2` on the image grid: give the stack's trajectory that kz and
it is one three-dimensional encoding, which `bartorch.linop.NoncartesianSense`
decouples into in-plane transforms by an FFT along the partitions wherever
every partition shares the in-plane trajectory and its weights. The `pics_noncart`
plugin reconstructs a stack so: one fit of the maps to the low-resolution
centre of the stack's k-space in three dimensions, and one solve of the
volume.

## Coil sensitivities, noise and compression

{func}`~pulserver.recon.coil_maps` returns the coil sensitivities of a unit as
a complex torch tensor `(coils, [z,] y, x)` on the host. They are
estimated by the function the plugin passes, from the unit's calibration
k-space `data.ref`, or taken from the maps the stream or the exam holds
({doc}`../developer-guide/internals/calibration` states the order and the
conditions for reuse). {class}`~pulserver.recon.Prewhiten` is a gadget and
{class}`~pulserver.recon.CoilCompression` a step called from `recon`; all three
compute with bartorch. The gadget {class}`~pulserver.recon.CompressChannels`
compresses each readout as it arrives instead, from the calibration readouts
that lead the scan or, where it has none, from its readouts up to the
k-space centre line (Cartesian) or its first `leading` readouts
(non-Cartesian), so the buffers never hold the full set of channels.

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

`Prewhiten` consumes the noise readouts of the stream and whitens every other
readout with them, or with the noise covariance a noise series left in the
exam. Without either it passes readouts unchanged and logs a warning once;
`Prewhiten(required=True)` raises instead.

`CoilCompression(n)` keeps `n` virtual channels per slice location, with the
basis of the calibration k-space of the first unit of that location (its imaging
k-space where it has none), and projects every later unit of the location onto
it; `by_slice=False` keeps one basis for the stream. Compress a unit before
requesting its maps, so that they are estimated in the basis of the data they
are used with.

`CompressChannels(n)` compresses each readout as it arrives. Place it after
`Prewhiten` and before `AsymmetricEcho`.

- It holds the leading calibration readouts until the first imaging-only
  readout, estimates the basis from those of the first contrast, and gives them
  on projected. Navigator and odd/even phase-reference readouts are held and
  projected with the readouts around them.
- A Cartesian scan that opens without calibration holds its readouts up to the
  k-space centre line its header states and takes the basis from them.
- A non-Cartesian scan that opens without calibration passes unchanged, and a
  `CoilCompression` step in `recon` then compresses each unit;
  `CompressChannels(n, leading=m)` instead holds the first `m` readouts and
  takes the basis from them.
- `CompressChannels(n, batch=b)` projects up to `b` readouts together on
  `context.device`, in arrival order. A batch is flushed when it is full, at a
  readout that ends an image or a segment, and around navigator and
  phase-reference readouts, so that gadgets fitted from those see the readouts
  after them projected.

## Per-series memoization

What a series computes from its first units and reuses for the rest, such as the
coil maps of a slice, a trajectory's density compensation or the largest
eigenvalue of an encoding, is kept with
{meth}`~pulserver.recon.ReconContext.memoized`: the value is computed the first
time its key is asked for and returned from then on, for that stream only. The
key names what the value depends on, an array by a digest of its bytes:

```python
def recon(self, context, branch, data):
    location = (data.counters.get("slice", 0), data.counters.get("set", 0))
    maps = context.memoized(
        ("maps", *location), lambda: estimate(data), what="coil maps"
    )
```

With `what`, the computation is logged once at `INFO` with the time it took.

`apps.pics` computes where the maps are, here the host. An encoding built with
`device=context.device`, such as {func}`bartorch.linop.CartesianSense`, computes
on the GPU and takes the k-space, the maps and the solver's vectors from the
host a coil at a time, so the GPU never holds a whole multi-coil volume. Off the
grid, `apps.pics` builds its encoding where the trajectory is, so a trajectory
on `context.device` with the rest on the host does the same.

A calibration unit, whose `data.data` is `None`, stores its maps for its slice,
and the imaging units of that slice take them from the stream. A series that is
only a calibration leaves its maps to the exam by assigning
`context.coil_sensitivities`, and a noise series leaves its whitening with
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

A later series is given the exam's maps where the coil labels, whitening and
frame of reference equal its own, resliced onto its grid; otherwise
{class}`~pulserver.recon.MissingCalibration` is raised, naming the first field
that differs with both values, and the failure text the client receives carries
the message. `required=False` returns `None` instead of raising. The conditions
are specified in {doc}`../developer-guide/internals/calibration`.

## DICOM output

`ReconResult(..., dicom=True)` sends the result as DICOM. The pixels are stored
as 16-bit integers under one rescale mapping per DICOM series; the plugin states
the mapping with the `RescaleSlope` and `RescaleIntercept` attributes, and the
unstated case, the clipping rules and the orientation are specified in
{ref}`dicom-pixel-values`:

```python
return recon.ReconResult(
    image,
    dicom=True,
    attributes={"RescaleSlope": 1e-4, "RescaleIntercept": 0.0},
)
```

A plot, a fit or a report reaches the scanner as an RGB result: a `(y, x, 3)`
array of values from 0 to 255, which `figure_rgb` draws from a matplotlib
figure, stored as a DICOM secondary capture:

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

A sequence states values for its reconstruction with
{func}`pulserver.design.recon_parameters`, which writes each as a definition
and lists its name in the `ReconParameters` definition. The proxy copies every
listed definition into the MRD header as a user parameter string of the same
name, which the reconstruction reads:

```python
from pulserver import mrd

anatomy = int(float(mrd.user_parameter(context.header, "QsmAnatomy", 0)))
```

The shipped reconstructions read `QsmAnatomy` (`qsm`) and `KSpaceFilter`,
`GradientUnwarp`, `IntensityCorrection` and `IntensityCorrectionLevels` (all
of them; {ref}`shipped-reconstructions`).

## Diffusion tables

The proxy states the diffusion table a design names in the header's
`diffusion_table` user parameter string. {func}`pulserver.mrd.diffusion_table`
returns it as the b-value of each volume, in s/mm², and its unit direction
along the logical readout, phase and slice axes, zero where the b-value is
zero. Row `i` is the volume whose `repetition` counter is `i`:

```python
from pulserver import mrd

b, g = mrd.diffusion_table(context.header)
```

A DICOM result of a series with a table states the image's `DiffusionBValue`,
its `DiffusionGradientOrientation`, the direction turned into the patient frame
through the image's `read_dir`, `phase_dir` and `slice_dir`, and its
`DiffusionDirectionality`. These are the DICOM standard's own attributes, from
which dcm2niix writes the `.bval` and `.bvec` files FSL, DIPY and BIDS read, and
which MRtrix reads directly.

The `epi_2d` and `epi_3d` plugins also send, once a slice holds an image of every volume of
the table, a trace-weighted image of each shell above b = 0, the geometric mean
of its directions (series `TRACE_SERIES`, `DiffusionDirectionality`
`ISOTROPIC`), and the ADC map of the log-linear fit over the shells (series
`ADC_SERIES`, in units of `ADC_UNIT` mm²/s, with no b-value)
(`DiffusionMaps` in `src/pulserver/recon/_diffusion.py`).

## Logging

A plugin logs with the standard `logging` module, under a logger of its own
(`logging.getLogger(__name__)`). Under the proxy, what a plugin logs, prints or
warns is appended to the proxy's `--logfile`, each record stamped with its time,
process ID, level and logger name.

(offline-reconstruction)=
## Offline reconstruction

{meth}`~pulserver.recon.ReconPlugin.run` reconstructs an ISMRMRD HDF5 file in
the calling process, through the same hooks. A file the proxy's `--save-data`
keeps is enriched already and plays as it stands. A file recorded as the
scanner sends it, such as `pulserver scan --mrd raw.h5` writes, is enriched
first from the design it was played from, found in a design store or given as
its sequence file, with its manifest beside it; given a design, an enriched
file is still played as it stands, never enriched twice:

```python
images = PLUGIN.run("raw.h5", store="designs")
images = PLUGIN.run("raw.h5", design="designs/scan/9c74a8aa28527cf231/sequence.seq")
```

`pulserver replay` does the same from the command line
({ref}`series-replay`).

Calling the plugin on an {class}`~pulserver.mrd.AcquisitionBucket` runs
`startup`, passes every acquisition to `receive`, reconstructs the units still
open, runs `finish`, and returns the last output. A header need only describe
the encoded space and the receiver channels:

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

The shipped plugins are listed in {doc}`../api/zoo`. They are searched after
every `--plugins` directory, so a client can name one, such as `pics_noncart`,
without a file of its own, and a file of the same name replaces it.

Each shipped plugin corrects every image in three steps, in this order. A recon
parameter of 0, `off`, `false` or `no` turns its step off, and any other number,
`on`, `true` or `yes` on; without one, the plugin's argument decides, and every
argument defaults to on.

| Correction | Recon parameter | Argument |
| --- | --- | --- |
| Fermi filter | `KSpaceFilter` | `kspace_filter` |
| Gradient nonlinearity | `GradientUnwarp` | `gradient_unwarp` |
| Receive-field (N4) intensity correction | `IntensityCorrection` | `intensity_correction` |

`IntensityCorrectionLevels` states the fitting levels of the receive field. A
scan of a vial phantom whose intensity ratios are measured states 2, or
`IntensityCorrection` 0 to send the magnitude as solved:

```python
from pulserver.design import recon_parameters

recon_parameters(seq, IntensityCorrectionLevels=2)
```

A site turns a step off for a plugin with its argument:

```python
from pulserver.recon.handlers.pics import PicsRecon

PLUGIN = PicsRecon(intensity_correction=False)
```

The corrections and the method of each plugin are described in
{doc}`../developer-guide/internals/shipped-recons`.


## See also

* {doc}`../explanations/reconstruction`: units, images and the calibration context.
* {doc}`../explanations/reconstruction-session`: enrichment, workers and slots.
* {doc}`../api/recon`: the plugin interface.
* {doc}`../api/mrd`: acquisitions, flags, counters and images.