# Reconstruction plugins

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
by their encoding counters along the encoded axes ({ref}`readout-placement`); a
sequence sets the counters with {class}`pypulseqpp.sequences.Labels` or
`pp.make_label` as in PyPulseq, and a readout placed over another raises a
warning.

The proxy runs the plugin in a worker process, one per series, over an MRD
stream enriched from the sequence's design
({doc}`../explanations/reconstruction-session`). The client names the plugin of
a series in its config ({doc}`reconstruction-client`), independently of the
scanner-sequence plugin the series was played from.

## Site dependencies

A site library holds packages outside the environment managed by an installer.
`PULSERVER_SITE_PACKAGES` names this directory. A scanner installer may configure
it through a Python startup hook; `pulserver site path` prints the active path.
The library precedes the managed packages and is available to sequence plugins,
reconstruction workers, offline replay and Python subprocesses using that
interpreter. Restart design/reconstruction services after changing packages;
already imported modules retain their code.

Install local wheels with the interpreter that will run them:

```bash
pulserver site --root /path/to/site/lib install ./my_qsm-1.2-py3-none-any.whl
```

This uses pip with `--target`, `--no-index`, `--no-deps` and `--upgrade`.
Private wheels need no package index. Download or build dependencies as wheels
and install them explicitly; the command does not replace the managed
environment. A package can also be copied into the library, or installed with
`python -m pip install --target /path/to/site/lib --no-deps package.whl`.
Wheel hashes and the installation's Python ABI are recorded by `site install`;
a direct pip install or source copy does not create that record.

A plugin declares requirements as a module-level literal tuple or list:

```python
REQUIRES = ("my-qsm>=1.2",)
REQUIRES_IMPORTS = ("my_qsm._core", "my_qsm._cuda")
```

Both plugin loaders check `REQUIRES` before executing the plugin. Installed
versions, transitive requirements, extras and environment markers are checked;
direct URL requirements belong to the installation command, not this declaration.
A source-only package needs distribution metadata for a version requirement.
`REQUIRES_IMPORTS` is an explicit preflight list, not a request to import GPU
libraries in the design server. Run this on each computer that runs the plugin,
before scanning:

```bash
pulserver site check --plugin /path/to/recon50.py
```

The check resolves requirements and imports each `REQUIRES_IMPORTS` module.
`--import MODULE` adds an import probe. This can detect missing native libraries
and extension import failures; it does not exercise CUDA kernels. Run the
package's GPU self-test on the reconstruction computer as well.

C++/CUDA wheels must match the running Python ABI, architecture, system-library
requirements and GPU runtime/device support. pip checks wheel platform tags;
those tags do not establish PyTorch/CUDA binary compatibility. The site installer
records the Torch build for native wheels and refuses a recorded library after
its Python ABI, architecture or Torch build changes. Use an empty library and
compatible wheels for an upgraded environment. Bundled shared libraries must be
loadable by the wheel's own paths (for example an ELF `$ORIGIN` RPATH).

Declared dependencies enter the sequence design identity and manifest.
Reconstruction results carry `PulserverReconstructionManifest` and the JSON
`PulserverReconstructionDependencies` in MRD image attributes. The same JSON is
saved under `manifests/` beside the site library, or `PULSERVER_PROVENANCE_DIR`
when set. It identifies the plugin source, resolved package versions, runtime,
measurement, installed site-package versions and recorded wheel hashes. Site
packages are recorded even when a plugin has no hard requirements, covering
optional backends. Optional backends that a plugin can skip
should not be hard requirements.

## Reconstruction units

A reconstruction unit is the set of readouts reconstructed together
({doc}`../explanations/reconstruction`): those of one branch and one encoding
space that share their slice, contrast, cardiac phase, repetition, set and
average counters. The `segment` and user counters do not separate units. A
counter named in `axes` becomes an axis of the unit's k-space instead, so that
the echoes or averages of an image are one unit.

A unit closes when the flag `triggers` names for its branch has arrived at every
position along its `axes` and `merge` counters, and `recon` is called with it
once. The unit is released when `recon` returns, so a series holds only the
units open at once and those waiting to be reconstructed, and a plugin that
needs the data of an earlier unit keeps the parts it needs. A unit still open
at the last readout of the measurement (`LAST_IN_MEASUREMENT`) or at the end
of the stream is reconstructed then, under its own branch, in the order the
units opened.

A plugin that sets `recon_in_worker = True` has `recon` run in one worker
thread, a unit at a time in the order the units closed, while the readouts
that follow run through the gadgets and into their units. The outputs leave in
that order, with the next readout received or at the end of the stream, which
waits for every unit. At most `RECON_BACKLOG` closed units wait for the worker;
one closing beyond them waits for the oldest. An exception raised in `recon`
stops the stream where that unit's output would have left, and the units
behind it are dropped.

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
...         image = np.fft.fftshift(np.fft.ifft2(data.data.kspace))
...         return recon.ReconResult(np.sqrt(np.sum(np.abs(image) ** 2, axis=0)))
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

(readout-placement)=
## Readout placement

A readout of a Cartesian encoding space is placed so that its echo,
`center_sample`, lies at sample `N // 2` of the readout axis, the samples from
`discard_pre` to `number_of_samples - discard_post` being the ones copied. The
counter of a line is placed at `counter - center + extent // 2` along the
encoded axis, `center` being the counter of the k-space centre in the header's
encoding limits, so the counters of a partial-Fourier or undersampled scan
need not start at 0. A readout or a line that falls outside the buffer raises a
`ValueError`. `data.data.readout` is the first and last sample placed.

Two gadgets bring the readouts to the reconstruction matrix, run in this order.
{class}`~pulserver.recon.AsymmetricEcho` zero-fills a partial echo to the full
echo that is symmetric about its `center_sample`, and declares the zeros
discarded so that they are not placed.
{class}`~pulserver.recon.RemoveReadoutOversampling` crops a full echo to the
readout field of view of the reconstruction, the ratio of the header's encoded
to reconstructed field of view along the readout. A gadget states the echo of
the readout it returns by assigning `center_sample`, `discard_pre` and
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

The placement and the image headers are specified in
{doc}`../developer-guide/internals/reconstruction-proxy`.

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
every partition shares the in-plane trajectory and its weights. The `nufft`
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
`Prewhiten(required=True)` raises instead. `CoilCompression(n)` keeps `n`
virtual channels per slice location, with the basis of the calibration
k-space of the first unit of that location (its imaging k-space where it has
none), and projects every later unit of the location onto it;
`by_slice=False` keeps one basis for the stream. Compress a unit before requesting its maps,
so that they are estimated in the basis of the data they are used with.
`CompressChannels(n)`, placed after `Prewhiten` and before `AsymmetricEcho`,
holds the leading calibration readouts until the first imaging-only readout,
estimates the basis from those of the first contrast, and gives them on
projected. Navigator and odd/even phase-reference readouts are held and
projected with the readouts around them. A Cartesian scan that opens without
calibration holds its readouts up to the k-space centre line its header
states, and they give the basis; a non-Cartesian one passes unchanged, and a
`CoilCompression` step in `recon` then compresses each unit.
`CompressChannels(n, leading=m)` holds the first `m` readouts of a
non-Cartesian scan that opens without calibration instead and takes the basis
from them, as the `nufft` plugin does, every shot crossing the k-space centre.
`CompressChannels(n, batch=b)` holds up to `b` readouts after the basis and
projects them together on the reconstruction's device (`context.device`), in
the order they arrived and onto the channels one at a time gives. A batch is
given on when full, at a readout that ends an image or a segment, and at a
navigator or phase-reference readout and the readout after it, so the
readouts after it are projected through the grid a later gadget fits from it,
as the `epi` plugin's read-gradient delay.

## Calibration computed once per series

What a series computes from its first units and reuses for the rest, the coil
maps of a slice, a trajectory's density compensation, the largest eigenvalue
of an encoding, is kept with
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
The `nufft` handler keeps coil sensitivities as their k-space kernels on the
grid they were fitted on, the low-resolution centre, rather than zero-filled
maps on the image grid, and applies them with `kernels=True`
(`bartorch.maps_to_kernels`).

`apps.pics` computes where the maps are, here the host. An encoding built with
`device=context.device`, such as {func}`bartorch.linop.CartesianSense`, computes
on the GPU and takes the k-space, the maps and the solver's vectors from the
host a coil at a time, so the GPU never holds a whole multi-coil volume; the
`pics` plugin solves so. Off the grid, `apps.pics` builds its encoding where the
trajectory is, so a trajectory on `context.device` with the rest on the host
does the same; the `nufft` plugin builds its encoding,
`bartorch.linop.NoncartesianSense`, so.

The `pics` and `nufft` handlers fit the maps with
`apps.nlinv_maps(kspace, phase_pole=PHASE_POLE_STEP)`,
`bart nlinv --phase-pole PHASE_POLE_STEP`, on a grid of the central 48 lines,
or of the trajectory's samples within 24 grid units of the centre, and
zero-fill them to the image grid: once, after Gauss-Newton step
`PHASE_POLE_STEP` of BART's eight, the phase poles the maps share are moved
into the image, and the remaining steps refine the maps around them. Detection
after every step made the fit of a 3D calibration grid dominate the
reconstruction. Without the correction, maps that
share a phase pole go to zero there in every coil, and the image has a dark
spot at it. BART refuses the detection on a grid with an axis no longer than a
twentieth of its longest, rounded up; a slab of 3 partitions or fewer, on a
matrix of 48 or more, is fitted without the correction. A grid of 24 lines
left a ghost at half the field of view of a scan undersampled by 2 along its
partitions.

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

The exam holds one set of maps. A later series is given them only where the
coil labels, the whitening, the compression and the geometry equal its own;
otherwise {class}`~pulserver.recon.MissingCalibration` is raised, naming the
first field that differs with both values, and the failure text the client
receives carries the message. `required=False` returns `None` instead of
raising.

(dicom-pixel-values)=
## DICOM output

A DICOM dataset stores integer pixels, made when a result with `dicom=True` is
converted from the image the plugin returned. The dataset's rescale maps them
to the values of the image, `value = stored × RescaleSlope + RescaleIntercept`,
with one mapping per DICOM series, a series being the images that share
`image_series_index`.

- An integer image is stored as it is. Its dataset carries a rescale only when
  the attributes of the result state one.
- The first floating-point image of a series fixes the mapping of the series.
  The intercept is 0, so that zero is stored as zero, and the slope stores the
  peak magnitude of the image at half the stored range, which leaves headroom
  for later images of the series up to twice as large. The stored type is
  16-bit, signed when that image has a negative value and unsigned otherwise.
  An image that states `ArrayMinimum` and `ArrayMaximum` is mapped as the array
  of images it belongs to, so the mapping of a series that begins with a volume
  does not depend on which partition arrives first. A complex image is stored
  as its magnitude. An image with no nonzero finite value fixes no mapping.
- Every later image of the series is stored under the mapping of the series, so
  the ratios between the values of its images are the ratios between their
  stored integers.
- A mapping stated in the attributes of a result, `RescaleSlope` or
  `RescaleIntercept`, is the mapping of that image:
  `stored = round((value - intercept) / slope)`, a slope left out being 1 and an
  intercept left out 0. The slope is nonzero and both are finite. When the
  image is the first floating-point image of its series, the stated mapping is
  also that of the series, and later images that state none are stored under
  it:

  ```python
  return recon.ReconResult(
      image,
      dicom=True,
      attributes={"RescaleSlope": 1e-4, "RescaleIntercept": 0.0},
  )
  ```

- A value outside the range of the stored type is clipped to the nearest end of
  the range, never wrapped, and NaN is stored as 0. The clipped pixels are
  counted for each series, and the first clipping of a series is logged with its
  count. An image whose peak exceeds twice the peak its series was mapped from
  is clipped under the mapping of the series, unless the plugin states a
  mapping.

`RescaleType` is `US`, unspecified: the units are those of the reconstruction.

A DICOM image is written in the radiological display orientation of the plane
it lies closest to: an axial image with the patient's right on the left and
anterior at the top, a coronal one with the right on the left and superior at
the top, a sagittal one with anterior on the left and superior at the top. Its
pixels are flipped and transposed to that orientation, never resampled; the MRD
image keeps the orientation the reconstruction returned.

Each `series_index` is a DICOM series of its own. The first to arrive takes the
series identity the header states; each later one a series UID derived from it
and, on a GE system, the series number `100 × measurementID + k` for the
`k`-th after the first.

A plot, a fit or a report reaches the scanner as an RGB result: a `(y, x, 3)`
array of values from 0 to 255, which {func}`~pulserver.recon.figure_rgb` draws
from a matplotlib figure, stored as a DICOM secondary capture.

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

The `epi` plugin also sends, once a slice holds an image of every volume of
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
>>> result.data.shape
(4, 8)

```

(shipped-reconstructions)=
## Shipped reconstructions

Seven shipped plugins are complete reconstructions, returning the values of their
transform or solve, unscaled but for the corrections below. They are searched after every reconstruction
plugin directory, so a client can name one, such as `nufft`, without a file of
its own, and a file of the same name in a `--plugins` directory replaces it.
Each whitens its readouts with {class}`~pulserver.recon.Prewhiten`, compresses
more than six receive channels to six virtual channels (`pics` and `nufft` as
the readouts arrive, {class}`~pulserver.recon.CompressChannels`, `nufft` from
its first readouts where the scan has no calibration readouts; the others a
unit at a time, {class}`~pulserver.recon.CoilCompression`), and sends a volume as one
image per partition.

Every shipped plugin corrects each image in three steps, in this order
({class}`~pulserver.recon.Corrections`):

| Step | Correction | History | Recon parameter | Argument |
| --- | --- | --- | --- | --- |
| Fermi filter | The k-space of the complex image the solve returns, over its encoded axes, is multiplied by a radial Fermi window, half height at the Nyquist edge and a transition of ten samples of the longest axis ({func}`~pulserver.recon.fermi_filtered`); for a linear reconstruction of fully sampled k-space this is the apodization of the acquired k-space. The window multiplies the solved image's k-space rather than the measured samples because, before a regularised solve, it would reweight the data term against the regularisation and leave the k-space the solve fills in unfiltered beside filtered samples. A stack of non-Cartesian planes, whose planes are solved apart, is filtered along its partitions before they are transformed and in its plane after; the bands of a multiband unit, slices several slices apart, each in its own plane | `FERMI` | `KSpaceFilter` | `kspace_filter` |
| Gradient nonlinearity | The image is resampled from where its voxels were acquired to where they belong, from the gradient coil's table the header states as `gradient_coefficients` ({func}`~pulserver.recon.gradient_unwarped`); a 2D slice in its plane, and each band of a multiband unit in its own plane at its own position. The correction of each slice position and orientation is built once per series | `GRADUNWARP` | `GradientUnwarp` | `gradient_unwarp` |
| Receive field | The magnitude images are divided by the field N4 estimates from the first magnitude image of each slice and set ({class}`~pulserver.recon.IntensityCorrection`); later contrasts and repetitions take the same field, so echoes and time points keep their intensity ratios. The field is fitted at four levels of N4's B-spline mesh, which removes the centre-bright shading of a head coil at 7 T and compresses the intensity ratios between separate compartments, such as the vials of a phantom, towards one; at two levels (`IntensityCorrectionLevels` 2) it keeps those ratios and leaves that shading, the setting for quantitative phantom work. An image whose object falls apart into separate compartments, its largest connected part less than half of it, such as a few vials in air, is not divided, since N4 cannot tell their contrast from shading; nor is one whose object is under a hundredth of the image. Each slice of a 2D multi-slice series, each band of a multiband unit included, takes a field of its own, normalised to mean 1 inside that slice's object, so intensity ratios between slices are not kept. The mask the field is fitted over is Otsu's threshold of the log magnitude, its holes filled, so the dim centre of a head under a close-fitting array's bright rim is inside it. An `epi` slice is divided instead by the field N4 finds in its calibration's proton-density image, which the exam keeps; a later `pics` series takes the field of its slice from there, so a contrast that nulls or brightens a tissue, which N4 cannot tell from shading, is divided by a field measured where the contrast is flat. Real, imaginary and phase images, and the maps `qsm` makes from them, are not divided | `N4` | `IntensityCorrection` | `intensity_correction` |

A recon parameter of 0, `off`, `false` or `no` turns its step off, and any other number, `on`, `true` or `yes` on; without
one, the plugin's argument decides, and every argument defaults to on.
`IntensityCorrectionLevels` states the fitting levels of the receive field,
four where absent: a scan of a vial phantom whose intensity ratios are
measured states 2, or `IntensityCorrection` 0 to send the magnitude as
solved:

```python
from pulserver.design import recon_parameters

recon_parameters(seq, IntensityCorrectionLevels=2)
```

When a
series starts, the log states which steps are on and why any is off, such as
a header that states no gradient coil table, and each step logs a line when it
corrects the series' first image. A step that cannot run, such as the receive
field without SimpleITK, sends the image on as it was and logs why. A site
turns a step off for a plugin with its argument:

```python
from pulserver.recon.handlers.pics import PicsRecon

PLUGIN = PicsRecon(intensity_correction=False)
```

| Plugin | Reconstructs |
| --- | --- |
| `pics` | One image per slice, contrast, cardiac phase, set and repetition, averages summed, from readouts placed by their encoding counters, whitened, compressed to six virtual channels from the calibration readouts that lead the scan, completed to full echoes and cropped to the reconstruction field of view as they arrive (`Prewhiten`, `CompressChannels`, `AsymmetricEcho`, `RemoveReadoutOversampling`). Each image is solved as `bart pics -R W` over the coil sensitivities of {func}`~pulserver.recon.coil_maps` (`bart nlinv --phase-pole PHASE_POLE_STEP` of the unit's calibration readouts, else the maps stored for its slice or the exam's, else a fit to the unit's own low-resolution centre); maps estimated from calibration readouts are logged, and a fit to the unit's own centre is logged with why no other source served it, as a warning where the series' own calibration was refused. An image with a partial-Fourier axis is solved again for a real image times the phase of the first solve over the k-space sampled on both sides of the centre (the homodyne phase), so the k-space it leaves unsampled is the conjugate of what it samples. A scan of more than one contrast also sends the real and imaginary parts of each image, series 1 and 2 beside the magnitude's 0; with partial Fourier their phase is that phase. A unit of calibration readouts only makes no image and stores its maps |
| `cine` | Every frame of a 2D Cartesian slice solved together by ADMM over a wavelet and a temporal total-variation term, the frames sharing the coil maps: cardiac phases labelled `PHS` (prospective), interpolated from readouts placed in their beat by the recorded triggers, systole (`SYSTOLE_FRACTION` of the median beat, scaled with the square root of the interval) and diastole mapped separately onto the median beat (retrospective), binned from a golden free-running series, real-time frames of a golden series, or the interleaved real-time frames labelled `PHS`, regularised in time as golden real-time frames are; beats whose interval differs from the median by more than `ARRHYTHMIA_REJECTION` of it are rejected, and fill only the cardiac phases of a line no regular beat reaches; a prospective beat off the median is stretched to the median beat, and its readouts after the next trigger are dropped. Follows the `Gating`, `Ordering` and `CardiacPhases` recon parameters |
| `phase_cycles` | `pics`'s image of each phase cycle of a balanced SSFP (`SET`), the cycles sharing the coil maps, combined into one image: by default the larger magnitude of two cycles, as CISS combines them, and the root sum of squares of more; `combination` names `'rss'`, `'maximum'` or `'complex'` (complex sum) instead |
| `coronary` | `pics`'s image of a segmented whole-heart scan, each segment's readouts first moved back by the in-plane displacement of its image navigator (`NAV` readouts during the catalyst), registered against the first segment's by the phase of their cross-spectrum; every segment is reconstructed, with no navigator gating. `region` narrows the registration to the central fraction of the readout field of view |
| `pics_train` | `pics`'s images from readouts that number their place in an echo train or an inversion shot (`contrast`, `ECO`), merged so that the readouts of every place fill one image; its channels are compressed a unit at a time, as a train mixes calibration and imaging lines |
| `nufft` | The images of `pics` for a radial, spiral, PROPELLER or zero-echo-time trajectory or a stack of them, each solved as `bart pics -t -R W` over `bart nlinv --phase-pole PHASE_POLE_STEP -t` sensitivities of the unit's samples near the k-space centre, fitted once per slice and set. The readouts of every segment of a unit, the blades of a PROPELLER scan or the shells of a zero-echo-time one, enter one solve; a trajectory that encodes the partition direction without a partition axis, and a stack, its partitions the kz encodes of its shots, are each solved as one volume |
| `nufft_train` | `nufft`'s images from readouts that number their place in a train of excitations (`contrast`, `ECO`), merged so that the readouts of every place fill one image |
| `epi` | Images from EPI readouts, each whitened, projected, `EPI_COMPRESSION_BATCH` at a time on the reconstruction's device, onto the virtual channels of a geometric basis, one per position along the readout on the readout's grid, resampled by position onto the readout grid of a field pair on its own matrix (`CompressChannels`, BART `cc -G`, `EPI_VIRTUAL_COILS_ACCELERATED` of them where the header's acceleration per joint solve, in-plane line step times partition step times bands over every shot of the unit, a CAIPI slab counted by the line-partition pairs it reads (R 4 x 2: 8), is at least `EPI_ACCELERATED_SOLVE`), resampled off its ramps onto the matrix along its k-space trajectory and corrected for its odd/even phase as it arrives, against the blip-free reference train or the shot's navigator (`bart` ramp operator, `estimate_epi_echo_phase`, `estimate_epi_phase`). The first reference or navigator also gives the read-gradient delay, by which every later readout's trajectory is delayed before it is resampled. The coil sensitivities of the whole stack are estimated once, as one volume, from the calibration the scan opens with (FLEET's EPI shots, each polarity's maps unfolding the images of its set, or a gradient echo's lines), and serve every image; from a single-band slice's SBRef on (set 4, the scan's train at its echo time, reconstructed and sent as no image), the slice takes its maps from that reference (drawn from its coil images where it holds every line, else fitted by nlinv on every line of its SPIRiT-filled k-space), which holds the sensitivities of the signal where the field piles it up at the scan's echo time. Maps fitted by nlinv, from the calibration or an SBRef, are set to zero where the ESPIRiT eigenvalue of their k-space is at most `EPI_MAP_CROP`, that support grown by `EPI_MAP_MARGIN_MM` (`bartorch.apps.nlinv_maps` `crop` and `margin`), so the unfolding takes no signal from their extrapolation into the air and the images are zero outside the head and that margin. A fully sampled unit is the least-squares SENSE combination of its coils, an undersampled one, by default (`EPI_SOLVE = "linear"`), a Tikhonov-regularised SENSE solve at `EPI_LINEAR_L2` (`l2`), the same linear map for every volume of a series: for an unsegmented unit solved at rest, its closed-form solution on the unit's periodic sampling lattice, one small system per aliasing set inverted once for the series' maps and sampling (`EPI_LINEAR_SOLVER = "unfold"`, `bartorch.apps.SenseUnfolding`; a lattice whose period does not divide its axis taking the whole axis as one set; sets larger than `EPI_UNFOLD_MAX_SET` voxels or `EPI_UNFOLD_MAX_BYTES`, `"cg"` or stated `iterations` take the conjugate-gradient solve), otherwise `EPI_LINEAR_ITERATIONS` conjugate-gradient steps from zero, and under `EPI_SOLVE = "wavelet"` or a stated `wavelet` a wavelet-regularised SENSE solve whose maps carry the smooth phase of a conjugate-gradient SENSE image, so the off-resonance phase of a long echo time does not ring under the prior (with `wavelet=0`, the conjugate-gradient image itself), and a partial-Fourier one is, under the linear solve, its unconstrained image with the lines partial Fourier leaves out zero (`PARTIAL_FOURIER_FILL = "zero"`, as product fMRI reconstructions do), or, under the wavelet solve or another fill, solved for a real image times the smooth phase of its own zero-filled image, which its symmetrically sampled centre sets, the image being the solve without that constraint within the acquired lines and the constrained image outside them (Margosian, `PARTIAL_FOURIER_FILL = "margosian"`), except that a slab solved in its shot poses under the wavelet prior runs one wavelet solve and fills the lines it leaves unsampled by POCS against that phase on the reconstruction's device (`bartorch.apps.partial_fourier_pocs`, `PARTIAL_FOURIER_POCS_ITERATIONS` sweeps; `PARTIAL_FOURIER_CONSTRAINED_SOLVE` keeps the second solve). A 3D slab's excitations each have their phase, a constant and a linear term across the readout, fitted from their navigator against the first of its navigator's encoding space and slice, scaled from the navigator's echo time to the train's (the header's `TrainEchoTime` over `NavigatorEchoTime`, which the 3D EPI sequence states), and removed from their readouts as they arrive, and the slab is solved as one. A segmented slab has each shot's rigid pose fitted and encoded (`EpiRecon(shot_motion=False)` reads every shot in one pose): each shot's pose relative to the first shot's is fitted jointly with the slab's image on data consistency, the object turning inside fixed coils under `POSED_ENCODING = "shear"` (motion-compensated SENSE, as mcSENSE, Chen, Wu and Chiew 2024; `bartorch.tools.estimate_rigid_motion` on the central `SHOT_MOTION_CENTRE` of k-space, all of it by default), so each volume's image sits in the pose of its first shot and motion between volumes is left to the series' realignment. Every slab is solved from zero in `EPI_SLAB_ITERATIONS` steps (`EPI_SLAB_START_ITERATIONS` for the image it starts from); `iterations` and `start_iterations` hold where given. The wavelet solve of a slab in its shot poses steps by the largest eigenvalue of its normal operator (`bartorch.optim.maxeigen`), estimated on the series' first such solve and kept while every shot stays within `POSED_EIGEN_TURN` degrees and `POSED_EIGEN_SHIFT` metres of the poses it was estimated in (`POSED_EIGEN_STEP`). A slab's shots are encoded in their poses by turning the object inside fixed coils (`POSED_ENCODING = "shear"`, the default, `bartorch.tools.shot_sense`: each shot's pose applied to the image by Fourier shears and a shift, its lines read by their own DFT, the base built once per series and posed per volume), every map at rest (`POSED_MOVING_PHASE = None`, the default; `"coil0"` moves the first coil's phase with the object), or by turning the image under coils at rest (`POSED_ENCODING = "nufft"`, `bartorch.tools.rigid_encoding`: the coil sensitivities move with the object); the wavelet solve then takes the smooth phase as its own factor rather than folded into the maps. A slice or multiband unit whose lines come from several segments (`SEG`), the shots of a segmented scan, is solved with the phase each shot adds to the image (MUSE, Chen et al. 2013): each shot's phase relative to the first's, a sum of Legendre polynomials of degree `SHOT_PHASE_ORDER` in plane per partition (per band), is fitted by Gauss-Newton against an image of the unit, tried in turn: the slice's SBRef; for a forward-encoded unit, the forward planes of its field pair (so an SBRef read in several shots is fitted against the pair); and for at most `SHOT_PHASE_SEARCH_SHOTS` shots, the unit solved with the best of `SHOT_PHASE_CONSTANTS` constant phases per shot (how the field pair itself is fitted). From each, the fit alternates with the joint solve that encodes each shot's lines from the image times its phase (`bartorch.linop.FieldCorrected` with given coefficients) until the data residual settles (`SHOT_PHASE_TOLERANCE`, at most `SHOT_PHASE_ITERATIONS`); every template is tried, the constant search only where no template lowers the residual by more than `SHOT_PHASE_CLEAR_GAIN`, and the phases leaving the least residual are kept if they lower it at all, else the unit is solved as one and the log says so (the fits, solves and residuals on the reconstruction's device), and the partial-Fourier and wavelet solves take the phases. A segmented SBRef is unfolded by its calibration maps and its own maps are drawn from its coil images with the shot phases removed (`EpiRecon(shot_phase=False)` solves every unit as one). A multiband unit is solved as one volume of its bands, a partition each with the blipped-CAIPI encode of its lines, unfolded by its bands' slices' maps (those drawn from each slice's SBRef where the scan plays one, `EPI_BAND_MAPS_FROM_REFERENCE`, its bands' partial-Fourier phase taken from those references), so its in-plane and band aliases are unfolded together by every virtual channel, its wavelet, under the wavelet solve, running within each band's plane and not across the bands; where its bands lie on calibrated slices the wavelet solve takes the multiband wavelet weight (`EPI_WAVELET_MULTIBAND`), or at the slice's (`EPI_WAVELET_SLICE`) where it is read in several shots and its in-plane line step times its bands, per shot, is at most `EPI_WAVELET_SEGMENTED_ACCELERATION` (2: R2 x MB2 in 2 or 3 shots), and each band is filtered and corrected as the slice it is. The phase-encode-reversed reference set is reconstructed and sent as no image. With PyHySCO installed (GPL-3.0, not a dependency; the Docker image carries it), one displacement field is estimated from the field pair the scan opens with (set 2 forward, set 3 reversed, both reconstructed and sent as no image, a fully encoded pair fitted as the root sum of squares of its channels (`bartorch.rss`) rather than its SENSE image, whose maps, from the undistorted calibration, would bias the field towards none, and the field estimated from zero, without bartorch pre-aligning the pair by its profiles, which fat and wrap mislead; a spin-echo pair, as the 2D EPI sequence plays by default and states (`FieldPairSpinEcho`), or a gradient-echo one), the intensity term of that fit (the full Jacobian for a spin-echo pair) and of every unwarp weighted by kappa = 1 - TE/T2* from the header's echo time (`TrainEchoTime`, else the first `TE`; the fit at the pair's own `FieldPairEchoTime` where the header states one) and `PAIR_T2STAR` (28 ms, grey matter at 7 T), since a gradient-echo pair and a scan at its echo time pile up only 1 + kappa db/dy of the displaced signal (`EpiRecon(t2star=None)` keeps the full Jacobian, `jacobian_weight` gives kappa directly; a diffusion scan's spin-echo pair keeps the full Jacobian), and every image is corrected by it, interpolated between the pair's planes (so a 3D slab takes the field of the 2D pair over it); the field is kept for the exam and a later series without a pair takes it where it shares the pair's slice direction, in-plane matrix and field of view, dwell time and phase-encode line step; a pair designed apart from the scan, at its own matrix, sampling and echo time (the 3D EPI sequence's `field_pair_n_x`, ...), states its geometry (`FieldPairEchoSpacing`, `FieldPairLineStep`) and the scan its own (`TrainEchoSpacing`, `TrainLineStep`), and a series sampled otherwise takes its field rescaled by the ratio of the two displacements per Hz (echo spacing over line step times the phase-encode field of view) and resampled onto its grid (`bartorch.interpolate`, linear); history `HYSCO`, logged as the corrections are; an image left uncorrected, for want of PyHySCO or of the field pair, is logged with the reason as a warning. A unit closes at the last readout of its slice, or, for a 3D slab, whose design writes no slice counter, of its repetition or set (`EPI_UNIT_ENDS`), and is reconstructed in a worker thread while the readouts that follow are taken in (`recon_in_worker`), so a slab's volume is solved while the next is read |
| `qsm` | A multi-echo 3D gradient echo: the echoes themselves are not sent. `pics` makes each echo; once the last echo of a volume is in, fast-qsm (an optional dependency; without it the root sum of squares alone) makes, each its own series: the root sum of squares over the echoes' intensity-corrected magnitudes (3) and T2* of the whole object (4) for every anatomy; then for the `QsmAnatomy` recon parameter 0 (phantom) QSM by PDF and MEDI+0 referenced to the water (5), 1 (brain) QSM by V-SHARP and iLSQR inside the SynthStrip brain mask (5; FreeSurfer's weights at `share/fastqsm/synthstrip.1.pt` in the site library or the environment, or the file `FASTQSM_SYNTHSTRIP_WEIGHTS` names), the minimum intensity projection of SWI (6) from the echo nearest `SWI_TE_3T` scaled by 3 T / B0, and the DECOMPOSE paramagnetic (8) and diamagnetic (9) component susceptibilities, 2 (body) QSM by mask-free total field inversion (5) and SWI (6) as for the brain. The maps are sent in the order of their series, so a GE system, which numbers series by arrival from `100 × measurementID + 1`, numbers a map alike for every scan of one anatomy. A single-echo scan is `pics`'s magnitude image. A partial-Fourier axis makes the echoes real, without the field's phase: QSM scans sample all of k-space |
| `pmc` | `pics_train`'s images, and a pose from each three-plane navigator (`NAV` or `RTFEEDBACK` readouts): planes gridded with Pipe-Menon density compensation on one thread, coils combined by root sum of squares, registered against the first navigator and filtered by an extended Kalman filter. The pose is published to the scan when its design sets `EnablePmc`; the navigators are not corrected |

A plugin file that re-exports one under another name,
`from pulserver.recon.handlers.pics import PLUGIN`, is the same reconstruction.

## See also

* {doc}`../explanations/reconstruction`: units, images and the calibration context.
* {doc}`../explanations/reconstruction-session`: enrichment, workers and slots.
* {doc}`../api/recon`: the plugin interface.
* {doc}`../api/mrd`: acquisitions, flags, counters and images.
