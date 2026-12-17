# Calibration, noise and coil compression

Prewhitening decorrelates receiver noise, coil compression reduces the number
of channels, and coil sensitivity maps are estimated from calibration data.
All three operations depend on a particular receiver-channel basis. A quantity
estimated in one basis is not generally applicable to data expressed in another.
bartorch performs the numerical operations; {func}`~pulserver.recon.coil_maps`
returns previously estimated sensitivity maps only if the conditions in *Reuse*
are met.

## Signal model

The signal of each channel $c$ of $N_c$ is the image $x$ weighted by the
channel's sensitivity $S_c$ on the voxel grid, Fourier encoded, plus complex
Gaussian noise $\mathbf{n}$ of channel covariance
$\Psi = \mathrm{E}[\mathbf{n}\mathbf{n}^H]$: the encoding model bartorch's
[encoding](https://pulserver.github.io/bartorch/latest/explanation/encoding.html)
page states. A linear transform $B$ of the
channels, $\tilde{\mathbf{y}} = B\mathbf{y}$, follows the same model with the
sensitivities $B\mathbf{S}(\mathbf{r})$, $\mathbf{S} = (S_1, \dots, S_{N_c})$,
and the noise covariance $B\Psi B^H$. Two transforms are used:

- prewhitening, $B = W$ with $W\Psi W^H = I$, after which the noise of the
  channels is uncorrelated with unit variance;
- coil compression, $B = A$, the $n \times N_c$ matrix whose rows are the
  conjugated eigenvectors of the channel covariance of the calibration data
  that belong to its $n$ largest eigenvalues, so that the $n$ virtual channels
  are uncorrelated and ordered by decreasing power.

Data that is whitened and then compressed is transformed by $AW$, and
sensitivities estimated from it are $AW\mathbf{S}$ on the voxel grid of the
calibration k-space. A set of maps therefore describes only data with the same
channels in the same order, the same whitening, the same compression and the
same voxel grid at the same position and orientation.

## Noise and prewhitening

Readouts flagged `IS_NOISE_MEASUREMENT` sample $\mathbf{n}$ with the RF
off. From $K$ samples the covariance is estimated as
$\hat\Psi = (K-1)^{-1}\sum_k \mathbf{n}_k\mathbf{n}_k^H$, and $W = L^{-1}$ for
its Cholesky factorisation $\hat\Psi = LL^H$. Estimating $\hat\Psi$ takes more
noise samples than channels.

The noise variance per sample is inversely proportional to the dwell time.
For a readout with dwell time $\tau$, prewhitening applies
$\sqrt{\tau/\tau_0}\,W$, where $\tau_0$ is the dwell time of the noise
readouts. If either dwell time is unspecified, only $W$ is applied. The model
does not account for other differences between the noise and imaging
readouts.

The {class}`~pulserver.recon.Prewhiten` gadget determines $W$ using the
following sources in order:

1. Noise readouts preceding the first non-noise readout in the stream.
2. The exam's `NOISE_COVARIANCE` entry, stored by a dedicated noise
   series, provided its coil labels match those in the header.
3. No available estimate: readouts are passed through unchanged and a
   warning is logged once. With `required=True`,
   {class}`~pulserver.recon.MissingCalibration` is raised instead.

Later noise readouts (following the first non-noise readout) are consumed
without contributing to the estimate. The gadget applies prewhitening
on arrival to both imaging and calibration readouts of every unit.

## Coil compression

The compression matrix $A$ is obtained from the calibration-sample channel
covariance $\sum_k \mathbf{y}_k\mathbf{y}_k^H$. All readouts or reconstruction
units at a slice location use the same compression matrix, maintaining a
consistent virtual-channel basis across units. The basis and projection are
computed on the host. An exception is the batch mode
`CompressChannels(n, batch=b)`: after the basis has been determined, up to
`b` pending readouts are projected together on the reconstruction device,
using one matrix product per basis. The batch projection is equivalent
to projecting each readout individually (`projected_readouts`).

The basis can be estimated at two stages:

- On arrival, the gadget {class}`~pulserver.recon.CompressChannels` uses
  leading calibration readouts (`REF` or `IMA`) of the first contrast.
  It buffers these readouts until the first non-calibration readout, then
  projects and emits the calibration readouts before it. Every subsequent
  readout is projected on arrival. If a Cartesian scan has no leading
  calibration, the basis is estimated from readouts up to the k-space
  centre line; in a non-Cartesian scan, the first `leading` readouts are
  used (as in the `nufft` plugin, whose readouts cross the centre of
  k-space). Buffering then requires only $n$ channels, reducing the memory
  required to keep units for every echo of a multi-echo volume open
  simultaneously.
- At unit closure, {class}`~pulserver.recon.CoilCompression` estimates
  one matrix per slice location using gridded samples from the calibration
  k-space of the first unit at that location, or its imaging k-space if
  no calibration is available. The location-dependent basis may be
  necessary because widely separated slices have different sensitivity
  distributions across the receiver array. This method accommodates
  calibration lines interleaved with imaging lines, as in an echo train.
  When `by_slice=False`, all units use the basis of the first unit of
  the stream; multiband reconstruction requires that the folded
  data and the sensitivity maps used for unfolding share a basis.

If the signal of the channels lies in a subspace of dimension at most $n$,
compression discards none of it, and SENSE with compressed data and compressed
maps reconstructs the image of the full set of channels to round-off.
Otherwise the discarded signal is that of the $N_c - n$ smallest eigenvalues.
Maps estimated in a series of its own from uncompressed data are transformed
into the basis of a later series by the same projection as its k-space,
$A\mathbf{S}$; maps estimated from compressed data are in the basis of their
own series and are not transformed.

## Coil sensitivity maps

### Calibration k-space

The calibration k-space of a unit is {attr}`ReconData.ref
<pulserver.recon.ReconData.ref>`. It comes from one of three arrangements.

| Arrangement | Readouts | Maps are estimated by |
| --- | --- | --- |
| Embedded calibration | Lines of the imaging space flagged `IS_PARALLEL_CALIBRATION_AND_IMAGING` | The imaging unit, which holds both `data` and `ref` |
| Calibration unit | Readouts flagged `IS_PARALLEL_CALIBRATION` in a unit with no imaging readouts, as in an encoding space of their own | That unit, whose `data.data` is `None`; the imaging units of the same slice take the maps from the stream |
| Calibration series | A series of its own | The reconstruction of that series, which stores the maps in the exam |

For Cartesian encoding spaces, the estimator receives the calibration
k-space on the host, including zero-filled unsampled positions on the
full encoding grid, and returns sensitivity maps on that grid.
For non-Cartesian encoding spaces, {func}`~pulserver.recon.coil_maps`
raises `ValueError`.

### Resolution

For a reconstruction unit, {func}`~pulserver.recon.coil_maps` resolves
the calibration source in the following order. The location is identified
by the unit's `slice` counter, together with the `set` counter if it
is nonzero:

1. The calibration k-space in the unit itself. The estimator computes the
   maps and updates the stored maps for the corresponding slice or
   slice-set pair.
2. Maps stored in the stream for the slice-set pair, then for the slice.
3. The exam's `COIL_SENSITIVITIES` entry containing one set of maps saved
   by a calibration series.
4. No source: {class}`~pulserver.recon.MissingCalibration` is raised, or
   `None` is returned for `required=False`.

Units containing calibration readouts use their own calibration. A sequence
without calibration readouts can use maps from the exam's calibration series.
A reconstruction plugin explicitly publishes maps to the exam by assigning
`context.coil_sensitivities`. Without that assignment, maps estimated in a
series remain local to the series.

The slice counter identifies location independently of encoding space,
allowing imaging units to use maps computed in another encoding space.
The set counter distinguishes calibration maps subject to the geometric
distortions of the corresponding acquisition. For example, an EPI FLEET
calibration may contain both phase-encoding polarities (set 0 forward,
set 1 reversed); each polarity is then unfolded using maps with the
corresponding displacement. Calibration in set 0 alone, such as a
gradient echo, supplies maps for every set. An imaging unit that requires
maps before a corresponding calibration unit closes cannot use the maps
from that calibration unit.

### Phase pole

The `pics` and `pics_noncart` plugins estimate maps using
`apps.nlinv_maps(kspace, phase_pole=PHASE_POLE_STEP)`
(`bart nlinv --phase-pole`). Calibration consists of the central
`CALIBRATION_LINES` lines or trajectory samples within 24 grid units of
the centre, zero-filled to the image grid. Following Gauss–Newton step
`PHASE_POLE_STEP` of BART's eight steps, common phase poles are moved
from the sensitivity maps into the image. Subsequent steps refine the
maps around these phase poles. Without correction, a phase pole common
to all maps creates a location at which every sensitivity goes to zero,
resulting in a dark spot in the image.

Phase-pole detection in BART requires every grid dimension to be at least
one twentieth of the largest dimension, rounded up. Thin slabs may not meet
this requirement; in that case, the correction is omitted.

### Reuse

Maps stored in the stream are available only when all of the following
`CoilSensitivities` fields match those of the target reconstruction unit.
Fields are compared in order, and the diagnostic reports the first
mismatch.

| Field | Equal to |
| --- | --- |
| `coils` | The coil labels of the header in channel order |
| `noise` | The identifier of the prewhitening in `context.noise`, or `None` on both sides |
| `basis` | The identifier of the basis in `context.coil_compression`, or `None` on both sides |
| `geometry.frame_of_reference` | The `frameOfReferenceUID` of the header |
| `geometry.table_position`, `geometry.position`, `geometry.read_dir`, `geometry.phase_dir`, `geometry.slice_dir` | The same fields of the reference acquisition of the unit's k-space, in the units the acquisition states |
| `geometry.fov`, `geometry.matrix` | The field of view in m and the matrix of the reconstruction space of the unit's encoding space |
| `geometry.grid`, `geometry.extent` | The shape of the voxel axes of the whole k-space of the unit's encoding space, and its size in mm |

Maps acquired in another series and stored in the exam can be reused
when `coils`, `noise`, `frame_of_reference` and `table_position` match.
A different position, orientation, grid or extent is handled by
`bartorch.correct.reslice`. It transforms between the two known acquisition
geometries without registration and linearly interpolates the real and
imaginary components. Reuse fails if the target grid extends beyond the
calibration volume or if either geometry lacks orientation information.
Maps with `basis` equal to `None` can be projected into a compressed
unit's basis. Maps already compressed are suitable only for units using
the same compression basis.

The estimation `method` and `source` (the `measurementID` of the
calibration series) are recorded and included in a diagnostic, but are
not compared. These checks establish compatibility with the listed
metadata; they do not establish the accuracy of the maps.

Maps that are not returned are named, each source with why it was not used, in
the message of {class}`~pulserver.recon.MissingCalibration`:

```text
no coil sensitivities for slice 0; sources consulted:
  this unit: it holds no calibration readouts
  this series, slice 0: no maps stored
  this exam: this unit's grid reaches outside the calibration volume (estimated by nlinv_maps from measurement 7)
```

## Interfaces

| Quantity | Interface | State |
| --- | --- | --- |
| Whitening $W$ | {class}`~pulserver.recon.Prewhiten`, a gadget | `context.noise`; the exam key `NOISE_COVARIANCE` |
| Compression basis $A$ | {class}`~pulserver.recon.CompressChannels`, a gadget; {class}`~pulserver.recon.CoilCompression`, called from `recon` | `context.coil_compression` |
| Maps $\mathbf{S}$ | {func}`~pulserver.recon.coil_maps`, called from `recon`; `CoilSensitivities` | `context.coil_maps` by slice; the exam key `COIL_SENSITIVITIES`, read and written as `context.coil_sensitivities` |

The state in `context` is local to one stream. Data shared between series
is stored explicitly in `context.exam` under the exam keys
({doc}`../explanations/reconstruction`). A calibration series publishes
its noise covariance with
{meth}`Prewhiten.publish <pulserver.recon.Prewhiten.publish>` and its
sensitivity maps by assigning `context.coil_sensitivities`.

The `gadgets` apply prewhitening as readouts arrive. A completed unit
must be compressed before estimating its maps in `recon`, since the maps'
metadata describes the basis at the time of estimation. Numerical operations
are provided by bartorch: `tools.whiten`, `tools.cc`,
`tools.ccapply` and the estimator selected by the plugin, for example
`apps.nlinv_maps`. Pulserver manages the resulting metadata and reuse
between units and series. The course lessons on reconstruction plugins
demonstrate the corresponding interfaces.

## See also

* {ref}`offline-reconstruction` — requesting maps, prewhitening and compressing in a plugin.
* {doc}`../explanations/reconstruction` — units, the exam cache and workers.
* {doc}`../api/recon` — the interfaces named above.
