# Reconstruction proxy implementation

Reconstruction units, their buffers and images, and the scheduling and
enrichment of each series by the proxy
({doc}`../../explanations/reconstruction`).

(reconstruction-units)=
## Reconstruction units

A reconstruction takes the readouts of one image, or of several images
reconstructed together, such as the echoes of a slice. The stream states where
those readouts end only through the encoding counters and flags that
enrichment supplies. A *reconstruction unit* is the set of readouts of one
branch and one encoding space that share their slice, contrast, cardiac phase,
repetition, set and average counters; a branch is a kind of readout a plugin
reconstructs separately, such as `imaging` or `navigator`. The `segment` and
user counters name positions within a readout train and do not separate units.
A plugin names in its `axes` the counters it takes as axes of the unit's
k-space instead, such as the echoes of a multi-echo acquisition, and these do
not separate units either.

A unit allocates its imaging k-space when its first imaging readout arrives,
from the encoding space the header gives it, and places each readout as
described under {ref}`reconstruction-placement`. The flags of a readout select
its buffer as Gadgetron's acquisition bucket divides readouts: parallel-imaging
calibration readouts are placed in `ref`, readouts flagged as calibration and
imaging in `ref` and `data`, phase-correction readouts in neither, and any
other readout in `data`. The calibration k-space is allocated when the unit
closes, over the lines its readouts cover.

A unit closes when the flag its branch declares has arrived at every position
along its axes. Enrichment sets the last-in flag of a counter within each
combination of the encoding space and the other image-selecting counters, so
`LAST_IN_SLICE` arrives once per echo or average of a slice, and a plugin with
those counters as axes waits for all of them. Readouts of different units may
be interleaved: slices acquired line by line each close at their own flagged
readout.

A closed unit leaves the plugin before its reconstruction runs, and nothing in
the runtime holds it afterwards, so the memory a series holds is that of the
units open at once, not that of the series. A unit still open at the last
readout of the measurement or at the end of the stream is reconstructed then,
under its own branch, in the order the units opened.

A plugin with `recon_in_worker` set reconstructs closed units in one worker
thread of its own, in the order they closed, while `receive` goes on placing
readouts. Each `receive` returns the outputs of the units the worker has
finished, oldest first; `flush` waits for the rest before `finish`. Up to
`RECON_BACKLOG` closed units, the one being reconstructed included, wait for
the worker, and the series holds their k-space as well as that of the open
units. The output pairs keep the unit that produced them, so the runtime
builds image headers from it as for a unit reconstructed inline.

## Images

A {class}`~pulserver.recon.ReconResult` becomes an MRD image whose header the
runtime builds from the unit that produced it. The values of the image are those
of the array the plugin returned.

### Header

The field of view is that of the reconstruction space of the unit's encoding
space, `(x, y, z)` in mm, so the images of a unit in the second encoding space
carry the second space's field of view. The matrix is the shape of the returned
array, which is {attr}`~pulserver.recon.ReconBuffer.image_shape`, the
reconstruction matrix of the unit's space, for a plugin that uses it.

The position, the orientation (`read_dir`, `phase_dir`, `slice_dir`), the
patient table position, the physiology time stamps and the user fields are those
of the unit's *reference acquisition*, the imaging acquisition placed nearest the
k-space centre, as Gadgetron selects it for an image header. The centre lies at
`extent // 2` along the phase-encoding axis and, where the encoded space has more
than one partition, the partition axis, as described under
{ref}`reconstruction-placement`; nearness is the Euclidean distance from it in
grid positions. Of acquisitions at the same distance, the first placed is the
reference. The acquisition time stamp of the image is the earliest of the unit's
imaging acquisitions.

A plugin reads the reference acquisition as
{attr}`~pulserver.recon.ReconBuffer.reference`, and takes the geometry from
another acquisition by passing it as `ReconResult.reference`.

### Values

The MRD image holds the values the plugin returned: `float32` for real
floating-point data, `complex64` for complex data, wider types being converted
to these, and integer data in its own type. No scale or normalisation is
applied, so the ratios between the images of a series, such as the decay across
the echoes of a multi-echo acquisition or the ratios between frames, are those
of the reconstruction. The units are the reconstruction's own.

A `(z, y, x)` result becomes one image per partition. Each image states the
smallest and largest finite value of the result, of its magnitude where it is
complex, in the meta attributes `ArrayMinimum` and `ArrayMaximum`.

(dicom-pixel-values)=
### DICOM pixel values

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

### DICOM orientation

A DICOM image is written in the radiological display orientation of the plane it lies closest to: an axial image with the patient's right on the left and anterior at the top, a coronal one with the right on the left and superior at the top, a sagittal one with anterior on the left and superior at the top. Its pixels are flipped and transposed to that orientation, never resampled; the MRD image keeps the orientation the reconstruction returned.

Each `series_index` is a DICOM series of its own. The first to arrive takes the series identity the header states; each later one a series UID derived from it and, on a GE system, the series number `100 × measurementID + k` for the `k`-th after the first. A result of `image_type="rgb"` is stored as a DICOM secondary capture.

(reconstruction-placement)=
## Placement

The readouts of a Cartesian encoding space are placed as Gadgetron's
acquisition bucket places them.

Along the readout axis, a readout is placed by its echo. The samples from
`discard_pre` to `number_of_samples - discard_post` are copied so that the
sample at `center_sample` lies at sample `N // 2` of the buffer, `N` being the
number of samples of the buffer along the readout. `N` is the number of samples
of the unit's first readout when that is a full echo centred in its samples
(`center_sample == number_of_samples // 2`), and otherwise the matrix size of
the encoded space along the readout. Readouts that sample different parts of
the echo, such as a partial echo and a full one, are aligned by it, and the
samples a gadget added to complete an echo, which the gadget declares as
discarded, are not placed. `ReconBuffer.readout` is the first and last sample
placed. A readout whose placed samples fall outside the buffer is an error.

Along the phase-encoding and partition axes, a counter is placed at
`counter - center + extent // 2`, with `extent` the matrix size of the encoded
space along the axis and `center` the centre of the counter's encoding limit.
The k-space centre lies at `extent // 2` whichever counter the sequence gives
it, so undersampled, partial-Fourier and offset-numbered acquisitions are
placed on one grid. The partition axis is shifted only when the encoded space
has more than one partition. A counter that falls outside the grid once placed
is an error. The calibration buffer is placed by the same rule and holds the
lines its readouts cover; its `origin` is the position of its first line on the
grid of the imaging buffer.

A space with a trajectory has no echo or centre line to place by. Its readouts
are aligned to the end of the readout axis, its counters are the positions of
its views, and the k-space location of each sample is the trajectory the buffer
holds.

Two gadgets bring a Cartesian readout to the form the buffer places.
{class}`~pulserver.recon.ZeroFillAsymmetricEcho` zero-fills a partial echo to the full
echo that is symmetric about its `center_sample` and declares the zeros as
discarded. {class}`~pulserver.recon.RemoveReadoutOversampling` crops a full
echo to the readout field of view of the reconstruction, the ratio of the
encoded to the reconstructed field of view being the oversampling. A gadget
states the echo of the readout it returns by assigning `center_sample`,
`discard_pre` and `discard_post` of the acquisition it is given. That is a copy
of the acquisition: neither the stream's acquisition nor
`ReconData.acquisitions` changes.

## Workers

Each series is reconstructed in its own worker process, with the reconstruction
plugin the client's configuration names. The design names none, so the choice is
independent of the scanner sequence the series was played from, and one design
can be reconstructed by different plugins. A worker reconstructs one series and
exits, which releases the host and GPU memory the reconstruction allocated.
Importing a reconstruction engine takes seconds, so the proxy keeps spare
worker processes that have already imported it.

The series of one exam share a directory on the reconstruction computer. What
a series stores in its exam cache is written there, and a later series of the
exam reads it back, such as a coil calibration it need not compute again. The
exam is the one the header names, and the directory is the host's rather than
one proxy's: a reconstruction computer runs one proxy per acquisition, so the
series of an exam are reconstructed by different processes. It is deleted once
no series of that exam is being reconstructed anywhere on the host.

The context names three maps shared by the series of an exam, which a hook
reaches as attributes: `b0_map` is off-resonance in Hz, `b1_map` the
transmit field as a fraction of what was asked for, and `coil_sensitivities`
the receive sensitivity of each coil, a
`CoilSensitivities`. A calibration hook assigns what it
measured and a later hook reads it, with `None` meaning no series of the exam
has measured it yet.

```python
def recon(self, context, branch, data):
    maps = context.coil_sensitivities  # measured by an earlier series
    image, transmit = parallel_imaging_and_b1_fit(data, maps)
    context.b1_map = transmit          # read by a later one
    return recon.ReconResult(image)
```

A map is stored as measured, in the frame and on the grid of its series. A map
stored as an {class}`~pulserver.recon.ExamImage` carries that geometry, and a
series acquired at another position, orientation, field of view or matrix
reads it resliced onto its own grid with
{meth}`ExamImage.resample_to_unit <pulserver.recon.ExamImage.resample_to_unit>`; a design plugin reads it
on a prescription with {meth}`ExamImage.resample
<pulserver.recon.ExamImage.resample>`. Coil sensitivities of the exam are
resliced the same way by {func}`~pulserver.recon.coil_maps`, as
{doc}`calibration` states.

No other attribute name is accepted, so a misspelt name raises instead of
storing a map under a key no series reads. An artifact a
plugin carries for itself goes in `context.exam` under a key of its own, as
`NOISE_COVARIANCE` does for the whitening of a noise
series.

The number of series reconstructed concurrently is bounded by a number of
slots, derived from the available memory unless it is specified. On a host with
GPUs, which the proxy finds from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`, each
slot holds one of them, one series per GPU unless more are allowed, and the
reconstruction finds its GPU in `context.device`. The GPUs are held only where
bartorch can run on them, which a child process asks bartorch once, so the
proxy imports no GPU library; where it cannot, as with bartorch installed
without `bartorch[cu12]`, the proxy logs why and every slot is on the host. A
worker is an ordinary process, so a reconstruction may start processes of its
own. A series' budget
is the k-space its buffers hold at once, sized from its header
(channels, after
the six virtual channels of `pics`, times contrasts, averages and slices, times
the encoded phase encodes and partitions and the reconstructed readout, times
8 bytes), and at least
the default budget, 48 GiB. A series
whose buffers the host's physical memory cannot hold even alone is not
reconstructed: its stream is read to its end, so `--save-data` keeps it for an
offline reconstruction, and the client is told why. A series that
arrives when every slot is occupied, or when another series runs and the
available memory is short of its budget, is written to disk,
enriched, as it arrives, and replayed to a worker once a slot is released and
the memory holds it; a series arriving while none runs always starts. The client remains
connected meanwhile, and the images are returned through its connection.

Images, DICOM datasets and text produced by the worker are relayed to the
client as they are produced once the client's stream has ended whole, with its
`CLOSE` or a last acquisition flagged `LAST_IN_MEASUREMENT`; what the worker
produces before, such as a unit that closes on the last readout, is held until
then. A stream that ends otherwise is refused and the held output dropped, so a
scan the scanner stopped after its last readout returns nothing. A worker that
stops reading, as one whose plugin failed, has the rest of the stream read and
dropped, so what it said reaches the client of a whole stream. A worker that
stops once it holds the acquisition flagged `LAST_IN_MEASUREMENT` lost nothing:
a physiological waveform trailing the last readout is dropped, and the series
stands. Closing either
connection closes the other. Once the client's stream ends, the proxy waits for
the worker to close however long the reconstruction takes, unless it was
started with a reconstruction timeout, past which the worker is terminated and
the client told so.

## Enrichment

The header names the design the series was acquired with
({doc}`../../explanations/architecture`). The proxy reads that design's sequence chain and tabulates
its readouts in play order ({class}`~pulserver.proxy.SequenceTable`). The table
is applied to the stream as follows.

- The header receives one encoding space for the imaging readouts of each
  subsequence, and one for its navigator readouts when it has any. The
  reconstruction space of each carries the matrix size and field of view the
  sequence defines. The encoded space of a Cartesian space carries them with
  the readout widened to the full echo: its matrix size along the readout is
  the number of samples of the echo that is symmetric about the readouts'
  `center_sample`, readout oversampling included, and its field of view along
  the readout is the reconstructed one times the ratio of the two matrix
  sizes. The ratio of the encoded to the reconstructed field of view along the
  readout is the readout oversampling. A space with a trajectory keeps the
  matrix size and field of view the sequence defines.
- A subsequence that writes no `PAR` and either defines `SlicePositions` or
  writes more than one `SLC` excites a stack of 2D slices, each an image of its
  own. Its `Matrix` and `FOV` along z describe the stack, so each of its
  spaces is one sample deep along z, over the `SliceThickness` the sequence
  defines, or the stack's field of view shared among its slices where it
  defines none.
- The encoding limits of each space are the minimum and maximum of the
  counters its readouts reach. The `center` of `kspace_encoding_step_1` and
  `kspace_encoding_step_2` is the counter of the k-space centre the sequence
  defines (`kSpaceCenterLine`, `kSpaceCenterPartition`); where it defines
  none, and for every other counter, the centre is the minimum plus half the
  number of positions between the minimum and the maximum, rounded down.
- The header's sequence parameters are the TR, TE, TI and flip angles the
  main sequence, the last of the chain, defines, so that a prescan, such as
  the gradient-echo calibration ahead of an accelerated EPI, does not
  annotate the images; a parameter the main sequence neither defines nor
  measures is taken over the whole chain. The TR and TE it does not define are measured by
  pypulseqpp's `Sequence.test_report_dict`: TE from the excitation before the
  closest approach to the k-space centre, and TR between the excitations
  around it. The flip angles it does not define are the distinct values of
  `Sequence.rf_flip_angles`.
- A sequence that names a diffusion table in its definitions
  (`DiffusionTable`, `DiffusionBValue`, `DiffusionDirections`, written by
  {func}`pypulseqpp.io.set_diffusion_table`) has the table read from its file
  with {func}`pypulseqpp.io.get_diffusion_table`, the reader the sequence
  used, and stated in the header's `diffusion_table` user parameter string, one
  `x y z b` row per volume ({func}`~pulserver.mrd.diffusion_table`). The rows
  travel as text rather than as the path, so a reconstruction that does not
  share the proxy's file system reads them too. A table the proxy cannot read
  is logged and left out.
- Each acquisition is matched to a table row by its position in the stream and
  receives the encoding counters, the MRD flags, the dwell time and the
  encoding space reference, and the k-space trajectory when the k-space
  location changes across the readout, except on a Cartesian readout sampled
  on the flat top of its readout gradient alone. In a stack of slices, its
  position, the field-of-view centre the client sends, is moved along
  `slice_dir` by the `SlicePositions` entry its `SLC` indexes, to the centre of
  its slice, and by half a voxel along each axis of even matrix size, its
  samples given the phase of the same shift, so that the reconstruction grid
  is centred on the field of view (`SequenceTable.grid_offset_m`). When the client numbers its
  acquisitions, each `scan_counter` must follow the previous one by one; a gap
  or a repeat stops the series before it is reconstructed, since every later
  row would be shifted.

The flags are those the sequence's labels set, such as `IS_NAVIGATION_DATA`,
and the first-and-last flags (`FIRST_IN_SLICE`, `LAST_IN_SLICE` and the
others), derived from the counters. A reconstruction plugin selects the data a
reconstruction runs on by these flags.

## Trajectory integration

The k-space location of each sample is the integral of the sequence's
gradients, with block rotations applied, in 1/m. The table does not hold it for
the whole scan: it is integrated a run of consecutive readouts at a time, by
pypulseqpp's `Sequence.adc_kspace`, from the last excitation before the run.
An excitation resets k to zero at the pulse centre, so the samples that follow
it do not depend on the gradients played before it, and a run integrated from
there gives the k-space locations of the scan integrated from its first block.
A refocusing pulse reverses k rather than resetting it and does not begin an
integration, nor does an excitation in a block that also holds a readout.

An acquisition carries as its trajectory every axis its encoding space varies
along, up to the last, whether or not its own k moves along it: the line of a
PROPELLER blade that is played unrotated keeps its phase encoding in ky. The
partitions of a stack of spokes or spirals are Cartesian along z and placed by
their `kspace_encode_step_2` counter, so their kz is not part of the
trajectory. A reconstruction takes the trajectory in grid units, k times the
reconstructed field of view, through
{meth}`~pulserver.recon.ReconBuffer.grid_trajectory`.

A Cartesian readout carries a trajectory only when it samples the ramps of its
readout gradient. Sampled on the flat top alone, its samples are equally
spaced in k and placed by the encoding counters and `center_sample`, and an
encoding space whose readouts are all of that kind carries no trajectory.

Tabulating a design integrates every range once, for the echo sample of each
readout and the k-space axes its trajectory spans, which decide the header's
trajectory type. An acquisition's trajectory is integrated again when it is
enriched, from the range holding it, and the table keeps the ranges it
integrated last. The k-space locations the proxy holds therefore do not grow
with the length of the scan.
