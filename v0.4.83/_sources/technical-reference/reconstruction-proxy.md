# Reconstruction proxy implementation

This page specifies the reconstruction proxy's buffering and reconstruction
units, image formation, worker scheduling and MRD enrichment. The conceptual
model is introduced in {doc}`../explanations/reconstruction`.

(reconstruction-units)=
## Reconstruction units

A reconstruction processes the readouts of one image or a set of jointly
reconstructed images, such as the echoes of a slice. The encoding counters
and flags assigned during enrichment identify the readouts belonging to
each set. A *reconstruction unit* consists of readouts from one branch
and encoding space with identical slice, contrast, cardiac phase,
repetition, set and average counters. A branch is a category of readouts
that a plugin reconstructs separately, such as `imaging` or `navigator`.
The `segment` and user counters identify positions within a readout train
and do not separate units. Likewise, counters specified by the plugin's
`axes` parameter form axes of the k-space array within a unit rather
than separating units, for example the echoes of a multi-echo acquisition.

The runtime allocates a unit's imaging buffer on receipt of its first
imaging readout, using its encoding space in the MRD header. Subsequent
readouts are placed as described under {ref}`reconstruction-placement`.
The acquisition flags select the buffer according to the Gadgetron acquisition
bucket convention: parallel-imaging calibration readouts are placed in
`ref`, readouts flagged as both calibration and imaging in `ref` and
`data`, phase-correction readouts in neither, and other readouts in
`data`. Allocation of the calibration k-space buffer is deferred until
the unit closes, when the acquired line extent is known.

A unit closes after an acquisition with the end flag declared for its
branch has arrived at every index along the plugin's declared axes.
Enrichment sets a last-in flag for a counter within each combination of
encoding space and other image-selecting counters. Thus
`LAST_IN_SLICE` occurs once per echo or average of a slice, and a plugin
declaring those counters as axes waits for all of them. Readouts from
distinct units may be interleaved, for example in sequential-line
acquisitions of several slices: each slice closes upon receipt of its
own final readout.

Before calling the reconstruction hook, the runtime removes the closed
unit from the plugin's active buffers and releases it after reconstruction.
Buffer memory therefore scales with the number of simultaneously open units,
not the total series size. Units still open at the final acquisition or
end of the stream are reconstructed in opening order, using their respective
branches.

With `recon_in_worker` enabled, a dedicated worker thread reconstructs
closed units in closure order while `receive` continues placing readouts.
Each `receive` returns the outputs of the finished units, oldest first;
`flush` waits for outstanding units before calling `finish`. The
number of outstanding closed units, including the unit currently
undergoing reconstruction, is bounded by `RECON_BACKLOG`. Memory includes
the k-space buffers of outstanding and open units. Reconstruction outputs
are paired with their source units, so image headers use the corresponding
unit geometry as in inline reconstruction.

## Images

A {class}`~pulserver.recon.ReconResult` becomes an MRD image whose header the
runtime builds from the unit that produced it. The values of the image are those
of the array the plugin returned.

### Header

The MRD image field of view is that of the reconstruction space
corresponding to the unit's encoding space, in `(x, y, z)` order and mm.
For example, images reconstructed from the second encoding space use the
field of view from that encoding space. The image matrix is the shape of the
array returned by the plugin, corresponding to
{attr}`~pulserver.recon.ReconBuffer.image_shape` when the plugin uses
the reconstruction matrix of the encoding space.

Position, orientation (`read_dir`, `phase_dir`, `slice_dir`),
patient table position, physiology time stamps and user fields are copied
from the unit's *reference acquisition*. Following Gadgetron's convention,
this is the imaging acquisition closest to the k-space centre. The centre
index is `extent // 2` along the phase-encoding axis and, for encoded
spaces with more than one partition, along the partition axis
({ref}`reconstruction-placement`). The reference acquisition is selected
using Euclidean distance in grid positions, with the first placed
acquisition selected in case of a tie. The image acquisition time stamp
is the earliest time stamp among imaging acquisitions of the unit.

The plugin can obtain the reference acquisition from
{attr}`~pulserver.recon.ReconBuffer.reference` or override it by
specifying a reference acquisition in `ReconResult.reference`.

### Values

MRD image values are stored as returned by the plugin, except for numerical
type conversion to `float32` for real floating-point data and
`complex64` for complex data. Integer data retain their type. No
normalization or intensity scaling is applied: intensity ratios between
images of a series (for example between echoes or frames) are preserved
in the units of the reconstruction.

A `(z, y, x)` result produces one MRD image per partition. The meta
attributes `ArrayMinimum` and `ArrayMaximum` of each image record the
minimum and maximum finite values of the original result, or of its
magnitude for complex data.

(dicom-pixel-values)=
### DICOM pixel values

For `dicom=True`, the runtime converts the result to integer pixel
data. DICOM rescale attributes define the mapping from stored pixels to
the returned image values:
`value = stored × RescaleSlope + RescaleIntercept`. A common mapping is
used for images of the same DICOM series (images sharing an
`image_series_index`), unless explicitly overridden.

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

Each `series_index` identifies a separate DICOM series. The first series uses the identity in the MRD header. Subsequent series receive derived series UIDs and, on GE systems, the series number `100 × measurementID + k`, where `k` indexes the series after the first. Results with `image_type="rgb"` are stored as DICOM secondary captures.

(reconstruction-placement)=
## Placement

The readouts of a Cartesian encoding space are placed as Gadgetron's
acquisition bucket places them.

Along the readout axis, the buffer aligns samples by their echo centre.
Samples with indices from `discard_pre` to
`number_of_samples - discard_post` are copied so that `center_sample`
corresponds to buffer index `N // 2`. Here `N` is the buffer length
along the readout axis. For a full first echo
(`center_sample == number_of_samples // 2`), `N` is its sample count;
otherwise, `N` is the encoded readout matrix size. This aligns readouts
with different sampled fractions of an echo. Samples added by a gadget
to complete the echo and marked as discarded are excluded from placement.
`ReconBuffer.readout` identifies the first and last placed samples.
An acquisition is rejected if its placed samples exceed the buffer bounds.

Along the phase-encoding and partition axes, each counter is mapped to
`counter - center + extent // 2`, where `extent` is the encoded
matrix size along the axis and `center` is the centre of its encoding
limit. This places the k-space centre at index `extent // 2`,
independently of vendor counter numbering, for undersampled, partial
Fourier and offset-numbered acquisitions. The partition axis is shifted
only when the encoded space contains more than one partition. Counters
mapped outside the grid cause an error. Calibration buffers use the same
placement rule and are sized to the acquired line extent; their `origin`
identifies the first calibration line on the imaging grid.

In a non-Cartesian encoding space, readouts are aligned to the end of the
readout axis. The encoding counters identify views, and the trajectory
stored by the buffer defines the k-space position of every sample.

Two gadgets prepare Cartesian readouts for placement:
{class}`~pulserver.recon.ZeroFillAsymmetricEcho` zero-fills a partial
echo to a full echo symmetric about `center_sample` and marks the
appended zeros as discarded;
{class}`~pulserver.recon.RemoveReadoutOversampling` crops a full echo
to the reconstruction readout field of view. The oversampling factor is
the ratio of encoded to reconstructed readout field of view. A gadget
specifies the echo geometry of its output by modifying the acquisition's
`center_sample`, `discard_pre` and `discard_post`. The acquisition
provided to the gadget is a copy; neither the original stream record
nor `ReconData.acquisitions` is modified.

## Workers

The proxy assigns each series to a worker process using the
reconstruction plugin named in the client's configuration. Plugin choice
is independent of the stored design; different plugins can reconstruct
data from the same scanner sequence. The worker exits after processing
one series, releasing the host and GPU allocations. To reduce the overhead
of importing the reconstruction engine, which takes seconds, the proxy
maintains spare processes that have already imported it.

The series of one exam share a host-local exam cache directory. This
persistent cache allows one reconstruction to store calibration data
or other artifacts for subsequent series of the exam. The exam identifier
is taken from the MRD header. Sharing is host-wide rather than proxy-local,
since a reconstruction computer may run separate proxies for several
acquisitions. The directory is deleted when no series of the exam is
undergoing reconstruction on the host.

The common map attributes of the reconstruction context are `b0_map`
(off-resonance in Hz), `b1_map` (transmit field as a fraction of the
prescribed value) and `coil_sensitivities` (receive sensitivity of each
coil, represented by `CoilSensitivities`). A calibration hook publishes
the measured map by assigning the corresponding attribute and a later
hook reads the map from the context. `None` indicates that the map is
unavailable in the exam cache.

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

The context accepts only these shared-map attribute names;
unrecognized names raise an error instead of creating unused cache entries.
Other plugin-specific artifacts should be stored in `context.exam`
under dedicated keys, for example `NOISE_COVARIANCE` for a noise
calibration.

The number of simultaneous reconstructions is constrained by a number
of slots, determined from available memory unless explicitly configured.
The proxy identifies GPUs from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`
and assigns one GPU per slot, with one series per GPU unless configured
otherwise. The worker's GPU is available as `context.device`. GPU slots
are used only if bartorch can execute on the device, as verified once in
a separate child process to avoid importing GPU libraries in the proxy.
If GPU execution is unavailable (for example a bartorch installation
without `bartorch[cu12]`), the proxy logs the reason and uses host slots
instead. Workers are ordinary processes and may launch child processes
of their own.

The memory budget for a series is estimated from the k-space that may be
buffered at once using the dimensions in the MRD header: receiver channels
(six virtual channels for `pics`) times contrasts, averages, slices,
encoded phase-encoding lines, encoded partitions and reconstructed readout
samples, multiplied by 8 bytes per sample. The budget is at least the
default of 48 GiB. If the estimated buffers exceed total physical memory,
the proxy rejects the series, reads the remainder of the stream and reports
the reason to the client. With `--save-data`, the data are available for
offline reconstruction. If all slots are occupied, or if another series
is running and the available memory is insufficient for the budget,
the incoming series is enriched and written to disk, then replayed to a
worker when both a slot and sufficient memory become available. A series
within physical memory that arrives when no other series is running
starts immediately. The client connection remains open until the
corresponding results can be sent.

The proxy forwards images, DICOM datasets and text messages from the worker
as they are produced once the client stream has completed successfully
(with a `CLOSE` or a last acquisition flagged `LAST_IN_MEASUREMENT`).
Earlier outputs, including those from a unit ending on the last readout,
are buffered until completion is established. For a prematurely terminated
stream, the series is rejected and all buffered outputs discarded; for
example, a scan stopped without either completion marker after the last
readout returns no images. If a worker stops reading (for example
following a plugin error), the proxy reads and discards the remaining
stream so that its diagnostic can reach the client after the stream ends.
When a worker stops reading after receiving a final acquisition flagged
`LAST_IN_MEASUREMENT`, the series remains valid; a trailing physiological
waveform is discarded. Closing either connection closes the other.
After the client completes the stream, the proxy waits for the worker
without a time limit unless configured with a reconstruction timeout;
on expiry the worker is terminated and the reason returned to the client.

## Enrichment

The MRD header identifies the design used for acquisition
({doc}`../explanations/architecture`). The proxy loads its sequence
chain and constructs a {class}`~pulserver.proxy.SequenceTable` containing
readouts in execution order. It enriches the header and acquisition stream
using this table.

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

The trajectory contains coordinates for each axis of its encoding space up
 to the highest varying axis, even if an individual readout has a constant
 coordinate on that axis: the line of a
PROPELLER blade that is played unrotated keeps its phase encoding in ky. The
partitions of a stack of spokes or spirals are Cartesian along z and placed by
their `kspace_encode_step_2` counter, so their kz is not part of the
trajectory. A reconstruction takes the trajectory in grid units, k times the
reconstructed field of view, through
{meth}`~pulserver.recon.ReconBuffer.grid_trajectory`.

A Cartesian readout requires explicit trajectory coordinates only when ADC sampling extends onto the readout-gradient ramps. Flat-top samples lie on a uniform k-space grid determined by the encoding counters and `center_sample`. An encoding space containing only flat-top readouts needs no explicit trajectories.

Tabulating a design integrates every range once, for the echo sample of each
readout and the k-space axes its trajectory spans, which decide the header's
trajectory type. An acquisition's trajectory is integrated again when it is
enriched, from the range holding it, and the table keeps the ranges it
integrated last. The k-space locations the proxy holds therefore do not grow
with the length of the scan.
