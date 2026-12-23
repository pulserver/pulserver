# Shipped reconstructions

This page describes the ten built-in reconstruction plugins and their image
correction methods. The plugin catalog, scanner-console pairings and user
parameters are listed in {doc}`../api/zoo`.

Each reconstruction returns its numerical output without intensity scaling,
apart from the image corrections described below. The plugins perform
prewhitening ({class}`~pulserver.recon.Prewhiten`), compress acquisitions
with more than six receive channels to six virtual channels, and return
volumes as one image per partition.

- `pics` and `pics_noncart` compress readouts on arrival
  ({class}`~pulserver.recon.CompressChannels`). In the absence of
  calibration readouts, `pics_noncart` estimates the basis from the leading
  imaging readouts.
- Other plugins compress each reconstruction unit separately
  ({class}`~pulserver.recon.CoilCompression`).

(shipped-reconstructions)=
## Corrections

Each built-in reconstruction plugin applies image corrections in the following order
({class}`~pulserver.recon.Corrections`):

### Fermi filter

A radial Fermi window is applied to the reconstructed complex image in
k-space, along the encoded axes (`fermi_filtered`). The window reaches
half height at the Nyquist boundary, with a transition width equivalent
to ten samples along the longest axis. For fully sampled data reconstructed
with a linear transform, this is equivalent to apodizing the acquired
k-space. Applying the window after reconstruction preserves the relative
weight of data consistency and regularization and filters inferred and
measured k-space consistently. For stacks of non-Cartesian planes,
partition filtering precedes the partition transform and in-plane
filtering follows the individual plane reconstructions. Each slice in a
multiband unit is filtered independently in its own plane.

DICOM history entry `FERMI`; recon parameter `KSpaceFilter`; plugin argument `kspace_filter`.

### Gradient nonlinearity

Gradient-nonlinearity correction resamples the image using the gradient
coil coefficients supplied as `gradient_coefficients` in the MRD header
(`gradient_unwarped`). For 2D acquisitions, including each slice of a
multiband unit, correction is performed in the acquisition plane at the
slice's position. The correction transform for each slice geometry is
computed once per series.

DICOM history entry `GRADUNWARP`; recon parameter `GradientUnwarp`; plugin argument `gradient_unwarp`.

### Receive field

Magnitude images are divided by a receive bias field estimated using N4
from the first magnitude image for each slice-set pair
(`IntensityCorrection`). The same field is applied to subsequent
contrasts and repetitions to preserve the intensity ratios across echoes
and time points.

By default, the N4 B-spline mesh is fitted at four levels. This removes
the central brightness associated with a head coil at 7 T, but can reduce
contrast between distinct compartments, such as phantom vials. Using
two levels (`IntensityCorrectionLevels` 2) better preserves these
ratios but retains the central shading, making it appropriate for
quantitative phantom work. N4 is skipped if the largest connected object
component accounts for less than half of the object (for example
individual vials in air), or if the object occupies less than 1 % of
the image. In these cases the separation of contrast from shading is
unreliable. For 2D multislice data, including multiband units, a separate
field is estimated per slice and normalized to mean 1 within its own
object mask. Intensity ratios between slices are therefore not
preserved. The mask is obtained by Otsu thresholding of the log
magnitude followed by hole filling, including low-intensity central
regions of the head.

For the EPI (`epi`) reconstruction, the field is instead estimated from the proton-density image of
the calibration and saved in the exam cache. Subsequent `pics` series
can obtain their slice-specific correction from the cache, separating
receive-field variation from contrast-dependent intensity variation.
Real, imaginary and phase images and maps derived from them by `qsm`
are not divided by this field.

DICOM history entry `N4`; recon parameter `IntensityCorrection`; plugin argument `intensity_correction`.


The recon parameters and plugin arguments that turn a step off are in
{doc}`../api/zoo`;
`IntensityCorrectionLevels` is four where absent.

When a series starts, the log states which steps are on and why any is off, such
as a header that states no gradient coil table, and each step logs a line when
it corrects the series' first image. A step that cannot run, such as the receive
field without SimpleITK, sends the image on as it was and logs why.

## Plugins

### `pics`

Reconstructs one image per slice, contrast, cardiac phase, set and
repetition, summing averages. Gadgets prewhiten the acquisitions, compress
to six virtual channels using leading calibration readouts, zero-fill
partial echoes, and remove readout oversampling before buffering
(`Prewhiten`, `CompressChannels`, `ZeroFillAsymmetricEcho`,
`RemoveReadoutOversampling`). Encoding counters determine k-space
placement.

Each image is reconstructed using wavelet-regularized SENSE
(`bart pics -R W`). Coil sensitivities are obtained from
{func}`~pulserver.recon.coil_maps` using the unit's calibration
(`bart nlinv --phase-pole PHASE_POLE_STEP`), then saved maps for the
slice or the exam. If none are available, maps are estimated from the
unit's own low-resolution centre. Locally estimated calibrations and
fallback estimates are logged, with a warning and diagnostic if the
series' calibration was rejected.

For a partial-Fourier axis, a second solve constrains the reconstruction
to a real image multiplied by the phase estimated in the first solve from
the symmetric sampled region around k-space centre (homodyne phase).
Conjugate symmetry of the real component provides the missing data.
For multi-contrast acquisitions, the real and imaginary component images
are returned as series 1 and 2, respectively, in addition to magnitude
series 0. For partial-Fourier data these images use the estimated homodyne
phase. Calibration-only reconstruction units store maps without returning
images. The plugin rejects non-Cartesian encoding spaces, including
wave-CAIPI volumes.

### `cine`

Jointly reconstructs all cardiac phases of a 2D Cartesian slice using
ADMM with wavelet and temporal total-variation regularization and a
shared set of coil sensitivity maps. Supported temporal arrangements
(`Gating`, `Ordering` and `CardiacPhases` reconstruction parameters)
include:

- Prospective: cardiac phases identified by the `PHS` label. Beats with
  non-median intervals are stretched to the median interval and readouts
  after the next trigger are discarded.
- Retrospective: readouts are assigned to a beat using the recorded
  triggers. Systole (`SYSTOLE_FRACTION` of the median beat, scaled by the
  square root of the interval) and diastole are mapped independently onto
  the median beat.
- Golden free-running: cardiac phase binning of a golden-ordered series,
  or temporal reconstruction of real-time frames of such a series.
- Interleaved real-time: frames identified by `PHS` with the same
  temporal regularization as golden real-time frames.

Beats with intervals differing from the median by more than
`ARRHYTHMIA_REJECTION` times the median are rejected, but their data are
used to fill cardiac phases of a line not sampled by regular beats.

### `pics_train`

Uses the `pics` reconstruction for readouts whose `contrast` counter
(`ECO`) identifies their position in an echo train or inversion shot.
Readouts corresponding to the same position contribute to a single image.
Channel compression is performed on complete units to accommodate
interleaved imaging and calibration lines.

### `pics_wave`

Extends `pics` to wave-CAIPI volumes. The wave trajectory is
calculated from the phase-encoding k-space coordinates of a wave readout
relative to its corresponding wave-free calibration line. Gradient scale
and delay are fitted to the calibration region
(`bartorch.linop.wave_calibrate`), and the calibrated trajectory is used
to construct the point-spread function (`bartorch.linop.wave_psf`).
The plugin reconstructs the volume with wavelet-regularized SENSE
(`bart pics -R W`, `bartorch.linop.WaveSense`) using sensitivity maps
estimated by NLINV from the calibration region. It retains the readout
oversampling into which the wave spreads the image. A plugin using
compact buffers reconstructs the sampled readouts directly without the
grid. Wave-free acquisitions and calibration series follow `pics`.

### `pics_train_wave`

Combines `pics_train` for acquisitions with readouts indexed by train
position and `pics_wave` for wave-CAIPI volumes.

### `pics_noncart`

Uses the `pics` reconstruction approach for radial, spiral and
stack-of-planes trajectories. Each reconstruction unit combines all
segments in one wavelet-regularized non-Cartesian SENSE solve
(`bart pics -t -R W`). Sensitivity maps are estimated once per slice
and set from samples near the k-space centre
(`bart nlinv --phase-pole PHASE_POLE_STEP -t`). Trajectories encoding
the partition direction without a separate partition axis, and
stack-of-planes trajectories whose shot indices encode partitions,
are reconstructed as volumes.

Maps are represented as k-space kernels on the low-resolution estimation
grid rather than as zero-filled images on the reconstruction grid
(`bartorch.maps_to_kernels`, `kernels=True`). The encoding operator,
`bartorch.linop.NoncartesianSense`, uses the trajectory on
`context.device` and the remaining inputs on the host.

### `pics_noncart_train`

Uses `pics_noncart` for trains of excitations. The `contrast`
counter (`ECO`) identifies position within the train, and all readouts
with the same position contribute to one image.

### `epi_2d`

- 2D slice and multiband EPI readouts are prewhitened and compressed using geometric coil
  compression (`CompressChannels`, BART `cc -G`), with a distinct basis
  at each readout position. Compression uses batches of
  `EPI_COMPRESSION_BATCH` readouts on the reconstruction device. For a
  field pair with a different readout matrix, the basis is interpolated
  by position onto its readout grid. The accelerated virtual coil count
  (`EPI_VIRTUAL_COILS_ACCELERATED`) is used for joint acceleration at
  least `EPI_ACCELERATED_SOLVE`, computed from the in-plane line step,
  partition step and number of bands across the unit's shots (for a
  CAIPI slab, from sampled line-partition pairs, e.g. R 4 × 2 = 8).
  Ramp-sampled readouts are resampled using their k-space trajectories,
  followed by odd/even phase correction using the blip-free reference
  train or shot navigator (`bart` ramp operator,
  `estimate_epi_echo_phase`, `estimate_epi_phase`).
- The first reference or navigator also gives the read-gradient delay, by which every later readout's trajectory is delayed before it is resampled.
- Coil sensitivity maps are estimated once for the slice stack by nonlinear inversion (`nlinv`) of the initial FLEET EPI calibration shots. Each slice and polarity is calibrated separately; polarity-specific maps unfold the corresponding images. Crop the maps to their support using `EPI_MAP_CROP` and `EPI_MAP_MARGIN_MM`. When a single-band reference (SBRef, set 4) becomes available for a slice, missing lattice lines are filled by SPIRiT using its calibration. Nonlinear inversion of the reference then updates that slice's sensitivity maps; the reference itself is not returned as an image.
- Single-shot acquisitions are reconstructed by GRAPPA interpolation followed by a least-squares SENSE coil combination (`bartorch.linop.MultiplySum` adjoint). For multiband data, split-slice GRAPPA (`bartorch.linop.SliceGrappa`) first separates the bands using kernels estimated from their SBRefs. In-plane GRAPPA (`bartorch.linop.Grappa`) uses the corresponding slice calibration.
- A segmented unit, or one without a GRAPPA calibration, is solved by SENSE at `EPI_LINEAR_L2` (`l2`), the same linear map for every volume, in closed form per aliasing set where its lattice allows (`bartorch.apps.SenseUnfolding`), otherwise `EPI_LINEAR_ITERATIONS` conjugate-gradient steps from zero.
- Unacquired partial-Fourier lines are left zero-filled.
- Segmented acquisitions (`SEG`) use a MUSE-like reconstruction (Chen et al. 2013) with shot-dependent phase. Parameterize each shot's phase relative to the first using in-plane Legendre polynomials of degree `SHOT_PHASE_ORDER` for each band. Fit these parameters by Gauss–Newton using the slice's SBRef, the forward planes of the field pair for a forward-encoded acquisition, or the SENSE reconstruction of the first shot. Alternate phase estimation with the joint reconstruction (`bartorch.tools.shot_encoding`) until the data residual stabilizes; retain the phases only if they reduce the residual. With `Epi2dRecon(shot_phase=False)`, reconstruct the shots jointly without shot-dependent phase.
- For multiband acquisitions with calibration for all constituent slices, apply filtering and image corrections separately to each reconstructed slice.
- The phase-encode-reversed reference set is reconstructed and sent as no image.
- With PyHySCO installed (GPL-3.0, optional; included in the Docker
  image), the plugin estimates one displacement field from the initial
  field pair. It reconstructs the forward and reverse encodings
  (sets 2 and 3) without returning their images. For a fully encoded
  pair it uses root-sum-of-squares images (`bartorch.rss`) rather than
  SENSE images, since maps from undistorted calibration could bias the
  estimated displacement toward zero. The initial displacement is zero;
  profile-based prealignment is omitted to avoid errors from fat and
  wraparound.

  The pair is a spin-echo pair by default (`FieldPairSpinEcho`), or
  a gradient-echo pair. The gradient-echo intensity term is weighted by
  `kappa = 1 - TE/T2*` to model signal pileup as
  `1 + kappa db/dy`. This weight applies to the fit (using the pair's
  own `FieldPairEchoTime` when present) and every unwarp (using
  `TrainEchoTime` or the first `TE`), with `PAIR_T2STAR` = 28 ms
  (grey matter at 7 T). A spin-echo pair uses the full Jacobian for
  fitting. `Epi2dRecon(t2star=None)` retains the full Jacobian and
  `jacobian_weight` sets kappa explicitly; the spin-echo pair of a
  diffusion scan uses the full Jacobian.

  The field, interpolated between field-pair planes, corrects every
  image and is stored in the exam cache. A subsequent series without a
  field pair can reuse it when the slice direction, in-plane matrix and
  FOV, dwell time and phase-encoding line step match. For separately
  designed pairs (e.g. 3D EPI `field_pair_n_x`, etc.), the series reports
  the pair's own `FieldPairEchoSpacing`, `FieldPairLineStep` and the
  imaging `TrainEchoSpacing`, `TrainLineStep`. For different sampling,
  the field is rescaled by the ratio of displacements per Hz
  (echo spacing divided by line step, multiplied by phase-encoding
  field of view) and linearly resampled onto the target grid
  (`bartorch.interpolate`). Correction adds the DICOM history entry
  `HYSCO`; unavailable PyHySCO or a missing field pair generates a
  warning explaining why correction is omitted.
- A unit closes at the last readout of its slice (`EPI_UNIT_ENDS`) and is reconstructed in a worker thread while the readouts that follow are taken in (`recon_in_worker`).

### `epi_3d`

- 3D slab EPI readouts are prewhitened and compressed using geometric coil
  compression (`CompressChannels`, BART `cc -G`), with a distinct basis
  at each readout position. Compression uses batches of
  `EPI_COMPRESSION_BATCH` readouts on the reconstruction device. For a
  field pair with a different readout matrix, the basis is interpolated
  by position onto its readout grid. The accelerated virtual coil count
  (`EPI_VIRTUAL_COILS_ACCELERATED`) is used for joint acceleration at
  least `EPI_ACCELERATED_SOLVE`, computed from the in-plane line step,
  partition step and number of bands across the unit's shots (for a
  CAIPI slab, from sampled line-partition pairs, e.g. R 4 × 2 = 8).
  Ramp-sampled readouts are resampled using their k-space trajectories,
  followed by odd/even phase correction using the blip-free reference
  train or shot navigator (`bart` ramp operator,
  `estimate_epi_echo_phase`, `estimate_epi_phase`).
- The first reference or navigator also gives the read-gradient delay, by which every later readout's trajectory is delayed before it is resampled.
- The coil sensitivities are estimated once by nlinv from the slab calibration the scan opens with (each polarity's maps unfolding the images of its set), cropped to their support (`EPI_MAP_CROP`, widened by `EPI_MAP_MARGIN_MM`).
- Each excitation has its phase, a constant and a linear term across the readout, fitted from its navigator, scaled from the navigator's echo time to the train's (`TrainEchoTime` over `NavigatorEchoTime`), and removed from its readouts as they arrive.
- A slab whose shots are not posed is filled on its CAIPI lattice by GRAPPA (`bartorch.linop.Grappa`, kernels fitted once per lattice to the forward slab calibration) and combined by its maps (`bartorch.linop.MultiplySum` adjoint).
- For segmented slabs, jointly estimate the image and shot-dependent rigid motion from the acquired data (mcSENSE, Chen, Wu and Chiew 2024). The encoding assumes motion of the object relative to stationary coils. Estimate the poses using `bartorch.tools.estimate_rigid_motion` on the central `SHOT_MOTION_CENTRE` of k-space; `bartorch.tools.ShotSense` implements Fourier-shear encoding. Reuse the base encoding across the series and update poses per volume. Reconstruct each volume in the reference frame of its first shot; inter-volume motion is handled by series realignment. With `Epi3dRecon(shot_motion=False)`, assume a common pose and interpolate the slab by GRAPPA.
- A slab without a GRAPPA calibration is solved by SENSE at `EPI_LINEAR_L2`, in closed form per aliasing set where its lattice allows (`bartorch.apps.SenseUnfolding`), otherwise by `EPI_LINEAR_ITERATIONS` conjugate-gradient steps.
- The lines partial Fourier leaves out stay zero.
- The field pair's planes lie on the slab's partitions and take the slab's maps at their partition, held until the slab calibration is estimated.
- With PyHySCO installed (GPL-3.0, optional; included in the Docker
  image), the plugin estimates one displacement field from the initial
  field pair. It reconstructs the forward and reverse encodings
  (sets 2 and 3) without returning their images. For a fully encoded
  pair it uses root-sum-of-squares images (`bartorch.rss`) rather than
  SENSE images, since maps from undistorted calibration could bias the
  estimated displacement toward zero. The initial displacement is zero;
  profile-based prealignment is omitted to avoid errors from fat and
  wraparound.

  The pair is a spin-echo pair by default (`FieldPairSpinEcho`), or
  a gradient-echo pair. The gradient-echo intensity term is weighted by
  `kappa = 1 - TE/T2*` to model signal pileup as
  `1 + kappa db/dy`. This weight applies to the fit (using the pair's
  own `FieldPairEchoTime` when present) and every unwarp (using
  `TrainEchoTime` or the first `TE`), with `PAIR_T2STAR` = 28 ms
  (grey matter at 7 T). A spin-echo pair uses the full Jacobian for
  fitting. `Epi3dRecon(t2star=None)` retains the full Jacobian and
  `jacobian_weight` sets kappa explicitly; the spin-echo pair of a
  diffusion scan uses the full Jacobian.

  The field, interpolated between field-pair planes, corrects every
  image and is stored in the exam cache. A subsequent series without a
  field pair can reuse it when the slice direction, in-plane matrix and
  FOV, dwell time and phase-encoding line step match. For separately
  designed pairs (e.g. 3D EPI `field_pair_n_x`, etc.), the series reports
  the pair's own `FieldPairEchoSpacing`, `FieldPairLineStep` and the
  imaging `TrainEchoSpacing`, `TrainLineStep`. For different sampling,
  the field is rescaled by the ratio of displacements per Hz
  (echo spacing divided by line step, multiplied by phase-encoding
  field of view) and linearly resampled onto the target grid
  (`bartorch.interpolate`). Correction adds the DICOM history entry
  `HYSCO`; unavailable PyHySCO or a missing field pair generates a
  warning explaining why correction is omitted.
- A slab, whose design writes no slice counter, closes at the last readout of its repetition or set (`EPI_UNIT_ENDS`), and is reconstructed in a worker thread while the next is read (`recon_in_worker`).

### `qsm`

Reconstructs multiecho 3D gradient-echo acquisitions. `pics` first
reconstructs the component echoes, but they are not returned individually.
After the final echo of a volume, fast-qsm (optional dependency)
reconstructs the quantitative maps. Without fast-qsm, only the root sum
of squares is returned. The following two series are common to all
anatomical presets:

- 3: root sum of squares over the intensity-corrected echo magnitudes.
- 4: T2* map of the entire object.

Additional reconstructions depend on the `QsmAnatomy` parameter:

- 0 (phantom): QSM by PDF and MEDI+0, referenced to water (series 5).
- 1 (brain): QSM by V-SHARP and iLSQR in the SynthStrip brain mask
  (series 5; FreeSurfer weights at `share/fastqsm/synthstrip.1.pt` in
  the site library or environment, or supplied via
  `FASTQSM_SYNTHSTRIP_WEIGHTS`); minimum-intensity projection of SWI
  (series 6) using the echo nearest `SWI_TE_3T` scaled by 3 T / B0;
  and the DECOMPOSE paramagnetic (series 8) and diamagnetic (series 9)
  component susceptibilities.
- 2 (body): QSM by mask-free total field inversion (series 5) and
  SWI (series 6) as for brain.

The maps are sent in the specified series order, maintaining consistent
series numbering between scans of the same anatomical preset on GE
systems, which number the images by arrival from
`100 × measurementID + 1`. A single-echo scan returns the magnitude
image from `pics_wave`. QSM acquisitions require full k-space sampling,
since the partial-Fourier reconstruction constrains the echoes to be real
and removes the field-induced phase.

A plugin file that re-exports one under another name,
`from pulserver.recon.handlers.pics import PLUGIN`, is the same reconstruction.
