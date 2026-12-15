# Shipped reconstructions

The ten reconstruction plugins pulserver ships, and the corrections each applies
to its images. The table of the plugins, with the console's pairing, is in
{doc}`../../api/zoo`; the user-facing switches are in
{doc}`../../user-guide/reconstruction-plugins`.

Every shipped plugin returns the values of its transform or solve, unscaled but
for the corrections below. Each whitens its readouts with
{class}`~pulserver.recon.Prewhiten`, compresses more than six receive channels
to six virtual channels, and sends a volume as one image per partition:

- `pics` and `pics_noncart` compress the readouts as they arrive
  ({class}`~pulserver.recon.CompressChannels`); `pics_noncart` takes the basis
  from its first readouts where the scan has no calibration readouts.
- The others compress a unit at a time
  ({class}`~pulserver.recon.CoilCompression`).

(shipped-reconstructions)=
## Corrections

Every shipped plugin corrects each image in three steps, in this order
({class}`~pulserver.recon.Corrections`):

### Fermi filter

The k-space of the complex image the solve returns, over its encoded axes, is multiplied by a radial Fermi window, half height at the Nyquist edge and a transition of ten samples of the longest axis (`fermi_filtered`); for a linear reconstruction of fully sampled k-space this is the apodization of the acquired k-space. The window multiplies the solved image's k-space rather than the measured samples because, before a regularised solve, it would reweight the data term against the regularisation and leave the k-space the solve fills in unfiltered beside filtered samples. A stack of non-Cartesian planes, whose planes are solved apart, is filtered along its partitions before they are transformed and in its plane after; the bands of a multiband unit, slices several slices apart, each in its own plane

DICOM history entry `FERMI`; recon parameter `KSpaceFilter`; plugin argument `kspace_filter`.

### Gradient nonlinearity

The image is resampled from where its voxels were acquired to where they belong, from the gradient coil's table the header states as `gradient_coefficients` (`gradient_unwarped`); a 2D slice in its plane, and each band of a multiband unit in its own plane at its own position. The correction of each slice position and orientation is built once per series

DICOM history entry `GRADUNWARP`; recon parameter `GradientUnwarp`; plugin argument `gradient_unwarp`.

### Receive field

The magnitude images are divided by the field N4 estimates from the first magnitude image of each slice and set (`IntensityCorrection`); later contrasts and repetitions take the same field, so echoes and time points keep their intensity ratios. The field is fitted at four levels of N4's B-spline mesh, which removes the centre-bright shading of a head coil at 7 T and compresses the intensity ratios between separate compartments, such as the vials of a phantom, towards one; at two levels (`IntensityCorrectionLevels` 2) it keeps those ratios and leaves that shading, the setting for quantitative phantom work. An image whose object falls apart into separate compartments, its largest connected part less than half of it, such as a few vials in air, is not divided, since N4 cannot tell their contrast from shading; nor is one whose object is under a hundredth of the image. Each slice of a 2D multi-slice series, each band of a multiband unit included, takes a field of its own, normalised to mean 1 inside that slice's object, so intensity ratios between slices are not kept. The mask the field is fitted over is Otsu's threshold of the log magnitude, its holes filled, so the dim centre of a head under a close-fitting array's bright rim is inside it. An `epi` slice is divided instead by the field N4 finds in its calibration's proton-density image, which the exam keeps; a later `pics` series takes the field of its slice from there, so a contrast that nulls or brightens a tissue, which N4 cannot tell from shading, is divided by a field measured where the contrast is flat. Real, imaginary and phase images, and the maps `qsm` makes from them, are not divided

DICOM history entry `N4`; recon parameter `IntensityCorrection`; plugin argument `intensity_correction`.


A recon parameter of 0, `off`, `false` or `no` turns its step off, and any other
number, `on`, `true` or `yes` on; without one, the plugin's argument decides,
and every argument defaults to on. `IntensityCorrectionLevels` states the
fitting levels of the receive field, four where absent.

When a series starts, the log states which steps are on and why any is off, such
as a header that states no gradient coil table, and each step logs a line when
it corrects the series' first image. A step that cannot run, such as the receive
field without SimpleITK, sends the image on as it was and logs why.

## Plugins

### `pics`

One image per slice, contrast, cardiac phase, set and repetition, averages summed, from readouts placed by their encoding counters, whitened, compressed to six virtual channels from the calibration readouts that lead the scan, completed to full echoes and cropped to the reconstruction field of view as they arrive (`Prewhiten`, `CompressChannels`, `AsymmetricEcho`, `RemoveReadoutOversampling`). Each image is solved as `bart pics -R W` over the coil sensitivities of {func}`~pulserver.recon.coil_maps` (`bart nlinv --phase-pole PHASE_POLE_STEP` of the unit's calibration readouts, else the maps stored for its slice or the exam's, else a fit to the unit's own low-resolution centre); maps estimated from calibration readouts are logged, and a fit to the unit's own centre is logged with why no other source served it, as a warning where the series' own calibration was refused. An image with a partial-Fourier axis is solved again for a real image times the phase of the first solve over the k-space sampled on both sides of the centre (the homodyne phase), so the k-space it leaves unsampled is the conjugate of what it samples. A scan of more than one contrast also sends the real and imaginary parts of each image, series 1 and 2 beside the magnitude's 0; with partial Fourier their phase is that phase. A unit of calibration readouts only makes no image and stores its maps. A unit of a non-Cartesian encoding space, such as a wave-CAIPI volume, is refused.

### `cine`

Every frame of a 2D Cartesian slice solved together by ADMM over a wavelet and a temporal total-variation term, the frames sharing the coil maps: cardiac phases labelled `PHS` (prospective), interpolated from readouts placed in their beat by the recorded triggers, systole (`SYSTOLE_FRACTION` of the median beat, scaled with the square root of the interval) and diastole mapped separately onto the median beat (retrospective), binned from a golden free-running series, real-time frames of a golden series, or the interleaved real-time frames labelled `PHS`, regularised in time as golden real-time frames are; beats whose interval differs from the median by more than `ARRHYTHMIA_REJECTION` of it are rejected, and fill only the cardiac phases of a line no regular beat reaches; a prospective beat off the median is stretched to the median beat, and its readouts after the next trigger are dropped. Follows the `Gating`, `Ordering` and `CardiacPhases` recon parameters.

### `pics_train`

`pics`'s images from readouts that number their place in an echo train or an inversion shot (`contrast`, `ECO`), merged so that the readouts of every place fill one image; its channels are compressed a unit at a time, as a train mixes calibration and imaging lines.

### `pics_wave`

`pics`'s images, and those of wave-CAIPI volumes: the readouts' wave, their k-space along the phase encodes less that of the wave-free calibration readout of the same line, is fitted to the calibration region for its gradient scale and delay (`bartorch.linop.wave_calibrate`), its point-spread function made from it (`bartorch.linop.wave_psf`), and the volume solved as `bart pics -R W` through it (`bartorch.linop.WaveSense`) over nlinv maps of the calibration region, the readout oversampling the wave spreads the image into kept. A plugin of compact buffers solves its whole sampled readouts without the grid. The wave-free scans and calibrations of a wave scan are `pics`'s.

### `pics_train_wave`

`pics_train`'s images, a wave-CAIPI volume's as `pics_wave` makes them.

### `pics_noncart`

The images of `pics` for a radial or spiral trajectory or a stack of them, each solved as `bart pics -t -R W` over `bart nlinv --phase-pole PHASE_POLE_STEP -t` sensitivities of the unit's samples near the k-space centre, fitted once per slice and set. The readouts of every segment of a unit enter one solve; a trajectory that encodes the partition direction without a partition axis, and a stack, its partitions the kz encodes of its shots, are each solved as one volume.

The coil sensitivities are kept as their k-space kernels on the grid they were fitted on, the low-resolution centre, rather than as zero-filled maps on the image grid, and are applied with `kernels=True` (`bartorch.maps_to_kernels`). The encoding, `bartorch.linop.NoncartesianSense`, is built with the trajectory on `context.device` and the rest on the host.

### `pics_noncart_train`

`pics_noncart`'s images from readouts that number their place in a train of excitations (`contrast`, `ECO`), merged so that the readouts of every place fill one image.

### `epi_2d`

- Images from 2D slice and multiband EPI readouts, each whitened, projected, `EPI_COMPRESSION_BATCH` at a time on the reconstruction's device, onto the virtual channels of a geometric basis, one per position along the readout on the readout's grid, resampled by position onto the readout grid of a field pair on its own matrix (`CompressChannels`, BART `cc -G`, `EPI_VIRTUAL_COILS_ACCELERATED` of them where the header's acceleration per joint solve, in-plane line step times partition step times bands over every shot of the unit, a CAIPI slab counted by the line-partition pairs it reads (R 4 x 2: 8), is at least `EPI_ACCELERATED_SOLVE`), resampled off its ramps onto the matrix along its k-space trajectory and corrected for its odd/even phase as it arrives, against the blip-free reference train or the shot's navigator (`bart` ramp operator, `estimate_epi_echo_phase`, `estimate_epi_phase`).
- The first reference or navigator also gives the read-gradient delay, by which every later readout's trajectory is delayed before it is resampled.
- The coil sensitivities of the whole stack are estimated once by nlinv from the calibration the scan opens with (FLEET's EPI shots, each slice on its own, each polarity's maps unfolding the images of its set), cropped to their support (`EPI_MAP_CROP`, widened by `EPI_MAP_MARGIN_MM`); from a single-band slice's SBRef on (set 4, the scan's train at its echo time, reconstructed and sent as no image), the slice takes the maps nlinv fits to every line of that reference, its lattice gaps first filled by SPIRiT from the slice's calibration.
- A single-shot unit is filled by GRAPPA and combined by its maps (the least-squares SENSE combination, `bartorch.linop.MultiplySum` adjoint): a multiband unit separated band by band by split-slice GRAPPA (`bartorch.linop.SliceGrappa`, kernels fitted to the bands' SBRefs), every plane filled in plane from its slice's calibration (`bartorch.linop.Grappa`).
- A segmented unit, or one without a GRAPPA calibration, is solved by SENSE at `EPI_LINEAR_L2` (`l2`), the same linear map for every volume, in closed form per aliasing set where its lattice allows (`bartorch.apps.SenseUnfolding`), otherwise `EPI_LINEAR_ITERATIONS` conjugate-gradient steps from zero.
- The lines partial Fourier leaves out stay zero, as product fMRI reconstructions leave them.
- A segmented unit (`SEG`) is solved with the phase each shot adds to the image (MUSE, Chen et al. 2013): each shot's phase relative to the first's, a sum of Legendre polynomials of degree `SHOT_PHASE_ORDER` in plane per band, is fitted by Gauss-Newton against the slice's SBRef, the forward planes of its field pair for a forward-encoded unit, or else the SENSE image of its first shot alone, alternating with the joint solve (`bartorch.tools.shot_encoding`) until the data residual settles; the phases are kept only if they lower it (`Epi2dRecon(shot_phase=False)` solves every unit as one).
- A multiband unit whose bands lie on calibrated slices is filtered and corrected band by band, as the slices it holds.
- The phase-encode-reversed reference set is reconstructed and sent as no image.
- With PyHySCO installed (GPL-3.0, not a dependency; the Docker image carries it), one displacement field is estimated from the field pair the scan opens with (set 2 forward, set 3 reversed, both reconstructed and sent as no image, a fully encoded pair fitted as the root sum of squares of its channels (`bartorch.rss`) rather than its SENSE image, whose maps, from the undistorted calibration, would bias the field towards none, and the field estimated from zero, without bartorch pre-aligning the pair by its profiles, which fat and wrap mislead; a spin-echo pair, as the 2D EPI sequence plays by default and states (`FieldPairSpinEcho`), or a gradient-echo one), the intensity term of that fit (the full Jacobian for a spin-echo pair) and of every unwarp weighted by kappa = 1 - TE/T2* from the header's echo time (`TrainEchoTime`, else the first `TE`; the fit at the pair's own `FieldPairEchoTime` where the header states one) and `PAIR_T2STAR` (28 ms, grey matter at 7 T), since a gradient-echo pair and a scan at its echo time pile up only 1 + kappa db/dy of the displaced signal (`Epi2dRecon(t2star=None)` keeps the full Jacobian, `jacobian_weight` gives kappa directly; a diffusion scan's spin-echo pair keeps the full Jacobian), and every image is corrected by it, interpolated between the pair's planes; the field is kept for the exam and a later series without a pair takes it where it shares the pair's slice direction, in-plane matrix and field of view, dwell time and phase-encode line step; a pair designed apart from the scan, at its own matrix, sampling and echo time (the 3D EPI sequence's `field_pair_n_x`, ...), states its geometry (`FieldPairEchoSpacing`, `FieldPairLineStep`) and the scan its own (`TrainEchoSpacing`, `TrainLineStep`), and a series sampled otherwise takes its field rescaled by the ratio of the two displacements per Hz (echo spacing over line step times the phase-encode field of view) and resampled onto its grid (`bartorch.interpolate`, linear); history `HYSCO`, logged as the corrections are; an image left uncorrected, for want of PyHySCO or of the field pair, is logged with the reason as a warning.
- A unit closes at the last readout of its slice (`EPI_UNIT_ENDS`) and is reconstructed in a worker thread while the readouts that follow are taken in (`recon_in_worker`).

### `epi_3d`

- Images from 3D slab EPI readouts, each whitened, projected, `EPI_COMPRESSION_BATCH` at a time on the reconstruction's device, onto the virtual channels of a geometric basis, one per position along the readout on the readout's grid, resampled by position onto the readout grid of a field pair on its own matrix (`CompressChannels`, BART `cc -G`, `EPI_VIRTUAL_COILS_ACCELERATED` of them where the header's acceleration per joint solve, in-plane line step times partition step times bands over every shot of the unit, a CAIPI slab counted by the line-partition pairs it reads (R 4 x 2: 8), is at least `EPI_ACCELERATED_SOLVE`), resampled off its ramps onto the matrix along its k-space trajectory and corrected for its odd/even phase as it arrives, against the blip-free reference train or the shot's navigator (`bart` ramp operator, `estimate_epi_echo_phase`, `estimate_epi_phase`).
- The first reference or navigator also gives the read-gradient delay, by which every later readout's trajectory is delayed before it is resampled.
- The coil sensitivities are estimated once by nlinv from the slab calibration the scan opens with (each polarity's maps unfolding the images of its set), cropped to their support (`EPI_MAP_CROP`, widened by `EPI_MAP_MARGIN_MM`).
- Each excitation has its phase, a constant and a linear term across the readout, fitted from its navigator, scaled from the navigator's echo time to the train's (`TrainEchoTime` over `NavigatorEchoTime`), and removed from its readouts as they arrive.
- A slab whose shots are not posed is filled on its CAIPI lattice by GRAPPA (`bartorch.linop.Grappa`, kernels fitted once per lattice to the forward slab calibration) and combined by its maps (`bartorch.linop.MultiplySum` adjoint).
- A segmented slab has each shot's rigid pose fitted jointly with the slab's image on data consistency, the object turning inside fixed coils (mcSENSE, Chen, Wu and Chiew 2024; `bartorch.tools.estimate_rigid_motion` on the central `SHOT_MOTION_CENTRE` of k-space, `bartorch.tools.shot_sense` Fourier-shear encoding, the base built once per series and posed per volume), and is solved in those poses, so each volume's image sits in the pose of its first shot and motion between volumes is left to the series' realignment (`Epi3dRecon(shot_motion=False)` reads every shot in one pose and fills the slab by GRAPPA).
- A slab without a GRAPPA calibration is solved by SENSE at `EPI_LINEAR_L2`, in closed form per aliasing set where its lattice allows (`bartorch.apps.SenseUnfolding`), otherwise by `EPI_LINEAR_ITERATIONS` conjugate-gradient steps.
- The lines partial Fourier leaves out stay zero.
- The field pair's planes lie on the slab's partitions and take the slab's maps at their partition, held until the slab calibration is estimated.
- With PyHySCO installed (GPL-3.0, not a dependency; the Docker image carries it), one displacement field is estimated from the field pair the scan opens with (set 2 forward, set 3 reversed, both reconstructed and sent as no image, a fully encoded pair fitted as the root sum of squares of its channels (`bartorch.rss`) rather than its SENSE image, whose maps, from the undistorted calibration, would bias the field towards none, and the field estimated from zero, without bartorch pre-aligning the pair by its profiles, which fat and wrap mislead; a spin-echo pair, as the sequence plays by default and states (`FieldPairSpinEcho`), or a gradient-echo one), the intensity term of that fit (the full Jacobian for a spin-echo pair) and of every unwarp weighted by kappa = 1 - TE/T2* from the header's echo time (`TrainEchoTime`, else the first `TE`; the fit at the pair's own `FieldPairEchoTime` where the header states one) and `PAIR_T2STAR` (28 ms, grey matter at 7 T), since a gradient-echo pair and a scan at its echo time pile up only 1 + kappa db/dy of the displaced signal (`Epi3dRecon(t2star=None)` keeps the full Jacobian, `jacobian_weight` gives kappa directly; a diffusion scan's spin-echo pair keeps the full Jacobian), and every image is corrected by it, interpolated between the pair's planes; the field is kept for the exam and a later series without a pair takes it where it shares the pair's slice direction, in-plane matrix and field of view, dwell time and phase-encode line step; a pair designed apart from the scan, at its own matrix, sampling and echo time (the 3D EPI sequence's `field_pair_n_x`, ...), states its geometry (`FieldPairEchoSpacing`, `FieldPairLineStep`) and the scan its own (`TrainEchoSpacing`, `TrainLineStep`), and a series sampled otherwise takes its field rescaled by the ratio of the two displacements per Hz (echo spacing over line step times the phase-encode field of view) and resampled onto its grid (`bartorch.interpolate`, linear); history `HYSCO`, logged as the corrections are; an image left uncorrected, for want of PyHySCO or of the field pair, is logged with the reason as a warning.
- A slab, whose design writes no slice counter, closes at the last readout of its repetition or set (`EPI_UNIT_ENDS`), and is reconstructed in a worker thread while the next is read (`recon_in_worker`).

### `qsm`

A multi-echo 3D gradient echo: the echoes themselves are not sent. `pics` makes each echo; once the last echo of a volume is in, fast-qsm (an optional dependency; without it the root sum of squares alone) makes, each its own series: the root sum of squares over the echoes' intensity-corrected magnitudes (3) and T2* of the whole object (4) for every anatomy; then for the `QsmAnatomy` recon parameter 0 (phantom) QSM by PDF and MEDI+0 referenced to the water (5), 1 (brain) QSM by V-SHARP and iLSQR inside the SynthStrip brain mask (5; FreeSurfer's weights at `share/fastqsm/synthstrip.1.pt` in the site library or the environment, or the file `FASTQSM_SYNTHSTRIP_WEIGHTS` names), the minimum intensity projection of SWI (6) from the echo nearest `SWI_TE_3T` scaled by 3 T / B0, and the DECOMPOSE paramagnetic (8) and diamagnetic (9) component susceptibilities, 2 (body) QSM by mask-free total field inversion (5) and SWI (6) as for the brain. The maps are sent in the order of their series, so a GE system, which numbers series by arrival from `100 × measurementID + 1`, numbers a map alike for every scan of one anatomy. A single-echo scan is `pics_wave`'s magnitude image. A partial-Fourier axis makes the echoes real, without the field's phase: QSM scans sample all of k-space.

A plugin file that re-exports one under another name,
`from pulserver.recon.handlers.pics import PLUGIN`, is the same reconstruction.
