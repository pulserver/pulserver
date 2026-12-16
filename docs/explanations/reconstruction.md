# Reconstruction units

```{admonition} TL;DR
:class: tldr

- Gadgets process incoming readouts before buffering; reconstruction
  functions operate on groups of acquisitions.
- A reconstruction unit comprises the acquisitions reconstructed together,
  such as the readouts of one slice or volume.
- Acquisition flags determine when the collected data are ready for
  reconstruction.
- Reconstructed images inherit their geometry from the corresponding
  acquisitions and encoding space.
```

Many reconstruction algorithms require a complete set of k-space samples,
whereas other operations, such as noise prewhitening, can be performed
independently on each readout. Pulserver separates these stages so that
readouts can be processed during acquisition and reconstructed as soon as the
data required by the reconstruction algorithm become available.

## Gadgets and units

Following Gadgetron's architecture, the initial processing of each readout
consists of a chain of *gadgets*. A gadget may transform the samples or
acquisition header, consume the acquisition (e.g. a noise measurement), or
temporarily retain it until sufficient calibration data are available. The
plugin's `recon()` method performs the reconstruction when the corresponding
data have been collected.

The set of acquisitions processed by one invocation of `recon()` is a
**reconstruction unit**. Each unit contains one branch (e.g. imaging or
navigator) and encoding space. By default, acquisition counters for slice,
contrast, phase, repetition, set and average distinguish units. Two plugin
settings modify this grouping:

- Counters listed in `axes` define dimensions of the k-space array within a
  unit rather than separating units. For a multi-echo sequence, for example,
  the contrast counter can be retained as an array dimension to reconstruct
  all echoes together.
- Counters listed in `merge` do not separate units or define array dimensions.
  This allows readouts to be grouped across counter values without introducing
  additional k-space axes.

The plugin specifies a trigger flag for each branch. A buffered unit is
complete when the corresponding flag has been received for all combinations
of its `axes` and `merge` counters. Any units still open at the end of the
measurement are reconstructed at that point. With buffering disabled, the
plugin receives the original collection of acquisitions instead of k-space
arrays, and the first trigger flag is sufficient.

Within a buffered unit, acquisitions are placed in k-space according to the
encoding counters and limits provided by the MRD header. Unsampled lines,
such as those omitted by partial Fourier sampling, retain their correct
positions relative to the centre of k-space. Parallel-imaging calibration
readouts populate the reference buffer (`ref`); readouts flagged as both
calibration and imaging populate both the reference and the imaging buffer.
Readouts used exclusively for phase correction populate neither.

For interleaved multislice acquisitions, a separate reconstruction unit can
be maintained for each slice. When a slice's final readout arrives, the
corresponding unit becomes available for reconstruction even though the other
slices may not yet be complete. This allows reconstruction to be interleaved
with the acquisition process. Reconstruction-buffer memory depends on the number and size of active units
rather than on the total number of frames. A plugin
that enables reconstruction in a separate worker thread can reconstruct
completed units while subsequent readouts are being processed and buffered;
its pending units also contribute to memory consumption.

## Conditioning gadgets

**Noise prewhitening** removes noise correlations between receiver channels.
Given a vector of complex samples $\mathbf{d}$ and a noise covariance matrix
$\Psi = L L^H$, where $L$ is the lower triangular Cholesky factor, the
prewhitened vector is

$$
\mathbf{d}_{\mathrm{w}} = L^{-1}\mathbf{d}.
$$

The covariance of the transformed noise is the identity matrix for the
estimated covariance $\Psi$. The whitening matrix is estimated from noise
measurements in the current series, or retrieved from the exam cache for
matching receiver channels. If the imaging and noise acquisitions have
different dwell times, the transformation includes an additional scaling to
account for their noise variances.

**Coil compression** reduces the dimensionality of the receiver channel
space. For conventional coil compression, the basis consists of the
eigenvectors associated with the leading eigenvalues of the signal covariance
matrix estimated from calibration k-space. Projection onto the leading
$p$ eigenvectors produces $p$ virtual channels and retains the corresponding
signal variance. The streaming gadget estimates a basis from the incoming
data and applies it before buffering, reducing the size of the k-space
arrays. Alternatively, coil compression can operate on completed units,
allowing different bases to be estimated for different slice locations.
The same basis must be used for the data and the corresponding coil
sensitivity maps.

**Readout conditioning** includes zero-filling of asymmetric echoes and
removal of readout oversampling. Zero-filling extends a partial echo to a
full echo centred at its k-space origin; readout oversampling removal crops
the reconstructed field of view along the readout direction. These
operations are performed as appropriate to the sampling scheme.

The reconstruction plugin defines the reconstruction algorithm and the
numerical routines it uses. Reconstruction using parallel imaging, for example,
requires both a suitable encoding operator and coil sensitivity information.
When the imaging readouts do not provide sufficient calibration data, the
plugin can retrieve the calibration from another series of the exam.

## Images

A reconstruction plugin can return image arrays without constructing the MRD
image headers. The runtime derives the field of view and matrix size from
the unit's encoding space. By default, the acquisition nearest the centre of
k-space determines image position, orientation and physiological timestamps;
a plugin can select another reference acquisition explicitly. The acquisition
timestamp is the earliest of the unit's imaging acquisitions.

Floating-point images retain their values in the MRD stream, subject to the
precision of the output data type. When writing DICOM, the runtime normally
uses a single rescale mapping per image series so that relative intensities
are preserved within the quantisation and clipping limits of the stored
integer representation.

By default, the shipped reconstruction plugins apply a Fermi filter,
gradient nonlinearity correction when the scanner's coefficients are
available, and receive-field correction of magnitude images (using N4 to estimate the
receive field when required). These
corrections can be controlled through reconstruction parameters in the MRD
header. Calculations common to several units, such as coil sensitivity
estimation or geometry-dependent corrections, can be cached and reused
within the series. The same reconstruction plugin can process a saved,
enriched MRD series offline.

```{note}
{class}`~pulserver.recon.ReconPlugin` and {class}`~pulserver.recon.Gadget`
define the reconstruction interface. The conditioned data and images are
represented by {class}`~pulserver.recon.ReconBuffer` and
{class}`~pulserver.recon.ReconResult`, respectively. See {doc}`../api/recon`
for plugin configuration and the available processing operations, and
{doc}`calibration-context` for calibration shared between series.
```

```{tip}
The {doc}`../generated/gallery/01-course/07_recon_plugin` lesson
implements a reconstruction plugin for a multislice gradient echo
acquisition.
```
