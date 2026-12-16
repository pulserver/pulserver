# MRD enrichment

```{admonition} TL;DR
:class: tldr

- The reconstruction proxy derives the MRD encoding counters, flags and
  encoding spaces from the stored Pulseq design.
- Non-Cartesian and ramp-sampled acquisitions also require explicit k-space
  trajectories, calculated from the sequence gradients.
- The proxy corrects the residual receive phase associated with field-of-view
  displacement and centres the reconstruction grid on the prescribed field of view.
```

MR raw data are represented as a stream of acquisitions, each containing one
readout of complex data from the receiver channels and its acquisition header.
For reconstruction, the samples must be associated with the corresponding
k-space locations and image-encoding parameters. In Pulserver, the scanner
reconstruction client does not provide the complete encoding information
available in the Pulseq design. The reconstruction proxy derives this information
from the stored design and incorporates it into the MRD stream before
reconstruction.

## Counters and encoding spaces

A conventional scanner sequence assigns encoding counters as part of its
acquisition loops. Pulseq specifies the same information through labels
(e.g. `LIN` for the phase-encoding line, `SLC` for the slice and `ECO` for
the echo) and sequence definitions such as the matrix size and field of view.
The proxy constructs a table of ADC events in acquisition order and matches
each received acquisition to the corresponding event.

The proxy updates the following information in the ISMRMRD v1 stream:

- **Encoding counters and flags:** the label values in effect at each ADC
  event determine the counters and acquisition type. The first- and
  last-in-encoding flags are derived from the counters.
- **Encoding spaces:** the encoded and reconstructed matrices and fields of
  view account for readout oversampling and partial echoes. Two-dimensional
  slice stacks are represented as slices rather than 3D partitions;
  navigator readouts occupy separate encoding spaces.
- **Encoding limits:** where the sequence defines the central phase-encoding
  line or partition, the limits use it as their centre. Otherwise the centre
  is derived from the range of the corresponding counter.
- **Sampling parameters:** the dwell time and echo sample are derived from
  the sequence. The echo sample of a reversed readout is selected so that it
  corresponds to the same location when the readout is reversed.
- **Sequence parameters:** TR, TE, TI and flip angles are taken from the
  sequence definitions or measured from the sequence where available.

For example, consider a 2D Cartesian acquisition with two interleaved slices
and 64 phase-encoding lines per slice. The proxy recovers the line and slice
indices from the `LIN` and `SLC` labels, respectively. If the readout matrix is
64 and the readout oversampling factor is two, the reconstruction can assemble
an array of 64 × 128 k-space samples per coil and slice. Acquisition order does
not determine array position; the encoding counters do.

This correspondence requires one acquisition for each ADC event in the
sequence, in the same order. The proxy rejects streams with inconsistent
acquisition counts or discontinuities in the scan counters when the client
numbers the acquisitions.

## Trajectory

The k-space trajectory is determined by the time integral of the gradient
waveforms. Following an excitation, before any refocusing pulse, the
trajectory is

$$
\mathbf{k}(t) = \frac{\gamma}{2\pi} \int_{t_0}^{t} \mathbf{g}(\tau)\, d\tau,
$$

where:

- $\mathbf{k}$ is the spatial frequency vector, in $\mathrm{m}^{-1}$;
- $\mathbf{g}$ is the gradient vector, in $\mathrm{T/m}$;
- $\gamma/2\pi$ is the gyromagnetic ratio, in $\mathrm{Hz/T}$;
- $t_0$ is the time at which the excitation resets the accumulated k-space
  position, in s.

The trajectory calculation also accounts for the reversal of accumulated
gradient moments at refocusing pulses. Pulserver uses pypulseqpp to obtain
the sampling positions in the sequence's coordinate frame, including block
rotations but excluding the prescription rotation. Trajectory samples are
calculated from reusable paths or integrated for groups of readouts, without
materialising the entire scan's trajectory.

In Cartesian acquisitions with uniform sampling on the flat top of the
readout gradient, the encoded matrix and counters provide the necessary
sampling information. In non-Cartesian and ramp-sampled acquisitions, the
proxy attaches the explicit trajectory to the acquisition. For reconstruction
with a non-uniform Fourier transform, the spatial-frequency coordinates in
$\mathrm{m}^{-1}$ are converted to grid coordinates by multiplying each
component by the reconstructed field of view along the corresponding axis.

## Field-of-view phase

A displacement of the prescribed field of view introduces a receive phase
proportional to k-space position. The interpreter applies ADC frequency and
phase offsets at the centre of the acquisition window. For a constant
readout gradient, the phase due to the displacement is linear in time, so
these offsets account for the entire correction. If the gradient varies
during the window, the reconstruction proxy applies the residual nonlinear
phase.

Let $\mathbf{c}$ denote the field-of-view displacement used to convert the
sequence. The residual phase applied to the acquired samples is

$$
\phi(t) = 2\pi\, \mathbf{c} \cdot
\left[\mathbf{k}(t) - \mathbf{k}(t_c) -
\dot{\mathbf{k}}(t_c)(t - t_c)\right],
$$

where:

- $\phi$ is the residual receive phase, in rad;
- $\mathbf{c}$ is expressed along the logical readout, phase and slice axes,
  in m;
- $t_c$ is the centre of the sampling window, in s;
- $\mathbf{k}$ and $\dot{\mathbf{k}}$ are the trajectory and its time derivative,
  in $\mathrm{m}^{-1}$ and $\mathrm{m}^{-1}\,\mathrm{s}^{-1}$, respectively.

The proxy evaluates the linear term using the sampled trajectory around the
centre of the window. An additional displacement $\mathbf{m}$ from the
converted prescription requires the full phase $2\pi\,\mathbf{m}\cdot
\mathbf{k}(t)$, with $\mathbf{m}$ in m along the same axes. The complex samples
are multiplied by $e^{i\phi}$, including the additional phase when present.
The proxy does not reuse an ADC phase modulation stored in the Pulseq file;
it computes the correction for the converted displacement.

The proxy also accounts for the difference between the centre of the
prescribed field of view and the central voxel of an FFT grid. On an axis
with an even number of voxels, it applies a half-voxel shift to place the
reconstructed voxel centres symmetrically about the prescribed field of view.
The corresponding phase correction and update to the acquisition position
maintain consistency between reconstructed anatomy and image geometry.

```{note}
{class}`~pulserver.proxy.SequenceTable` represents the design's readouts.
{meth}`~pulserver.recon.ReconBuffer.grid_trajectory` returns the trajectory
in reconstruction grid coordinates. See {doc}`../api/proxy`,
{doc}`../api/mrd` and {doc}`../developer-guide/internals/reconstruction-proxy`
for API and implementation details, and {doc}`reconstruction-session` for
management of enriched streams.
```

```{tip}
The {doc}`../generated/gallery/01-course/06_reconstruction_plugin` lesson
demonstrates MRD enrichment by comparing the acquisition information before
and after enrichment.
```
