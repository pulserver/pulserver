# MRD enrichment

```{admonition} TL;DR
:class: tldr

- The reconstruction proxy combines the raw data received from the scanner with the encoding information contained in the Pulseq sequence files.
- Encoding counters, acquisition flags and k-space trajectories are derived from Pulseq labels, definitions and gradient waveforms.
- The proxy also applies receive phase corrections associated with the spatial prescription.
```

MR raw data are represented using the [Magnetic Resonance Data (MRD) format](https://ismrmrd.readthedocs.io/en/stable/overview.html) developed by the ISMRMRD project (Inati et al., 2017). Each acquisition
contains one readout of complex samples from the receiver channels, together
with a header describing the acquisition.

The reconstruction client provides the acquired data and their spatial
geometry, while the reconstruction proxy derives the sequence-specific
encoding information from the corresponding Pulseq sequence files. This
information is incorporated into the MRD stream before it reaches the
reconstruction plugin.

## Encoding information

In a conventional scanner sequence, encoding counters are assigned within
the acquisition loops. Pulseq specifies the corresponding information through
labels, such as `LIN` for the phase-encoding line, `SLC` for the slice and
`ECO` for the echo, and through sequence definitions such as the matrix size
and field of view.

The proxy associates each received acquisition with its corresponding ADC
event in the Pulseq sequence to determine:

- **Encoding counters and flags**, identifying the acquisition type, its position in k-space and its associated slice, echo or other encoding dimension.
- **Encoding spaces and limits**, describing the acquired and reconstructed matrices, fields of view and range of encoding counters.
- **Sampling parameters**, including the dwell time and the sample corresponding to the centre of the echo.
- **Sequence parameters**, including TR, TE, TI, flip angles and, where available, diffusion weighting and directions.

For example, consider a 2D Cartesian acquisition with two interleaved slices
and 64 phase-encoding lines per slice. The `LIN` and `SLC` labels identify the
position of each readout within the corresponding slice's k-space,
independently of the order in which the readouts were acquired.

The Pulseq `[DEFINITIONS]` section can also specify the geometry of this
acquisition. For two contiguous 5 mm slices with a 240 mm in-plane field of
view and a 64 × 64 matrix, the corresponding entries are:

```text
[DEFINITIONS]
FOV 0.240 0.240 0.010
Matrix 64 64 2
SlicePositions -0.0025 0.0025
SliceThickness 0.005
```

The field-of-view dimensions, slice positions relative to the field-of-view
centre and slice thickness are expressed in metres.

## K-space trajectory

The k-space trajectory is determined by the time integral of the gradient
waveforms. Following an excitation, before any refocusing pulse, the
trajectory is

$$
\mathbf{k}(t)=
\frac{\gamma}{2\pi}
\int_{t_0}^{t}\mathbf{g}(\tau)\,d\tau,
$$

where $\mathbf{g}(t)$ is the gradient vector in T/m, $\gamma/2\pi$ is the
gyromagnetic ratio in Hz/T, and $t_0$ is the excitation time. The resulting
k-space coordinates are expressed in inverse metres along the logical axes.
The trajectory calculation also accounts for the reversal of accumulated
gradient moments at refocusing pulses.

In uniform Cartesian acquisitions, encoding counters and the sampling
parameters are sufficient to determine the position of each sample in k-space.
For non-Cartesian and ramp-sampled acquisitions, the proxy instead includes
explicit k-space coordinates in the MRD acquisitions.

For reconstruction with a non-uniform Fourier transform, these coordinates
can be expressed in reconstruction grid units by multiplying each component
by the reconstructed field of view along the corresponding axis.

## Field-of-view phase correction

A displacement of the prescribed field of view introduces a receive phase
proportional to k-space position.

For a constant readout gradient, this phase varies linearly with time and can
be corrected entirely through the ADC frequency and phase offsets. For a
time-varying readout gradient, the phase is generally nonlinear.

Let $\mathbf{c}$ be the field-of-view displacement, expressed in metres along
the logical axes, and $t_c$ the centre of the readout window. The residual
phase correction applied by the proxy is

$$
\phi(t)=2\pi\,\mathbf{c}\cdot
\left[
\mathbf{k}(t)-\mathbf{k}(t_c)
-\dot{\mathbf{k}}(t_c)(t-t_c)
\right].
$$

The constant and linear terms are already accounted for by the ADC phase and
frequency offsets applied by the interpreter. The remaining term is corrected
by multiplying the acquired samples by $e^{i\phi(t)}$.

An additional displacement $\mathbf{m}$, relative to the prescription used
during conversion, requires a further phase correction of
$2\pi\mathbf{m}\cdot\mathbf{k}(t)$.

The proxy also accounts for the difference between the centre of the
prescribed field of view and the centre of the discrete reconstruction grid.
For an even matrix size, a half-voxel shift places the reconstructed voxel
centres symmetrically about the prescribed field-of-view centre.

```{note}
The {doc}`MRD reference <../api/mrd>` describes the acquisition metadata
available to reconstruction plugins. {meth}`~pulserver.recon.ReconBuffer.grid_trajectory`
provides the k-space trajectory in reconstruction grid units. Detailed
{doc}`enrichment rules and trajectory integration <../developer-guide/internals/reconstruction-proxy>`
and {doc}`sequence definitions <../developer-guide/internals/sequence-definitions>`
are described in the technical reference.
```

```{tip}
The {doc}`../generated/gallery/01-course/06_reconstruction_plugin` lesson
compares acquisition information before and after enrichment.
```

## References

Inati SJ et al. (2017). ISMRM Raw data format: A proposed standard for MRI raw datasets. *Magn Reson Med*, 77:411–421. [doi:10.1002/mrm.26089](https://doi.org/10.1002/mrm.26089).
