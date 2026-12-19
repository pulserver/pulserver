# Reconstruction units

```{admonition} TL;DR
:class: tldr

- Gadgets process individual readouts as they arrive, while reconstruction algorithms operate on groups of acquisitions.
- A reconstruction unit contains all the acquisitions required to reconstruct one or more images together.
- Pulserver handles the assembly of k-space arrays and the generation of image metadata.
```

Many reconstruction algorithms require multiple k-space readouts to be
processed together, whereas operations such as noise prewhitening can be
applied independently to each readout. Pulserver separates these stages
so that data can be processed during acquisition and reconstructed as soon
as the required readouts become available.

## Gadgets and reconstruction units

Inspired by [Gadgetron](https://gadgetron.github.io/), an open-source
framework for MRI reconstruction (Hansen and Sørensen, 2013), Pulserver supports the processing of
incoming readouts through a chain of *gadgets*. A gadget may transform the
acquired samples, modify their acquisition header, consume the acquisition
(e.g. a noise measurement), or temporarily retain it until sufficient
calibration data are available.

The processed readouts are collected into **reconstruction units**, each
containing the acquisitions that will be processed together by one invocation
of the reconstruction plugin's `recon()` hook.

The encoding counters and acquisition flags supplied by MRD enrichment
determine how readouts are grouped into reconstruction units. By default,
different slices, contrasts, cardiac phases, repetitions, sets and averages
constitute separate units. Two plugin parameters modify this grouping:

- `axes` retains selected encoding counters as dimensions of the k-space array within a reconstruction unit.
- `merge` groups acquisitions across selected encoding counters without introducing additional array dimensions.

For example, a multi-echo acquisition can be reconstructed one echo at a
time or all echoes together by retaining the contrast counter as an
additional array dimension. In contrast, an echo train in which different
echoes sample different phase-encoding lines can be combined into one k-space
array using `merge`. Merging does not average overlapping readouts; averaging
repeated measurements requires an explicit operation in the reconstruction
plugin.

## K-space buffering

Pulserver automatically assembles the acquired samples into k-space arrays
according to their encoding counters and sampling parameters.

A reconstruction unit is ready when the acquisitions identified by its
trigger flags have been received. For an interleaved multislice acquisition,
the reconstruction of one slice can therefore begin while data for subsequent
slices are still being acquired.

This approach reduces memory requirements because only the currently active
reconstruction units need to be retained. Reconstruction can also run in a
separate thread while subsequent readouts are processed and buffered.

For algorithms that require direct access to the individual acquisitions
rather than assembled k-space arrays, automatic buffering can be disabled.

## Readout conditioning

Gadgets can perform common preprocessing operations such as noise
prewhitening, coil compression and removal of readout oversampling.

Pulserver provides gadgets that integrate numerical routines from
[bartorch](https://pulserver.github.io/bartorch/stable/) into the acquisition
stream. For example, the noise prewhitening gadget collects the noise
measurements, estimates the whitening transformation and applies it to
subsequent readouts.

Similarly, coil compression can be performed before buffering, reducing the
memory required by each reconstruction unit.

Reconstruction developers can combine these predefined gadgets or implement
their own processing operations.

## Image reconstruction

The reconstruction plugin defines the reconstruction algorithm and can use
any compatible numerical library.

For example, the reconstruction of accelerated acquisitions using parallel
imaging requires the imaging data and coil sensitivity maps. Where the required
calibration is not available in the reconstruction unit, it can be retrieved
from another series of the exam, as described in {doc}`calibration-context`.

The reconstruction plugin returns image arrays together with any additional
metadata required by the application. Pulserver constructs the image headers
from the corresponding acquisitions and encoding space, including the spatial
position, orientation and field of view.

Image values are preserved in floating-point MRD images. When converting to
DICOM, Pulserver ordinarily uses a common rescale mapping for each image series
to preserve relative image intensities.

The reconstruction plugin can also be used offline with previously acquired
MRD data.

```{note}
The reconstruction programming model is defined by {class}`~pulserver.recon.ReconPlugin`,
{class}`~pulserver.recon.Gadget`, {class}`~pulserver.recon.ReconData`,
{class}`~pulserver.recon.ReconBuffer` and {class}`~pulserver.recon.ReconResult`.
The {doc}`reconstruction API reference <../api/recon>` describes these
interfaces and the available processing operations.
```

```{tip}
The course lessons on {doc}`reconstruction plugins <../generated/gallery/01-course/07_recon_plugin>`
and {doc}`per-readout processing <../generated/gallery/01-course/08_receive>`
demonstrate k-space assembly, image reconstruction, prewhitening and coil
compression.
```

## References

Hansen MS and Sørensen TS (2013). Gadgetron: An open source framework for medical image reconstruction. *Magn Reson Med*, 69:1768–1776. [doi:10.1002/mrm.24389](https://doi.org/10.1002/mrm.24389).
