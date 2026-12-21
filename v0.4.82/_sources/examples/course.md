# Course

The eight lessons introduce sequence and reconstruction plugin development in
Pulserver, from a complete virtual acquisition to user-defined plugins. They
are intended to be read in order and can be run on the virtual scanner without
access to scanner hardware, including in Google Colab.

The [pypulseqpp course](https://pulserver.github.io/pypulseqpp/stable/examples/course.html) covers
Pulseq sequence construction, and the [bartorch course](https://pulserver.github.io/bartorch/stable/examples/index.html)
covers numerical reconstruction. The emphasis here is on integrating these
operations into the scanner acquisition and reconstruction workflow.

| Lesson | Contents |
| --- | --- |
| {doc}`1. First scan on the virtual scanner </generated/gallery/01-course/01_protocol_to_image>` | Interactive protocol, sequence design, acquisition and reconstruction |
| {doc}`2. Sequence plugin hooks </generated/gallery/01-course/02_three_hooks>` | Bind protocol parameters to a sequence function, generate a sequence chain and use the default evaluation |
| {doc}`3. Efficient evaluate() </generated/gallery/01-course/03_evaluate>` | Evaluate a representative repetition and report timing and waveform layouts |
| {doc}`4. Safety checks and PulSeg representation </generated/gallery/01-course/04_scanner_representation>` | Verify a design offline and inspect its scanner representation |
| {doc}`5. 3D FSE with an approximate evaluate() </generated/gallery/01-course/05_fse_evaluate>` | Approximations and bounds for computationally expensive design operations |
| {doc}`6. MRD data received by the recon </generated/gallery/01-course/06_reconstruction_plugin>` | MRD enrichment, plugin hooks and grouping readouts into reconstruction units |
| {doc}`7. Recon plugin </generated/gallery/01-course/07_recon_plugin>` | Image formation, Cartesian and non-Cartesian data, and reconstruction metadata |
| {doc}`8. Per-readout processing with gadgets </generated/gallery/01-course/08_receive>` | Gadgets, noise prewhitening, coil compression and calibration sharing |

The {doc}`../api/index` provides the detailed contracts of the interfaces
introduced in the course. The {doc}`tours` cover further applications.

```{toctree}
:hidden:

/generated/gallery/01-course/01_protocol_to_image
/generated/gallery/01-course/02_three_hooks
/generated/gallery/01-course/03_evaluate
/generated/gallery/01-course/04_scanner_representation
/generated/gallery/01-course/05_fse_evaluate
/generated/gallery/01-course/06_reconstruction_plugin
/generated/gallery/01-course/07_recon_plugin
/generated/gallery/01-course/08_receive
```
