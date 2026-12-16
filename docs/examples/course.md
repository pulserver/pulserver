# Course

Eight lessons, read in order: a sequence plugin (lessons 2 to 5), then a
recon plugin (lessons 6 to 8). Every lesson runs on the virtual scanner, also
in Colab.

| Lesson | Contents |
| --- | --- |
| {doc}`1. First scan on the virtual scanner </generated/gallery/01-course/01_protocol_to_image>` | Acquisition on the virtual scanner, from protocol to image |
| {doc}`2. Sequence plugin hooks </generated/gallery/01-course/02_three_hooks>` | A 2D gradient echo written in Pulseq; `protocol`, `generate()` with a noise prescan, the default `evaluate()` |
| {doc}`3. Efficient evaluate() </generated/gallery/01-course/03_evaluate>` | One TR designed, scan time counted, RF and gradient layouts, parity with `generate()`, latency |
| {doc}`4. Safety checks and PulSeg representation </generated/gallery/01-course/04_scanner_representation>` | Safety checks, repetition, virtual segments and segment instances |
| {doc}`5. 3D FSE with an approximate evaluate() </generated/gallery/01-course/05_fse_evaluate>` | Busse train; `evaluate()` by bounding designs, checked against `generate()` |
| {doc}`6. MRD data received by the recon </generated/gallery/01-course/06_reconstruction_plugin>` | MRD enrichment: counters, flags, encoding spaces and trajectory |
| {doc}`7. Recon plugin </generated/gallery/01-course/07_recon_plugin>` | Reconstruction units, inverse FFT and `pics` |
| {doc}`8. Per-readout processing with gadgets </generated/gallery/01-course/08_receive>` | Gadgets: prewhitening on the noise prescan, compression to 8 virtual channels, oversampling |

The course ends with a sequence plugin and a recon plugin that run unchanged
on a scanner ({doc}`/user-guide/running`).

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
