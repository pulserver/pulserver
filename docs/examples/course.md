# Course

Eight lessons, read in order. The sequence side builds a 2D gradient echo
plugin: the three hooks, then an efficient `evaluate()`, then a 3D fast spin
echo whose `evaluate()` approximates. The recon side goes from the MRD data
the recon receives, to a basic reconstruction, to per-readout processing in
gadgets.

Every lesson runs in Colab (*Open in Colab*) on the virtual scanner: every
value and figure on a page is computed by its code.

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

The course ends with two files, a sequence plugin and a recon plugin, which
run unchanged on a scanner through its interpreter
({doc}`/user-guide/running`).

If you know Gadgetron, lessons 6 to 8 map each of its pieces to pulserver's.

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
