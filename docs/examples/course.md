# Course

Nine lessons that take you from a scan run with the shipped plugins to a scan
run with your own sequence and your own reconstruction. The sequence side
builds a 2D gradient echo up from the three hooks of a plugin to an
`evaluate()` that answers like a product, then a 3D fast spin echo whose
`evaluate()` has to approximate. The recon side goes from what arrives, to a
plain reconstruction, to per-readout preprocessing. Read them in order.

You need nothing installed: every lesson has an *Open in Colab* button that
runs it in your browser. The scanner is the virtual scanner throughout, so
everything you see is computed by the code on the page.

| Lesson | Contents |
| --- | --- |
| {doc}`1. Your first scan </generated/gallery/01-course/01_protocol_to_image>` | Acquisition on the virtual scanner, from protocol to image |
| {doc}`2. The three hooks </generated/gallery/01-course/02_three_hooks>` | A 2D gradient echo written in Pulseq; `protocol`, `generate()` with a noise prescan, the default `evaluate()` |
| {doc}`3. An evaluate() like a product </generated/gallery/01-course/03_evaluate>` | One TR designed, scan time counted, RF and gradient layouts, parity with `generate()`, latency |
| {doc}`4. What the scanner plays </generated/gallery/01-course/04_scanner_representation>` | Safety checks, repetition, virtual segments and segment instances |
| {doc}`5. When one TR is too slow: 3D FSE </generated/gallery/01-course/05_fse_evaluate>` | Busse train; `evaluate()` by bounding designs, checked against `generate()` |
| {doc}`6. What your recon receives </generated/gallery/01-course/06_reconstruction_plugin>` | MRD enrichment: counters, flags, encoding spaces and trajectory |
| {doc}`7. Your recon plugin </generated/gallery/01-course/07_recon_plugin>` | Reconstruction units, inverse FFT and `pics` |
| {doc}`8. Work as the readouts arrive </generated/gallery/01-course/08_receive>` | Gadgets: prewhitening on the noise prescan, compression to 8 virtual channels, oversampling |
| {doc}`9. Test your pair on the virtual scanner </generated/gallery/01-course/09_testing_on_the_virtual_scanner>` | Flip-angle series against the closed-form signal |

By the end you have two files, a sequence plugin and a recon plugin, that run
unchanged on a real scanner through its interpreter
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
/generated/gallery/01-course/09_testing_on_the_virtual_scanner
```
