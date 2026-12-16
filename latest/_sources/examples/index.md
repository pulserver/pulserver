# Examples

Every figure and number is computed by the code on its page.

## Course

The shortest path from a protocol to a reconstructed image, read in order.

| Lesson | Contents |
| --- | --- |
| {doc}`/generated/gallery/01-course/01_protocol_to_image` | Acquisition on the virtual scanner, from protocol to image |
| {doc}`/generated/gallery/01-course/02_three_hooks` | Sequence plugin: `protocol`, `generate()` and the default `evaluate()` |
| {doc}`/generated/gallery/01-course/03_evaluate` | `evaluate()`: one TR, scan time, RF and gradient layouts |
| {doc}`/generated/gallery/01-course/04_scanner_representation` | Safety checks, repetition, virtual segments and segment instances |
| {doc}`/generated/gallery/01-course/05_fse_evaluate` | 3D FSE: a fast `evaluate()` by approximation |
| {doc}`/generated/gallery/01-course/06_reconstruction_plugin` | MRD enrichment: counters, flags, encoding spaces and trajectory |
| {doc}`/generated/gallery/01-course/07_recon_plugin` | Reconstruction units, inverse FFT and `pics` |
| {doc}`/generated/gallery/01-course/08_receive` | Gadgets: prewhitening, coil compression, oversampling |

## Tours

Standalone examples beyond the Course; each names the lessons it assumes.

| Tour | Contents |
| --- | --- |
| {doc}`/generated/gallery/02-tours/01_evaluation_tools` | The evaluation tools on a 3D gradient echo, checked against the design of the whole scan |
| {doc}`/generated/gallery/02-tours/02_waveform_memory` | A 2D spiral scan converted for a waveform memory and sequencer: resident and streamed waves, loading in time, slots read by the playout, sequencer gaps |

```{toctree}
:hidden:

course
tours
```
