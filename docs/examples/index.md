# Examples

Executed when the documentation is built: every figure and number comes from
the code on the page.

The concepts these pages rely on are in {doc}`/explanations/index`, and the
interfaces they call are documented in {doc}`/api/index`.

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

```{toctree}
:hidden:

course
tours
```
