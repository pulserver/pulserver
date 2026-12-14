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
| {doc}`/generated/gallery/01-course/09_testing_on_the_virtual_scanner` | Flip-angle series against the closed-form signal |

## Tours

Standalone examples beyond the Course; each names the lessons it assumes.

| Tour | Contents |
| --- | --- |
| {doc}`/generated/gallery/02-tours/01_protocol_resolution` | Bandwidth quantization and minimum echo time |
| {doc}`/generated/gallery/02-tours/02_segmentation` | Repetition, virtual segments and subsequences; segment count against scan length |
| {doc}`/generated/gallery/02-tours/03_fov_offset_enrichment` | Field-of-view offset in the IR cache and its phase in MRD enrichment |

```{toctree}
:hidden:

course
tours
```
