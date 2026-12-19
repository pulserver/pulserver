# Examples

The executable examples compute their figures and numerical results during the documentation build.

## Course

The lessons develop the sequence and reconstruction plugin interfaces in
order, from protocol prescription to image reconstruction.

| Lesson | Contents |
| --- | --- |
| {doc}`/generated/gallery/01-course/01_protocol_to_image` | Interactive protocol, acquisition and reconstruction |
| {doc}`/generated/gallery/01-course/02_three_hooks` | Sequence plugin hooks and protocol parameters |
| {doc}`/generated/gallery/01-course/03_evaluate` | Efficient protocol evaluation and waveform layouts |
| {doc}`/generated/gallery/01-course/04_scanner_representation` | Offline verification and scanner representation |
| {doc}`/generated/gallery/01-course/05_fse_evaluate` | Approximate evaluation for computationally expensive designs |
| {doc}`/generated/gallery/01-course/06_reconstruction_plugin` | MRD enrichment, plugin hooks and reconstruction units |
| {doc}`/generated/gallery/01-course/07_recon_plugin` | Cartesian and non-Cartesian reconstruction, metadata |
| {doc}`/generated/gallery/01-course/08_receive` | Per-readout processing and calibration sharing |

## Tours

Standalone examples beyond the Course. Each identifies its prerequisite lessons.

| Tour | Contents |
| --- | --- |
| {doc}`/generated/gallery/02-tours/01_evaluation_tools` | Protocol evaluation for a 3D gradient-echo sequence, compared with the full sequence design |
| {doc}`/generated/gallery/02-tours/02_waveform_memory` | Conversion of a 2D spiral scan under waveform memory and sequencer constraints: resident and streamed waveforms, loading times, memory slots and inter-segment gaps |

```{toctree}
:hidden:

course
tours
```
