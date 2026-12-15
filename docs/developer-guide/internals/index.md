# Internals

Implementation design behind the {doc}`../../explanations/index`: layouts,
wire formats, schedules and numerical methods, for maintainers and interpreter
authors.

| Page | Contents |
| --- | --- |
| {doc}`calibration` | Prewhitening, coil compression, sensitivity maps and the reuse of stored maps |
| {doc}`continuous-integration` | Workflows, releases and the published documentation |
| {doc}`design-calls` | Peak-B1 and slew-rate limits in a design, the slew-rate search, sequencer timing, the warm server's caches, the sequence description, the design intake and the evaluations of the shipped sequences |
| {doc}`ir-cache` | Conversion passes, waves, playout stages, the gradient stretches, the RF averaging span, the cache file and the C89 library |
| {doc}`layout` | The design store's files and the representations the services and the interpreter exchange |
| {doc}`protocol-wire` | RF layout, protocol keys and values, and the protocol text blocks |
| {doc}`reconstruction-client` | The MRD messages, header and acquisitions a scanner's reconstruction client sends |
| {doc}`reconstruction-proxy` | Reconstruction units, image headers and DICOM pixel values, enrichment and trajectory rules, readout placement and workers |
| {doc}`sar-ratios` | pTx SAR ratios from VOPs against a reference pulse |
| {doc}`sequence-definitions` | The `[DEFINITIONS]` entries pulserver and the interpreters read or write |
| {doc}`site-packages` | Requirement declarations, wheel checks and provenance of the site library |
| {doc}`shipped-recons` | The corrections and the method of each shipped reconstruction |
| {doc}`test-coverage` | The code and tests behind each explained behaviour |
| {doc}`virtual-scanner` | Played trajectory, signal model, coils, Fourier engine, console messages, export, test coverage and scan clock |

```{toctree}
:hidden:

calibration
continuous-integration
design-calls
ir-cache
layout
protocol-wire
reconstruction-client
reconstruction-proxy
sar-ratios
sequence-definitions
shipped-recons
site-packages
test-coverage
virtual-scanner
```
