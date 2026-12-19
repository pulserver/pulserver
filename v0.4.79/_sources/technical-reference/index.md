# Technical reference

This section specifies Pulserver's internal data representations, interfaces and
algorithms for interpreter developers, software integrators and maintainers.
The {doc}`../explanations/index` introduce the underlying concepts, and the
{doc}`../developer-guide/index` describes development and contribution procedures.

## Design and execution

- {doc}`layout` — Stored designs and interfaces between components.
- {doc}`protocol-wire` — Protocol text blocks and data exchange.
- {doc}`design-calls` — Protocol evaluation, design constraints and the design server.
- {doc}`sequence-definitions` — Pulseq sequence definitions used by Pulserver.
- {doc}`ir-cache` — Conversion, segmentation, playout and the binary cache format.
- {doc}`sar-ratios` — Calculation of relative SAR for parallel transmission.

## Reconstruction

- {doc}`reconstruction-client` — Client messages and acquisition metadata.
- {doc}`reconstruction-proxy` — MRD enrichment, buffering, scheduling and image output.
- {doc}`calibration` — Prewhitening, coil compression and sensitivity map reuse.
- {doc}`shipped-recons` — Methods used by the supplied reconstruction plugins.

## Simulation and deployment

- {doc}`virtual-scanner` — Signal model, waveform simulation and Fourier encoding.
- {doc}`site-packages` — Dependency checks and provenance of site-installed plugins.

```{toctree}
:hidden:

layout
protocol-wire
design-calls
sequence-definitions
ir-cache
sar-ratios
reconstruction-client
reconstruction-proxy
calibration
shipped-recons
virtual-scanner
site-packages
```
