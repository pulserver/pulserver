# Writing plugins

The {doc}`../examples/course` introduces sequence and reconstruction plugin development. The interfaces are grouped below by the stage of the acquisition in which they are used.

## Sequence design

| Page | Contents |
| --- | --- |
| {doc}`design` | Sequence plugin contract, protocol entries, evaluation and layouts |
| {doc}`protocol` | Console parameter names, options and timing presets |
| {doc}`tools` | Helpers for protocol evaluation and saturation bands |

## Reconstruction

| Page | Contents |
| --- | --- |
| {doc}`recon` | Reconstruction plugin contract, k-space buffers, gadgets and calibration |
| {doc}`mrd` | Acquisition flags, encoding counters, header information and acquisition buckets |

For ready-to-run applications, consult {doc}`zoo`. The {doc}`ir` reference describes offline checking and conversion of a sequence.

```{toctree}
:hidden:

design
protocol
tools
recon
mrd
zoo
```
