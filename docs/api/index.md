# API reference

## Writing sequences and reconstructions

The objects plugins are written with.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`protocol` | `pulserver.protocol` | Protocol keys, presets and the prescription |
| {doc}`design` | `pulserver.design` | {class}`~pulserver.design.SequencePlugin`, its UI entries and layouts |
| {doc}`tools` | `pulserver.tools` | Measures an `evaluate()` states: edge prescriptions, layouts, achieved values |
| {doc}`ir` | `pulserver.ir` | Conversion of a design into the IR cache, its checks and playout |
| {doc}`mrd` | `pulserver.mrd` | MRD acquisitions, buckets, header entries and readout labels |
| {doc}`recon` | `pulserver.recon` | {class}`~pulserver.recon.ReconPlugin`, its context, buffers and results |
| {doc}`zoo` | `pulserver._zoo` | The sequence and reconstruction plugins pulserver ships |

## Scanner integration

The objects an interpreter or reconstruction host calls; plugin authors need
none of them.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`host` | `pulserver.host` | Design calls, the design store, the wire blocks and the playout model |
| {doc}`validate` | `pulserver.validate` | Playout validation against a recording or the IR cache |
| {doc}`proxy` | `pulserver.proxy` | Reconstruction proxy, design lookup and MRD enrichment |

The C library an interpreter links is documented in its public headers,
[`src/c/include/pulseg/`](https://github.com/pulserver/pulserver/tree/main/src/c/include/pulseg),
starting from `pulseg.h`.

## Virtual scanner

A scanner and its interpreter simulated, to run plugins end to end without one.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`virtual` | `pulserver.virtual` | Phantoms, the virtual console and scan, and the reconstruction client |

```{toctree}
:hidden:

protocol
design
tools
ir
mrd
recon
zoo
host
validate
proxy
virtual
```
