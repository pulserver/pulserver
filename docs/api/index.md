# API reference

Conceptual background is in {doc}`../explanations/index` and procedures in the
{doc}`user guide <../user-guide/index>`.

## Writing sequences and reconstructions

The objects a sequence plugin and a reconstruction plugin are written with,
beside the public APIs of pypulseqpp and bartorch.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`protocol` | `pulserver.protocol` | Protocol keys, presets and the prescription |
| {doc}`design` | `pulserver.design` | {class}`~pulserver.design.SequencePlugin`, its UI entries and layouts |
| {doc}`tools` | `pulserver.tools` | Measures an `evaluate()` states: edge prescriptions, layouts, achieved values |
| {doc}`recon` | `pulserver.recon` | {class}`~pulserver.recon.ReconPlugin`, its context, buffers and results |
| {doc}`mrd` | `pulserver.mrd` | MRD acquisitions, buckets, header entries and readout labels |
| {doc}`ir` | `pulserver.ir` | Conversion of a design into the IR cache, its checks and playout |
| {doc}`virtual` | `pulserver.virtual` | Phantoms, the virtual console and scan, and the reconstruction client |
| {doc}`zoo` | `pulserver._zoo` | The sequence and reconstruction plugins pulserver ships |

## Scanner integration

The objects an interpreter or a reconstruction host calls; a plugin author
needs none of them.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`host` | `pulserver.host` | Design calls and the design store |
| {doc}`proxy` | `pulserver.proxy` | Reconstruction proxy, design lookup and MRD enrichment |
| {doc}`validate` | `pulserver.validate` | Playout validation against a recording or the IR cache |

The protocol wire blocks ({doc}`protocol`) and the IR's sequencer, vendor and
wave-budget objects ({doc}`ir`) are listed on those pages under their own
headings.

The C library a scanner interpreter links is documented in its public headers,
[`src/c/include/pulseg/`](https://github.com/pulserver/pulserver/tree/main/src/c/include/pulseg),
starting from `pulseg.h`.

```{toctree}
:hidden:

protocol
design
tools
recon
mrd
ir
virtual
zoo
host
proxy
validate
```
