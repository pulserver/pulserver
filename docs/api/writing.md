# Writing plugins

The objects a sequence plugin and a reconstruction plugin are written with.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`design` | `pulserver.design` | {class}`~pulserver.design.SequencePlugin`, its protocol entries, evaluation and layouts |
| {doc}`protocol` | `pulserver.protocol` | Protocol keys, presets and the prescription |
| {doc}`tools` | `pulserver.tools` | Measures an `evaluate()` states: heaviest encoding, readout, bandwidth |
| {doc}`recon` | `pulserver.recon` | {class}`~pulserver.recon.ReconPlugin`, its data, buffers and results |
| {doc}`mrd` | `pulserver.mrd` | MRD acquisitions, buckets, header entries and readout labels |
| {doc}`zoo` | `pulserver._zoo` | The sequence and reconstruction plugins pulserver ships |

```{toctree}
:hidden:

design
protocol
tools
recon
mrd
zoo
```
