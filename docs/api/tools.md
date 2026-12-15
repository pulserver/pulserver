# Plugin tools API

Measures an {meth}`~pulserver.design.SequencePlugin.evaluate` reads off one
designed repetition: the edge prescriptions it designs, the values the design
achieves, the scan time, and the RF and gradient layouts; and the explicit
saturation bands a console prescribes. Each is imported by name where a plugin
uses it.

```{eval-rst}
.. currentmodule:: pulserver.tools
```

## Evaluation

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.edge_arguments` | Return the arguments that play, on each phase-encoding axis of ``axes``, the centre line and the edge of k-space. |
| {obj}`~pulserver.tools.achieved_values` | Return the values the design achieved of the entries the plugin declares. |
| {obj}`~pulserver.tools.dummy_count` | Return the dummy repetitions the sequence function plays before acquiring. |
| {obj}`~pulserver.tools.pixel_bandwidth` | Return the nominal pixel bandwidth (Hz) of the first readout of a sequence. |
| {obj}`~pulserver.tools.heaviest_encoding` | Return a copy of one designed train with its phase encodes rescaled to those of the scan's heaviest train, for its gradient layout. |
| {obj}`~pulserver.tools.slice_packets` | Return the slices of each packet of a 2D scan, and the TR each packet plays at. |
| {obj}`~pulserver.tools.design_clear_of_forbidden_bands` | Design at the shortest TR, lengthened until the gradients drive none of the gradient coil's forbidden bands. |
| {obj}`~pulserver.tools.memoized` | Return a value worked out once for every call of a warm design server. |

The RF and gradient layouts of a designed repetition are
{meth}`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>` and
{meth}`GradRepetition.from_sequence <pulserver.design.GradRepetition.from_sequence>`.

## Saturation bands

The explicit saturation bands an operator places on the console's graphic Rx,
in the physical frame.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.saturation_band_entries` | Return the protocol entries of the explicit saturation bands, none of them on. |
| {obj}`~pulserver.tools.saturation_band_arguments` | Return the arguments with the console's bands as the ones a sequence function plays. |
