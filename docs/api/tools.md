# Plugin tools API

Measures an {meth}`~pulserver.design.SequencePlugin.evaluate` reads off one
designed repetition: the edge prescriptions it designs, the values the design
achieves, the scan time, and the RF and gradient layouts. Each is imported by
name where a plugin uses it.

```{eval-rst}
.. currentmodule:: pulserver.tools
```

## Evaluation

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.edge_arguments` | Return the arguments that play, on each phase-encoding axis of ``axes``, the centre line and the edge of k-space. |
| {obj}`~pulserver.tools.achieved` | Return the values the design achieved of the entries the plugin declares. |
| {obj}`~pulserver.tools.dummies` | Return the dummy repetitions the sequence function plays before acquiring. |
| {obj}`~pulserver.tools.pixel_bandwidth` | Return the nominal pixel bandwidth (Hz) of the first readout of a sequence. |
| {obj}`~pulserver.tools.heaviest_encoding` | Return a copy of one designed train with its phase encodes rescaled to those of the scan's heaviest train, for its gradient layout. |
| {obj}`~pulserver.tools.echo_train_layout` | Return the RF layout of the train of an FSE scan that plays the most RF power. |

The RF and gradient layouts of a designed repetition are
{meth}`RfLayout.of <pulserver.design.RfLayout.of>` and
{meth}`GradRepetition.of <pulserver.design.GradRepetition.of>`.
