# Plugin tools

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
| {obj}`~pulserver.tools.achieved` | Return the values the design achieved of the entries the plugin declares. |
| {obj}`~pulserver.tools.extremes` | Return the arguments that play, on each phase-encoding axis of ``axes``, the centre line and the edge of k-space. |
| {obj}`~pulserver.tools.dummies` | Return the dummy repetitions the sequence function plays before acquiring. |
| {obj}`~pulserver.tools.repetitions_of` | Return how many repetitions ``main`` plays and how long each lasts, in seconds. |
| {obj}`~pulserver.tools.pixel_bandwidth` | Return the nominal pixel bandwidth (Hz), the inverse ADC window duration. |
| {obj}`~pulserver.tools.rf_layout` | Return the RF of the TR of ``main`` that begins ``start`` seconds into it. |
| {obj}`~pulserver.tools.grad_repetition` | Return the heaviest repetition of ``sequence`` (``GradShape.heaviest``), ``groups`` groups of ``copies`` a ``period``. |
| {obj}`~pulserver.tools.heaviest_views` | Rescale the phase encodes of one designed train to those of the heaviest train of the scan, for its gradient layout. |

## Echo trains

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.one_train` | Return one echo train of an FSE scan, and the representative sequence of its evaluation. |
| {obj}`~pulserver.tools.echo_train_layout` | Return the RF layout of the train of an FSE scan that plays the most RF power. |
