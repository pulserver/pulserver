# Plugin tools

Helpers for {meth}`~pulserver.design.SequencePlugin.evaluate` to obtain acquisition properties from a designed sequence, and to include explicit saturation bands in its protocol.

The Course lessons {doc}`Efficient evaluate() </generated/gallery/01-course/03_evaluate>` and {doc}`3D FSE with an approximate evaluate() </generated/gallery/01-course/05_fse_evaluate>` illustrate their use.

```{eval-rst}
.. currentmodule:: pulserver.tools
```

## Evaluation

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.dummy_count` | Return the dummy repetitions the sequence function plays before acquiring. |
| {obj}`~pulserver.tools.pixel_bandwidth` | Return the nominal pixel bandwidth (Hz) of the first readout of a sequence. |
| {obj}`~pulserver.tools.readout_bandwidth` | Return the receiver bandwidth in Hz of a sequence: the inverse of the dwell time of its first ADC event outside a navigator. |
| {obj}`~pulserver.tools.imaging_readout` | Return the sample count and dwell time of the first imaging ADC event of a sequence, for the noise prescan. |
| {obj}`~pulserver.tools.heaviest_encoding` | Return a copy of one designed train with its phase encodes rescaled to those of the scan's heaviest train, for its gradient layout. |
| {obj}`~pulserver.tools.design_clear_of_forbidden_bands` | Design at the shortest TR, lengthened until the gradients drive none of the gradient coil's forbidden bands. |
| {obj}`~pulserver.tools.memoized` | Return a value worked out once for every call of a warm design server. |

The RF and gradient layouts of a designed repetition are
{meth}`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>` and
{meth}`GradLayout.from_sequence <pulserver.design.GradLayout.from_sequence>`.

## Saturation bands

The explicit saturation bands an operator places on the console's graphic Rx,
in the physical frame.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.saturation_band_entries` | Return the protocol entries of the explicit saturation bands, none of them on. |
| {obj}`~pulserver.tools.saturation_band_arguments` | Return the arguments with the console's bands as the ones a sequence function plays. |
