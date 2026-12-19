# Plugin tools

Helpers for {meth}`~pulserver.design.SequencePlugin.evaluate` to obtain acquisition properties from a designed sequence, and to include explicit saturation bands in its protocol.

The Course lessons {doc}`Efficient evaluate() </generated/gallery/01-course/03_evaluate>` and {doc}`3D FSE with an approximate evaluate() </generated/gallery/01-course/05_fse_evaluate>` illustrate their use.

```{eval-rst}
.. currentmodule:: pulserver.tools
```

## Evaluation

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.dummy_count` | Return the number of dummy repetitions preceding data acquisition. |
| {obj}`~pulserver.tools.pixel_bandwidth` | Return the nominal pixel bandwidth (Hz) of the first readout of a sequence. |
| {obj}`~pulserver.tools.readout_bandwidth` | Return the receiver bandwidth in Hz of a sequence: the inverse of the dwell time of its first ADC event outside a navigator. |
| {obj}`~pulserver.tools.imaging_readout` | Return the sample count and dwell time of the first imaging ADC event of a sequence, for the noise prescan. |
| {obj}`~pulserver.tools.heaviest_encoding` | Return a copy of a designed train with phase-encoding gradient amplitudes rescaled to represent the train with the largest phase-encoding gradient energy, for the gradient layout. |
| {obj}`~pulserver.tools.design_clear_of_forbidden_bands` | Design at the shortest TR and, when needed, increase it in up to three redesign attempts to avoid forbidden-band excitation; leave final verification to the resonance check. |
| {obj}`~pulserver.tools.memoized` | Return a value cached by entry kind and key for subsequent calls to a warm design server; compute it on each call outside the server. |

The RF and gradient layouts of a designed repetition are
{meth}`RfLayout.from_sequence <pulserver.design.RfLayout.from_sequence>` and
{meth}`GradLayout.from_sequence <pulserver.design.GradLayout.from_sequence>`.

## Saturation bands

Explicit saturation bands defined on the console's graphical prescription
interface in the physical coordinate frame.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.saturation_band_entries` | Return protocol entries for explicit saturation bands, disabled by default. |
| {obj}`~pulserver.tools.saturation_band_arguments` | Return sequence function arguments updated with the explicit saturation bands prescribed at the console. |
