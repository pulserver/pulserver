# Playout validation

Compare sequence execution against a hardware recording or its IR cache.

```{eval-rst}
.. currentmodule:: pulserver.validate
```

A hardware recording allows end-to-end comparison of gradient and RF
waveforms through conversion, interpretation and hardware execution. A
comparison against the IR cache tests the preservation of the gradient
waveforms during conversion, without an independent measurement of the
hardware output. Errors shared by conversion
and simulated execution cannot be detected by the latter. The
`Comparison.reference` field, also printed by the command, identifies the
reference used.

The transmit and gradient channels are recorded on separate timelines.
The `dead_time_us` parameter specifies how far the recording times are
advanced relative to the sequence on all channels; `rf_wait_us` specifies
the additional advance of the RF channels, both in microseconds. The
comparison records the offsets as `shift_us` and `rf_shift_us`, respectively
(the latter is the total RF offset). The comparison does not estimate it
from the waveforms, since fitting the alignment could conceal an actual
timing discrepancy.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.validate.validate` | Compare a sequence with its hardware recording or IR cache. |
