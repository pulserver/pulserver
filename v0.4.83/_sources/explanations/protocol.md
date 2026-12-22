# Protocol resolution

```{admonition} TL;DR
:class: tldr

- The protocol defines the correspondence between scanner console parameters and
  sequence function arguments.
- Protocol evaluation determines the achievable acquisition parameters and estimates the
  scan duration without generating the entire sequence.
- Optional RF and gradient layouts support preliminary estimates of SAR and hardware
  heating by the scanner.
```

In clinical MRI, the acquisition parameters prescribed at the scanner console are
subject to constraints imposed by the pulse sequence design and the scanner hardware.
For example, the minimum echo time depends on the duration and temporal arrangement of
the RF pulses, gradient waveforms and readout events.

Pulserver distinguishes the **requested protocol**, which contains the prescribed
parameters, from the **resolved protocol**, which contains the parameters obtained from
sequence design. This distinction enables interactive protocol modification at the
scanner console.

## Protocol parameterization

A {class}`~pulserver.design.SequencePlugin` associates scanner console parameters with
the arguments of a sequence function. Each configurable entry defines its default value
and, depending on its type, admissible range, units and a set of discrete choices or
presets.

The {class}`~pulserver.design.Protocol` object provides the corresponding values in the
units expected by the sequence function. This separates sequence design from the
conventions adopted by the scanner user interface and communication protocol. The
following table illustrates the conversion for two typical protocol parameters.

| Parameter | Console | Communication protocol | Sequence function |
| --- | ---: | ---: | ---: |
| Echo time | 3.2 ms | 3200 µs | 0.0032 s |
| Field of view | 240 mm | 240 mm | 0.24 m |

Spatial prescription parameters, including the field-of-view offset and orientation, are
retained separately from the sequence function arguments. The offset is expressed in mm
along the logical readout, phase and slice axes, and the orientation is represented by a
rotation matrix from logical to physical coordinates. Both are retained during protocol
resolution and applied during the conversion to the scanner representation.

## Protocol evaluation

A sequence plugin implements two complementary operations:
{meth}`~pulserver.design.SequencePlugin.evaluate`, which determines the resolved
protocol, and {meth}`~pulserver.design.SequencePlugin.generate`, which produces the
complete sequence or sequence chain for acquisition, with any prescans preceding the
main sequence.

During protocol evaluation, omitted parameters are initialized to their default values
and the requested protocol is converted to the sequence function's parameterization. The
`evaluate()` method returns an {class}`~pulserver.design.Evaluation` containing the
resolved protocol, an optional estimate of the scan duration and additional information
for the scanner console. Its default implementation accepts the requested protocol
unchanged and does not provide estimates. An infeasible prescription can be rejected by
raising a `ValueError` or `AssertionError`; the corresponding diagnostic is returned to
the console. Other exceptions also result in an invalid reply, with the exception type
and plugin name reported and the traceback logged.

Since an evaluation may be requested after every parameter modification, its
computational cost should remain largely independent of the total scan duration. The
shipped sequence plugins achieve this by designing a limited number of representative
repetitions (such as phase-encoding lines, radial spokes, echo trains or inversion
shots), or constructing only the relevant sequence modules, and determining the scan
duration from the acquisition parameters.

For a simple acquisition consisting of $N_{\mathrm{rep}}$ repetitions of duration $T_R$,
the scan duration is

$$
T_{\mathrm{scan}}=N_{\mathrm{rep}}T_R,
$$

where $N_{\mathrm{rep}}$ is the number of repetitions and $T_R$ is the repetition time
in s. More complex acquisitions may require additional contributions associated with
preparatory modules, prescans, dummy excitations and physiological triggering.

## Timing presets and numerical precision

Timing presets allow acquisition parameters to be specified in terms of design
constraints rather than numerical values. For example, the *Minimum* echo time preset
requests the shortest achievable echo time for the prescribed acquisition and scanner
limits.

Presets are represented by negative integer codes in the communication protocol. The
sequence plugin translates these codes into the corresponding sequence design arguments,
such as `None` for automatic determination of the minimum echo time, a fixed time in
seconds, or a time computed from the scanner limits. During resolution, numerical values
obtained from the sequence design can replace the corresponding presets.

Numerical timing parameters are exchanged as integer microseconds, whereas other
floating-point protocol parameters are represented with six significant digits. Times
are rounded to the nearest microsecond, with ties rounded to even. This conversion
accounts for the numerical precision of parameters stored by the scanner.

Protocol resolution is designed to be idempotent: under unchanged evaluation conditions,
submitting the resolved protocol as a new request should reproduce the same resolved
parameter values. This property ensures consistency between the protocol displayed at
the console and the subsequent sequence design. An informational message explaining a
change in the original request need not be reproduced when the resolved protocol is
submitted again.

## RF and gradient layouts

Protocol evaluation can also provide the scanner with representative descriptions of the
RF and gradient waveforms before the complete sequence is generated.

The {class}`~pulserver.design.RfLayout` describes the RF pulse definitions and their
instances within a repetition, including their amplitudes and the repetition period. The
{class}`~pulserver.design.GradLayout` describes the repetition with the greatest
gradient energy for each included subsequence, together with the number of repetitions
per period and the period duration.

These representations enable the scanner's own routines to estimate SAR, RF coil heating
and gradient coil heating during protocol prescription. Where permitted by the sequence
design, the scanner may increase the repetition period to meet the corresponding
constraints. The evaluation can identify acquisitions for which increasing the minimum
$T_R$ only extends the closing delay, and can report independently adjustable periods
for prescans.

Acceptance of a protocol during evaluation does not establish the safety of the complete
acquisition. The generated sequence remains subject to the applicable pre-playout checks
and scanner supervision ({doc}`safety-checks`).

```{note}
The API reference on {doc}`sequence plugins <../api/design>` describes the plugin hooks,
`Protocol`, `Evaluation` and the RF and gradient layouts. The {doc}`protocol reference <../api/protocol>` lists the supported protocol parameters and presets.
```

```{tip}
The Course lessons on {doc}`sequence plugin hooks <../generated/gallery/01-course/02_three_hooks>` and {doc}`efficient protocol evaluation <../generated/gallery/01-course/03_evaluate>` demonstrate the declaration and evaluation
of a protocol.
```
