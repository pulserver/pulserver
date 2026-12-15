# Protocol resolution

```{admonition} TL;DR
:class: tldr

- A protocol entry maps a console parameter to an argument of the sequence function, with unit, range and presets.
- `evaluate` resolves a request (e.g. TE *Minimum*) to the protocol the design achieves, with the scan time and the RF and gradient layouts.
- Times travel as integer µs, so a resolved protocol resolves to itself.
```

A scanner console edits a list of parameters, but a sequence is computed from SI arguments, and some of the values the operator sees, such as the shortest echo time, are known only after the sequence has been designed. A request for $T_E$ = *Minimum* is resolved to the protocol the design achieves, and a resolved protocol resolves to itself.

## Protocol and sequence arguments

A **protocol** is a list of parameters, each with a value, a range, a step and a unit: echo time $T_E$ in ms, repetition time $T_R$ in ms, a matrix of 128, a field of view in mm. A sequence function takes SI arguments (seconds, metres, radians). Several of its results are not known until it has run: the shortest achievable $T_E$, the $T_R$ that follows from it and the scan time. A product sequence hides this behind a timing calculation that runs on every edit.

A pulserver sequence plugin supplies that calculation in three parts:

- the **protocol** maps each console parameter to an argument of the sequence function, with its unit, range and presets such as *Minimum*;
- **`evaluate`** runs on every edit and returns the protocol the sequence would play, with the scan time and, optionally, the RF and gradient layouts from which the scanner costs SAR and heating;
- **`generate`** runs when the operator starts the scan and returns the sequences to play, prescans first.

## Resolution

Resolution maps a requested protocol $p$ to the achieved protocol $\hat p$:

$$
\hat p = \mathcal{E}(p, \mathcal{L}),
$$

where:

- $\mathcal{E}$ is the plugin's `evaluate`;
- $\mathcal{L}$ is the set of scanner limits (gradient amplitude and slew rate, RF limits) the design is held to.

The steps are:

1. Omitted entries take the `default=` value their entry states.
2. Wire values become SI arguments in a {class}`~pulserver.design.Protocol`.
3. `evaluate` returns the achieved protocol, the scan time, a note and, when asked, the layouts. An exception from the sequence function refuses the request and its message is the note.

The console waits for `evaluate`, so a shipped plugin designs one repetition (a line, partition, spoke, interleaf, echo train or inversion shot of one slice) and multiplies:

$$
T_{\text{scan}} = N_{\text{rep}}\, T_R,
$$

where $N_{\text{rep}}$ is the number of repetitions the prescription requires and $T_R$ is the repetition time of the designed one, in s. The prescription entries (`fov_offset_*` in mm, `fov_rotation_ij`) return unchanged and are applied when the IR is built.

## Presets and precision

A preset is a negative time shown as a word, such as *Minimum* ({class}`~pulserver.protocol.TEPreset`, {class}`~pulserver.protocol.TRPreset`). The plugin maps it to `None` (the shortest), a time, or a function of the limits, and the reply carries the achieved time.

Echo, repetition, recovery and preparation times travel as integer microseconds, and other floats to six significant digits. Resolving a resolved protocol therefore changes nothing, and it gives the same design ({doc}`architecture`).

Worked example. The gradient echo receives $T_E$ = *Minimum* with a matrix of 64. The sequence function designs one repetition and reports its shortest echo time, 2760 µs, and a repetition time of 250 000 µs, and the reply carries both. Sending that reply back as a request resolves to $T_E$ = 2760 µs again, because the value is already an integer number of microseconds. A request of 1000 µs is refused with the sequence function's message that the shortest echo time this readout achieves is 2.760 ms.

## Layouts and padding

The scanner costs RF and gradient heating from the evaluation's layouts before the design exists. The **RF layout** lists the distinct pulses of one repetition with their peak amplitudes; the **gradient layout** gives the corner points of the heaviest repetition for gradient heating. A reply may also state that a longer $T_R$ only lengthens the closing delay, so the scanner can lengthen a *Minimum* $T_R$, and it states the prescan periods the scanner may lengthen.

## Resolution in code

```python
class Resolved(Gre2D):
    def evaluate(self, system, protocol):
        seq = self.app(system, **protocol.arguments)
        achieved = {UIParam.TE: seq.definitions["TE"][0],
                    UIParam.TR: seq.definitions["TR"][0]}
        return Evaluation(protocol.replace(achieved), sequences.chain_duration(seq))

reply = Resolved().validate(system, {"TE": TEPreset.MINIMUM, "nx": 64})
```

- `protocol.arguments` holds the request as the SI keyword arguments of the sequence function; a *Minimum* preset arrives as `None`.
- `seq.definitions["TE"]` is the echo time the design achieved, in seconds; `protocol.replace` puts it back into the protocol.
- `pypulseqpp.sequences.chain_duration` sums the durations of the chain: the scan time of the reply.
- {meth}`~pulserver.design.SequencePlugin.validate` fills omitted entries, converts the wire values and calls `evaluate`; `reply.values["TE"]` is the achieved echo time in microseconds. This `evaluate` designs the whole scan for brevity; a shipped plugin designs one repetition.

## Wrapping up

The operator's request for the gradient echo resolves to the echo time and repetition time its design achieves, and the reply resolves to itself. A resolved protocol says what the gradient echo plays, not whether the scanner may play it: `evaluate` designs on the logical axes, while the 45° prescription adds gradients on the physical ones ({doc}`safety-checks`).

```{note}
{class}`~pulserver.design.SequencePlugin` declares the protocol, {meth}`~pulserver.design.SequencePlugin.evaluate` and {class}`~pulserver.design.Evaluation` state the reply, {class}`~pulserver.design.RfLayout` and {class}`~pulserver.design.GradLayout` the layouts, and {doc}`../api/protocol` the entries.
```

```{tip}
{doc}`../generated/gallery/01-course/02_three_hooks` and {doc}`../generated/gallery/01-course/03_evaluate` write a plugin and its `evaluate`.
```
