# Protocol resolution

```{admonition} TL;DR
:class: tldr

- Every edit is answered by your plugin's `evaluate`; the scanner shows the value the design achieves.
- The shipped plugins design a few repetitions and extrapolate the scan time, so a reply takes tens of milliseconds.
- A resolved protocol sent back resolves to itself, and so to the same design.
```

A requested value is not always achievable: an echo time may be shorter than
the readout permits, a bandwidth is realized on the ADC raster, and *Minimum*
has no number until the sequence is designed. So every edit in the scanner UI
is answered by your plugin. Lesson 2 of the {doc}`Course <../examples/course>`
writes such a plugin.

## Capabilities

:::{container} capabilities

- **Lists the protocol a plugin declares, times in integer microseconds and presets as negative codes.**

  Code: `pulserver design list`, {mod}`pulserver.protocol`. Tests: *every listed line matches the interpreter grammar* (`test_wire.py`); *a time is listed in integer microseconds* (`test_resolution.py`).
- **Completes a request with the initial values of the entries it omits.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Test: *an entry's default is the protocol's initial value in place of the app's* (`test_resolution.py`).
- **Resolves a request through your `evaluate` and replies with the values the design achieves.**

  Code: {meth}`~pulserver.design.SequencePlugin.evaluate`, {class}`~pulserver.design.Evaluation`. Tests: *a minimum request resolves to the designed value* (`test_resolution.py`); *a valid reply carries the protocol duration and note of the evaluation* (`test_sequence_plugin.py`).
- **Refuses an infeasible request with your sequence's error message, and an undeclared entry by name.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Tests: *an infeasible protocol is invalid with the design error as info*; *a request for an undeclared entry is invalid and names it* (`test_resolution.py`); *a pypulseq feasibility assertion is an expected rejection* (`test_sequence_plugin.py`).
- **Resolves a resolved protocol to itself.**

  Code: {class}`~pulserver.design.Protocol`. Tests: *resolving a resolved protocol changes nothing*; *a resolved protocol survives cv storage* (`test_resolution.py`); *a float is carried to six significant digits and a time to a microsecond* (`test_protocol.py`).
- **Converts between wire units and the sequence function's SI arguments in one place.**

  Code: {meth}`~pulserver.design.Protocol.from_wire`, {meth}`~pulserver.design.Protocol.to_wire`. Tests: *a protocol holds the values in the units of the application arguments*; *a protocol converts back to the wire values it was made from* (`test_protocol.py`).
- **Carries the prescription (offset and rotation) through unchanged and binds it to no argument.**

  Code: {mod}`pulserver.protocol`. Tests: *the prescription travels through resolution unchanged*; *a sequence plugin may not bind a prescription entry*; *a request whose rotation is not orthonormal is invalid* (`test_resolution.py`).
- **Adds averages to every plugin, repeating the main sequence but not its prescans.**

  Code: {class}`~pulserver.design.SequencePlugin`. Tests: *every plugin offers its averages unless it declares them*; *the averages repeat the main sequence and not its prescans*; *the scan time counts every average* (`test_sequence_plugin.py`).
- **Replies, when asked, with the RF layout of one TR.**

  Code: {class}`~pulserver.design.RfLayout`. Tests: *a gre layout is one excitation and lists one definition whatever the matrix*; *a validated amplitude times the listed peak is the peak the instance plays*; *the rf layout is sent only when asked* (`test_rf_layout.py`); *an epi layout plays the rf power of its calibration*; *the 2d epi states its excitation by the number the listing gives it* (`test_zoo_evaluation.py`).
- **Replies, when asked, with the gradient layout a scanner costs the heating from.**

  Code: {class}`~pulserver.design.GradLayout`, {func}`~pulserver.ir.heaviest_repetitions`. Tests: *the gradient layout is sent only when asked*; *a plugin stating no gradient layout replies as without the flag*; *the gradient layout round trips its corner points copies and periods*; *a period without a control is the one the design plays*; *an epi layout states the repetitions the stored design is costed on* (`test_grad_layout.py`); *the heaviest repetition of a designed chain starts the stretch from it* (`test_ir_gradient_stretch.py`).
- **Replies, when asked, whether the plugin's TR may be padded.**

  Code: {func}`~pulserver.protocol.format_tr_padding`, `pulserver.host._padding`. Tests: *the padding block is sent only when asked*; *a shipped plugin pads its tr only where a closing delay absorbs it*; *a plugin without a tr pads none* (`test_tr_padding.py`).
- **States the prescan periods a scanner may lengthen on their own, and designs them at the period asked back.**

  Code: {class}`~pulserver.protocol.DesignPeriod`, {func}`~pulserver.design.design_period`. Tests: *the padding block states the periods a scanner may lengthen*; *an epi validation states its field pair period* (`test_tr_padding.py`); *a field pair period asked back lengthens the pair and the scan and not the tr* (`test_zoo_evaluation.py`).
- **Ships evaluations that design a few TRs, however large the prescription.**

  Code: the shipped plugins, `src/pulserver/_zoo/sequences/`. Tests: *a zoo evaluation designs a few trs however large the prescription*; *an evaluation states the values and the scan time of the design* (`test_zoo_evaluation.py`).
- **States the scan time, RF and gradient heating of the shipped plugins as their designs play them, a train whose angles are solved for at the RMS of its angles, one pulse at its largest.**

  Code: the shipped plugins, `src/pulserver/_zoo/_evaluation.py`, `src/pulserver/_zoo/_fse.py`. Tests: *an evaluation states what its design plays within the tolerance*; *a proxy marked off states what its design plays within the tolerance*, expected to fail for each proxy known to be off (`test_zoo_proxy_accuracy.py`); *the periphery train an evaluation solves is the one its design plays* (`test_zoo_evaluation.py`).

:::

## Division of responsibility

- **Your plugin decides what `evaluate` reports**: one designed TR, times from block durations, or the request accepted as it is. The default accepts the protocol and builds nothing.
- **The interpreter draws the UI**, converts microseconds to the milliseconds the operator types, and fills the prescription entries.

## Method

### Resolution

1. Every omitted entry takes its initial value, so a request is a complete prescription.
2. The wire values become the sequence function's SI arguments, a {class}`~pulserver.design.Protocol`, which your plugin evaluates under the design limits ({doc}`../user-guide/running`). A sequence function that cannot realize the prescription raises.
3. The reply carries the achieved protocol in wire values, the scan time, a note and, if asked, the RF and gradient layouts. The shipped plugins read `TE`, `TR` and `SliceThickness` from the definitions of the sequence they built, and the bandwidth from its dwell time.

A scan repeats one TR, so the shipped plugins design one line, partition,
spoke, interleaf, echo train or inversion shot of one slice, and multiply its
duration by the number of repetitions. The prescription entries
(`fov_offset_*` in mm, `fov_rotation_ij`) are filled by the interpreter,
returned unchanged, and applied by the host when it builds the IR.

### RF layout

An evaluation may also state the RF instances of one TR, each with the
protocol entry its amplitude follows, so that the scanner estimates the RF of
another prescription without a design call. Its size does not depend on the
matrix; {ref}`rf-layout` states its rules.

### Gradient layout

An evaluation may also state, per subsequence, its repetition of most gradient
energy and the period it repeats at, so that a scanner costs the gradient
heating of the prescription before the design. In server mode the scanner
raises the minimum TR where the TR does not fit, and lowers the gradient
amplitude the design is made under where a period no console entry sets
does not. {ref}`grad-layout` states its rules.

### TR padding

A reply may also say whether a longer TR only lengthens the pure delay that
closes each repetition, so that a scanner can lengthen the TR of a *Minimum*
TR protocol to meet a limit without moving another timing.
{ref}`padding-block` states how it is found.

### Presets and precision

A preset is a negative time shown as a word, such as *Minimum*
({class}`~pulserver.protocol.TEPreset`, {class}`~pulserver.protocol.TRPreset`).
Your plugin maps it to `None` (shortest achievable), a time, or a function of
the limits, and the reply carries the time the design achieved.

Times travel as integer microseconds and other floats at the six significant
digits a float32 parameter keeps, each with the scale between its UI unit and
the SI argument (`1e-3` for a field of view in mm). Because replies carry
exactly what the scanner stores, sending a resolved protocol back gives the
same protocol, and the same design ({doc}`architecture`).

## Examples

* {doc}`../generated/gallery/01-course/02_three_hooks` — a plugin written one hook at a time; {doc}`../generated/gallery/01-course/03_evaluate` writes its `evaluate`.
* {doc}`../user-guide/scanner-sequences` — writing a scanner sequence.
* {doc}`../api/design` — the scanner-sequence interface and its UI entries.
* {doc}`../api/protocol` — protocol entries and wire blocks.
* {doc}`/generated/gallery/02-tours/01_protocol_resolution` — bandwidth quantization and minimum echo time, executed.
