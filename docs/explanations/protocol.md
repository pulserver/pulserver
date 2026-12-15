# Protocol resolution

```{admonition} TL;DR
:class: tldr

- The sequence plugin's `evaluate` answers every edit; the scanner shows the value the design achieves.
- The shipped plugins design one repetition and count the rest, so a reply takes tens of milliseconds.
- A resolved protocol sent back resolves to itself, and so to the same design.
```

A requested value is not always achievable, and *Minimum* has no number until
the sequence is designed. The sequence plugin therefore answers every edit.
Lesson 2 of the {doc}`Course <../examples/course>` writes one.

## Background

A scanner console shows a protocol: a list of parameters with a value, a
range, a step and a unit, such as TE in ms or a matrix of 128. A sequence
function does not work in these terms. It takes SI arguments (seconds, metres,
radians), and several of its results are not known until it has run: the
shortest achievable TE, the TR that follows from it and the scan time. A
product sequence hides this behind a timing calculation that runs on every edit.

A pulserver sequence plugin supplies that calculation in three parts:

- the **protocol** maps each console parameter to an argument of the sequence
  function, with its unit, range and presets such as *Minimum*;
- **`evaluate`** runs on every edit and returns the protocol the sequence
  would play, with the scan time and, optionally, the RF and gradient layouts
  from which the scanner costs SAR and heating;
- **`generate`** runs when the operator starts the scan and returns the
  sequences to play, prescans first.

Because the console waits for `evaluate`, it designs one repetition of the
sequence and counts the rest, instead of designing the whole scan. The scanner
then holds a request to values it can achieve: a preset resolves to a time, a
value is rounded to the console's precision, and an unreachable value is
refused with the sequence function's own message.

## Capabilities

:::{container} capabilities

- **Lists the protocol a plugin declares: times in integer microseconds, presets as negative codes.**

  Code: `pulserver design list`, {doc}`pulserver.protocol <../api/protocol>`. Tests: *every listed line matches the interpreter grammar* (`test_wire.py`); *a time is listed in integer microseconds* (`test_resolution.py`).
- **Fills omitted entries with their initial values.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Test: *an entry's default is the protocol's initial value in place of the app's* (`test_resolution.py`).
- **Replies with the values the design achieves.**

  Code: {meth}`~pulserver.design.SequencePlugin.evaluate`, {class}`~pulserver.design.Evaluation`. Tests: *a minimum request resolves to the designed value* (`test_resolution.py`); *a valid reply carries the protocol duration and note of the evaluation* (`test_sequence_plugin.py`).
- **Refuses an infeasible request with the sequence function's message.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Tests: *an infeasible protocol is invalid with the design error as info*; *a request for an undeclared entry is invalid and names it* (`test_resolution.py`).
- **Resolves a resolved protocol to itself.**

  Code: {class}`~pulserver.design.Protocol`. Tests: *resolving a resolved protocol changes nothing*; *a resolved protocol survives cv storage* (`test_resolution.py`).
- **Converts between wire units and SI arguments in one place.**

  Code: {meth}`~pulserver.design.Protocol.from_wire`, {meth}`~pulserver.design.Protocol.to_wire`. Tests: *a protocol holds the values in the units of the application arguments*; *a protocol converts back to the wire values it was made from* (`test_protocol.py`).
- **Passes the prescription (offset and rotation) through unchanged.**

  Code: {doc}`pulserver.protocol <../api/protocol>`. Tests: *the prescription travels through resolution unchanged*; *a sequence plugin may not bind a prescription entry* (`test_resolution.py`).
- **Averages repeat the main sequence, not its prescans.**

  Code: {class}`~pulserver.design.SequencePlugin`. Tests: *a plugin lists averages only when it declares them*; *the averages repeat the main sequence and not its prescans* (`test_sequence_plugin.py`).
- **Replies, when asked, with the RF layout of one TR.**

  Code: {class}`~pulserver.design.RfLayout`. Tests: *a gre layout is one excitation and lists one definition whatever the matrix*; *a validated amplitude times the listed peak is the peak the instance plays* (`test_rf_layout.py`).
- **Replies, when asked, with the gradient layout for heating.**

  Code: {class}`~pulserver.design.GradLayout`, `heaviest_repetitions`. Tests: *the gradient layout is sent only when asked*; *the gradient layout round trips its corner points copies and periods* (`test_grad_layout.py`).
- **Replies, when asked, whether the TR may be padded.**

  Code: `format_tr_padding`, `pulserver.host._padding`. Tests: *the padding block is sent only when asked*; *a shipped plugin pads its tr only where a closing delay absorbs it* (`test_tr_padding.py`).
- **States the prescan periods a scanner may lengthen.**

  Code: `DesignPeriod`, `design_period`. Tests: *the padding block states the periods a scanner may lengthen* (`test_tr_padding.py`); *a field pair period asked back lengthens the pair and the scan and not the tr* (`test_zoo_evaluation.py`).
- **Shipped evaluations design a few TRs, however large the prescription.**

  Code: `src/pulserver/_zoo/sequences/`. Tests: *a zoo evaluation designs a few trs however large the prescription*; *an evaluation states the values and the scan time of the design* (`test_zoo_evaluation.py`).
- **Shipped evaluations match their designs.**

  Code: `src/pulserver/_zoo/_evaluation.py`, `src/pulserver/_zoo/_fse.py`. Tests: *an evaluation states what its design plays within the tolerance*; *a proxy marked off states what its design plays within the tolerance* (`test_zoo_proxy_accuracy.py`).

:::

## Division of responsibility

- **The plugin** decides what `evaluate` reports. The default accepts the protocol and builds nothing.
- **The interpreter** draws the UI, converts microseconds to milliseconds, and fills the prescription entries.

## Method

### Resolution

1. Omitted entries take their initial values.
2. Wire values become SI arguments, a {class}`~pulserver.design.Protocol`, evaluated under the design limits.
3. The reply carries the achieved protocol, the scan time, a note and, if asked, the layouts.

The shipped plugins design one repetition (a line, partition, spoke,
interleaf, echo train or inversion shot of one slice) and multiply its
duration. The prescription entries (`fov_offset_*` in mm, `fov_rotation_ij`)
return unchanged and are applied when the IR is built.

### Layouts and padding

The scanner costs RF ({ref}`rf-layout`) and gradient heating
({ref}`grad-layout`) from the evaluation's layouts before the design. A reply
may state that a longer TR only lengthens the closing delay, so the scanner
can lengthen a *Minimum* TR ({ref}`padding-block`).

### Presets and precision

A preset is a negative time shown as a word, such as *Minimum*
({class}`~pulserver.protocol.TEPreset`, {class}`~pulserver.protocol.TRPreset`).
The plugin maps it to `None` (shortest), a time, or a function of the limits;
the reply carries the achieved time.

Times travel as integer microseconds, other floats to six significant digits,
so a resolved protocol sent back gives the same design ({doc}`architecture`).

## Examples

* {doc}`../generated/gallery/01-course/02_three_hooks` and {doc}`../generated/gallery/01-course/03_evaluate`: a plugin and its `evaluate`.
* {ref}`Course, lesson 2 <sequence-functions>`: writing a sequence plugin.
* {doc}`../api/design`, {doc}`../api/protocol`: the interface and the entries.
* {doc}`/generated/gallery/02-tours/01_evaluation_tools`: the evaluation tools on a 3D gradient echo.
