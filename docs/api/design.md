# Scanner sequences

A sequence function bound to the entries of the scanner protocol.

```{eval-rst}
.. currentmodule:: pulserver.design
```

A plugin file in the design calls' plugin directory defines one
{class}`SequencePlugin` subclass. Its `app` is a function returning sequences,
and its `protocol` maps each key of the interpreter's parameter table, a
{data}`~pulserver.protocol.ProtocolKey`, to an entry naming the argument of the
sequence function it sets. Its methods evaluate a request into the protocol the design plays
and write the design. Conversion between the UI's units and the sequence function's SI
arguments, and the rounding of resolved values to the precision of a float32
control variable, are described in {doc}`../explanations/protocol`.

## Sequence

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.SequencePlugin` | A sequence function bound to the scanner protocol. |
| {obj}`~pulserver.design.Evaluation` | The outcome of evaluating a valid protocol: the protocol the design achieves, its scan time, a note and optionally its RF layout. |
| {obj}`~pulserver.design.Protocol` | The values of a protocol in the units of the sequence function's arguments, convertible from and to the wire values. |
| {obj}`~pulserver.design.ScannerSequence` | Deprecated name of {class}`~pulserver.design.SequencePlugin`. |
| {obj}`~pulserver.design.load_plugin` | Import a plugin file and instantiate the sequence plugin it defines. |
| {obj}`~pulserver.design.load_exam` | Open the cache of the current exam, given to a design hook as `exam`. |
| {obj}`~pulserver.design.design_period` | The length a scanner asked back for a named period of the design, `None` where it asked none. |

## Options

A plugin's options are module constants that shape its sequence function and
the protocol it declares. Each is a user entry holding the index of its value
among its choices, and a design call loads the plugin at the options its
request states ({ref}`plugin-options`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.option` | Declare an option at a user entry; the value the plugin is loaded with. |
| {obj}`~pulserver.design.OptionParam` | The entry an option is listed as: the index of its value among its choices. |
| {obj}`~pulserver.design.OptionError` | An option a plugin is loaded with that it does not declare or take, or a declaration the console cannot list. |

## Recon parameters

Values a sequence states for its reconstruction, which the proxy copies into
the MRD header.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.recon_parameters` | State values as definitions listed in `ReconParameters`, each reaching the header as a user parameter string. |
| {obj}`~pulserver.design.RECON_PARAMETERS` | Name of the definition listing them. |

## RF layout

The RF an evaluation states: the RF definitions of a sequence, the instances of
one TR in play order and the protocol entry each instance's amplitude follows
({doc}`../explanations/protocol`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.RfLayout` | The RF definitions a plugin plays and the instances of one TR, each with the control its amplitude follows. |
| {obj}`~pulserver.design.RfControl` | A control an RF amplitude follows: the flip angle or a float user entry. |

## Gradient layout

The gradients an evaluation states: per subsequence a scanner costs the
heating of, its repetition of most gradient energy, the copies a period plays
and the period, the TR or the design's own
({doc}`../explanations/protocol`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.GradLayout` | The gradients of a protocol a scanner estimates their heating from: one period per subsequence it costs. |
| {obj}`~pulserver.design.GradRepetition` | A subsequence's heaviest repetition and the period it repeats at. |
| {obj}`~pulserver.design.GradShape` | The gradients of one repetition, as corner points along the logical axes. |
| {obj}`~pulserver.design.GradControl` | What a period follows: the protocol's TR, or nothing the console sets. |

## UI entries

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.TimeParam` | Time entry in integer microseconds, bound to an argument in seconds, with presets. |
| {obj}`~pulserver.design.FloatParam` | Float entry, bound to an argument scaled from the UI unit. |
| {obj}`~pulserver.design.IntParam` | Integer entry. |
| {obj}`~pulserver.design.BoolParam` | Checkbox. |
| {obj}`~pulserver.design.ChoiceParam` | Choice among the members of a `StrEnum`; the argument receives the member. |
| {obj}`~pulserver.design.StringListParam` | Deprecated: a `ChoiceParam` over an enum built from option strings. |
| {obj}`~pulserver.design.AveragesParam` | Number of signal averages, NEX, which every plugin lists unless it declares its own: the main sequence is played that many times in its block table. |
| {obj}`~pulserver.design.FrequencyDirectionParam` | The console's phase/frequency swap, `swap_phase_freq`, which every plugin lists unless it declares its own; it reaches the design as the prescription rotation. |
| {obj}`~pulserver.design.StatedParam` | Choice the sequence states, bound to no argument, such as a 3D sequence's `imaging_mode`; any other value is refused. |
| {obj}`~pulserver.design.ConfigParam` | Value declared to the interpreter; not shown or edited. |
| {obj}`~pulserver.design.Description` | Read-only text row. |
