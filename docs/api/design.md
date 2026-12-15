# Scanner sequences API

A sequence function bound to the entries of the scanner protocol.

```{eval-rst}
.. currentmodule:: pulserver.design
```

A plugin file in the design calls' plugin directory defines one
{class}`SequencePlugin` subclass. Its `generate()` calls a function returning
sequences, and its `protocol` maps each key of the interpreter's parameter table, a
`ProtocolKey`, to an entry naming the argument of the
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
| {obj}`~pulserver.design.load_sequence_plugin` | Import a plugin file and instantiate the sequence plugin it defines. |
| {obj}`~pulserver.design.load_exam` | Open the cache of the current exam, given to a design hook as `exam`. |
| {obj}`~pulserver.design.DesignPeriod` | A period of the design that a scanner may lengthen, stated in an evaluation's `periods`. |
| {obj}`~pulserver.design.design_period` | The period a scanner asked back for a named design period; `None` where it asked none. |

## Options

An option is a user entry declared with `reload=True`: a design call loads the
plugin at the options its request states, and
{meth}`~pulserver.design.SequencePlugin.protocol_entries` returns the entries
the plugin lists with them ({ref}`plugin-options`).

## Recon parameters

Values a sequence states for its reconstruction, which the proxy copies into
the MRD header.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.set_recon_parameters` | State values as definitions listed in `ReconParameters`, each reaching the header as a user parameter string. |

## RF layout

The RF an evaluation states: the RF definitions of a sequence, the instances of
one TR in play order and the protocol entry each instance's amplitude follows
({doc}`../explanations/protocol`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.RfLayout` | The RF definitions a plugin plays and the instances of one TR. |

## Gradient layout

The gradients an evaluation states: per subsequence a scanner costs the
heating of, its repetition of most gradient energy, the copies a period plays
and the period, the TR or the design's own
({doc}`../explanations/protocol`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.GradLayout` | The gradients of a protocol a scanner estimates their heating from: one period per subsequence it costs. |
| {obj}`~pulserver.design.GradRepetition` | A subsequence's heaviest repetition and the period it repeats at. |

## UI entries

Each entry is named by the console widget it is. A user entry (`UserKey`) is a
type-in entry with a `description`, which the console shows as its name. At
`TE`, `TE2`, `TR`, `Trecovery` and `prep_time` the wire carries integer
microseconds and the argument is in seconds. A `StrEnum` member in place of an
entry is a choice the sequence states, such as
`UIParam.IMAGING_MODE: ImagingMode.THREE_D`; an `int` is a value the interpreter
reads once and never shows, such as `ConfigKey.ENABLE_SAR_BURST_MODE: 1`.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.TypeInFloat` | Type-in number, bound to an argument scaled from the console unit. |
| {obj}`~pulserver.design.DropdownFloat` | Number chosen from up to five values; at a time key, also from presets such as the minimum TE. |
| {obj}`~pulserver.design.TypeInInt` | Type-in integer; at `NEX` with no argument, the number of signal averages; with `reload`, a plugin option. |
| {obj}`~pulserver.design.DropdownInt` | Integer chosen from up to five values. |
| {obj}`~pulserver.design.Dropdown` | Choice among the members of a `StrEnum`; the argument receives the member. |
| {obj}`~pulserver.design.Checkbox` | Checkbox. |
