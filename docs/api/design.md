# Sequence plugins

Sequence plugins bind Pulseq sequence functions to the scanner's protocol. A subclass of {class}`~pulserver.design.SequencePlugin` defines the protocol and the sequence generation and evaluation hooks. The {doc}`../explanations/protocol` explanation describes unit conversion and protocol resolution.

```{eval-rst}
.. currentmodule:: pulserver.design
```

The Course lessons {doc}`Sequence plugin hooks </generated/gallery/01-course/02_three_hooks>` and {doc}`Efficient evaluate() </generated/gallery/01-course/03_evaluate>` introduce these interfaces.

## Sequence

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.SequencePlugin` | Base class for sequence plugins. |
| {obj}`~pulserver.design.Protocol` | Protocol values in the units expected by the sequence function. |
| {obj}`~pulserver.design.load_sequence_plugin` | Import a plugin file and instantiate the sequence plugin it defines. |

## UI entries

Each entry defines a console parameter and the sequence argument it controls.
Numeric parameters can provide up to five preset values in addition to manual entry. Custom numeric parameters (`UserKey`) use `Float` or `Int`; their descriptions provide the console labels. At
`TE`, `TE2`, `TR`, `Trecovery` and `prep_time` the wire carries integer
microseconds and the argument is in seconds. A `StrEnum` member in place of an
entry is a setting the sequence fixes, such as
`UIParam.IMAGING_MODE: ImagingMode.THREE_D`; an `int` is a value the interpreter
reads once and never shows, such as `ConfigKey.ENABLE_SAR_BURST_MODE: 1`.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.Float` | Number, scaled from the console unit; at a time key, also presets such as the minimum TE. |
| {obj}`~pulserver.design.Int` | Integer; at `NEX` with no argument, the number of signal averages; with `reload`, a plugin option. |
| {obj}`~pulserver.design.Choice` | Console setting among the members of a `StrEnum`, such as the excitation; the argument receives the member. |
| {obj}`~pulserver.design.Flag` | On/off setting; the argument receives a `bool`. |

The available console parameters and timing presets are listed in {doc}`protocol`.

## Options

An option is a user entry declared with `reload=True`: a design call loads the
plugin at the options its request states, and
{meth}`~pulserver.design.SequencePlugin.protocol_entries` returns the entries
the plugin lists with them ({ref}`plugin-options`).

## Evaluation and timing

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.Evaluation` | Resolved protocol, estimated scan time, status note and optional waveform layouts. |
| {obj}`~pulserver.design.DesignPeriod` | A repetition period that the interpreter can request to be lengthened. |
| {obj}`~pulserver.design.design_period` | Return the interpreter's requested duration for a named period, if specified. |

The helpers in {doc}`tools` derive timing and acquisition parameters from a designed sequence.

## RF layout

An RF layout describes the RF pulses and their instances within a repetition, including the protocol parameter that controls each amplitude (see {doc}`../explanations/protocol`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.RfLayout` | RF pulse definitions and their instances within one repetition. |

## Gradient layout

For each applicable subsequence, the gradient layout specifies the highest-energy repetition, its period and repetition count for the scanner's gradient heating calculation (see {doc}`../explanations/protocol`).

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.GradLayout` | Gradient waveforms and repetition periods used for scanner gradient heating estimates. |
| {obj}`~pulserver.design.GradRepetition` | Highest-energy repetition of a subsequence and its repetition period. |

## Exam data

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.load_exam` | Open the cache of the current exam, given to a design hook as `exam`. |

## Recon parameters

Values a sequence states for its reconstruction, which the proxy copies into
the MRD header.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.set_recon_parameters` | Record reconstruction parameters in Pulseq definitions for propagation to the MRD header. |
