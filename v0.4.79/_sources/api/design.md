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

Each entry defines a console parameter and its corresponding sequence
function argument. Numeric parameters support up to five preset values in
addition to manual entry. Custom numeric parameters (`UserKey`) use `Float` or
`Int`; the entry descriptions serve as console labels.

The wire format represents `TE`, `TE2`, `TR`, `Trecovery` and `prep_time` as
integer microseconds; the corresponding sequence function arguments are in
seconds. A `StrEnum` member specifies a fixed setting, such as
`UIParam.IMAGING_MODE: ImagingMode.THREE_D`. An integer such as
`ConfigKey.ENABLE_SAR_BURST_MODE: 1` specifies a configuration parameter that
the interpreter reads once and does not display.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.Float` | Numeric parameter with unit conversion and, for timing entries, support for presets such as minimum TE. |
| {obj}`~pulserver.design.Int` | Integer parameter; defines the number of signal averages when used for `NEX` without a bound argument, or a plugin option with `reload=True`. |
| {obj}`~pulserver.design.Choice` | Console choice among `StrEnum` members (e.g. excitation type); passes the selected member to the sequence function. |
| {obj}`~pulserver.design.Flag` | Boolean console parameter passed to the sequence function as a `bool`. |

The available console parameters and timing presets are listed in {doc}`protocol`.

## Options

An option is a user entry declared with `reload=True`. Pulserver configures
the plugin using the option values specified in the design request.
{meth}`~pulserver.design.SequencePlugin.protocol_entries` returns the protocol
entries available under that configuration ({ref}`plugin-options`).

## Evaluation and timing

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.Evaluation` | Resolved protocol, estimated scan time, status note and optional waveform layouts. |
| {obj}`~pulserver.design.DesignPeriod` | A repetition period that the interpreter can request to be lengthened. |
| {obj}`~pulserver.design.design_period` | Return the interpreter's requested duration for a named period, if specified. |

The helpers in {doc}`tools` derive timing and acquisition parameters from a designed sequence. Offline calls to `SequencePlugin.validate()` and `SequencePlugin.design()` return a {class}`~pulserver.protocol.Validation` with the resolved wire values and estimates.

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
| {obj}`~pulserver.design.load_exam` | Open the current exam cache using the `exam` argument of a design hook. |

## Recon parameters

Sequence-specific reconstruction parameters, transferred by the proxy to the
MRD header.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.design.set_recon_parameters` | Record reconstruction parameters in Pulseq definitions for propagation to the MRD header. |
