# Protocol keys

The names and preset values used when defining the protocol of a sequence plugin. Use the entry types described in {doc}`design` to bind scanner parameters to sequence function arguments.

```{eval-rst}
.. currentmodule:: pulserver.protocol
```

The Course lesson {doc}`Sequence plugin hooks </generated/gallery/01-course/02_three_hooks>` demonstrates the definition of a scanner protocol.

## Parameter names

Each parameter name is a member of a `StrEnum`, so it compares and hashes as its wire name. The keys remain enum members until a wire block formats them.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.UIParam` | Collects the keys of every UI control, and returns the keys of the six explicit saturation bands, `exsat1` to `exsat6`. |
| {obj}`~pulserver.protocol.UserKey` | Keys of the float user entries, `user0_value` to `user45_value`. |
| {obj}`~pulserver.protocol.ConfigKey` | Keys the sequence declares to the interpreter rather than shows. |

## Console options

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.SequenceType` | Options of `sequence_type`. |
| {obj}`~pulserver.protocol.ImagingMode` | Options of `imaging_mode`. |
| {obj}`~pulserver.protocol.PreparationType` | Options of `preparation_type`. |
| {obj}`~pulserver.protocol.TriggerType` | Options of `trigger_type`: Pulseq trigger channel names. |
| {obj}`~pulserver.protocol.Excitation` | Options of `excitation`: the excitations pypulseqpp's sequences take. |

## Timing presets

A preset is represented by a negative value on the interpreter wire. The console displays it as a named option, such as the shortest echo time. Ordinary timing values on the wire use integer microseconds; sequence arguments use seconds.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.TEPreset` | Echo-time presets. |
| {obj}`~pulserver.protocol.TRPreset` | Repetition-time presets. |

## Prescription

The interpreter supplies the spatial prescription, including the field-of-view offset and orientation. These parameters are not bound to sequence design arguments. For their role in conversion and checking, see {doc}`../explanations/scanner-representation`. The wire format is documented in {doc}`../technical-reference/protocol-wire`.
