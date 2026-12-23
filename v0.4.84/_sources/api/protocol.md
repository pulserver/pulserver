# Protocol keys

The names and preset values used when defining the protocol of a sequence plugin. Use the entry types described in {doc}`design` to bind scanner parameters to sequence function arguments.

```{eval-rst}
.. currentmodule:: pulserver.protocol
```

The Course lesson {doc}`Sequence plugin hooks </generated/gallery/01-course/02_three_hooks>` demonstrates the definition of a scanner protocol.

## Parameter names

Parameter keys are `StrEnum` members, with the equality and hashing behaviour of their string representations in the wire format. Pulserver retains the enum members internally and serializes them when formatting wire blocks.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.UIParam` | Console control keys, including access to the keys of the six explicit saturation bands, `exsat1` to `exsat6`. |
| {obj}`~pulserver.protocol.UserKey` | Custom numeric user-entry keys, `user0_value` to `user45_value`. |
| {obj}`~pulserver.protocol.ConfigKey` | Configuration keys communicated to the interpreter but not displayed as console controls. |

## Console options

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.SequenceType` | Sequence type choices (`sequence_type`). |
| {obj}`~pulserver.protocol.ImagingMode` | Imaging mode choices (`imaging_mode`). |
| {obj}`~pulserver.protocol.PreparationType` | Preparation type choices (`preparation_type`). |
| {obj}`~pulserver.protocol.TriggerType` | Trigger type choices (`trigger_type`), corresponding to Pulseq trigger channel names. |
| {obj}`~pulserver.protocol.Excitation` | Excitation choices (`excitation`) accepted by pypulseqpp sequence functions. |

## Timing presets

A preset is represented by a negative value on the interpreter wire. The console displays it as a named option, such as the shortest echo time. Ordinary timing values on the wire use integer microseconds; sequence arguments use seconds.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.TEPreset` | Echo-time presets. |
| {obj}`~pulserver.protocol.TRPreset` | Repetition-time presets. |

## Prescription

The interpreter supplies the spatial prescription, including the field-of-view offset and orientation. These parameters are not bound to sequence design arguments. For their role in conversion and checking, see {doc}`../explanations/scanner-representation`. The wire format is documented in {doc}`../technical-reference/protocol-wire`.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.ORIENTATIONS` | Axial, coronal and sagittal prescription rotations from logical to physical gradient axes. |
