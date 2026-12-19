# Sequence definitions

This page specifies the Pulseq `[DEFINITIONS]` entries that Pulserver and the
scanner interpreters read or write. Definition names use CamelCase, distinct from
the `snake_case` keys of limits blocks and interpreter configurations. Values
are numeric unless specified otherwise; vectors contain space-separated numbers.

## Design and checks

| Definition | Written by | Read by | Meaning |
| --- | --- | --- | --- |
| `NextSequence` | {meth}`~pulserver.design.SequencePlugin.design` | the checks, the conversion, the proxy | File name of the next subsequence in the execution order |
| `TotalDuration` | pypulseqpp | the conversion, the proxy | Duration of the sequence in s |
| `EnablePmc` | the sequence function | the design service, the checks, the conversion, the proxy | 1 for prospective motion correction using poses published by reconstruction; where enabled at the site, the sequence is designed and checked under rotation-independent limits |
| `EnableSarBurstMode` | the sequence function | the conversion, the interpreter | 1 to request the scanner's SAR burst limits; the interpreter reads this value before IR conversion |
| `StrictLimits` | the design service, for a strict plugin; or the sequence function | the design service | 1 to reject a design that violates a limit without attempting redesign at a lower slew rate |
| `DesignMaxSlew` | the design service | — | Design slew-rate limit per logical axis, in T/m/s, after any reduction for PNS or slew-rate violations |
| `DesignMaxGrad` | the design service | — | Design gradient-amplitude limit per logical axis, in mT/m, including the design margin |
| `DesignMaxB1` | the design service, where the pulses are limited | — | Peak B1 limit used for pulse design, in µT, including the design margin |
| `PrescanOnly` | the conversion, on the receive-gain calibration it generates from the chain | the conversion, the interpreter | 1 for a subsequence executed only during prescan |
| `NumGainCalibrationReadouts` | the sequence function, or the conversion on its calibration | the conversion | Number of readouts acquired by the receive-gain prescan from the first block, including whole repetitions. If unspecified, acquisition extends through the first repetition containing readouts. |

## Prescription and reconstruction

| Definition | Written by | Read by | Meaning |
| --- | --- | --- | --- |
| `Name` | the sequence function | the conversion | Name of the sequence, a string |
| `FOV` | the sequence function | the conversion, the proxy | Field of view `x y z` in m |
| `Matrix` | the sequence function | the conversion, the proxy | Encoded matrix `x y z` |
| `NavFOV`, `NavMatrix` | the sequence function | the conversion, the proxy | Field of view and matrix of the navigator readouts |
| `SlicePositions` | the sequence function | the proxy | Position of each slice the `SLC` label indexes, in m from the field-of-view centre |
| `TE` | the sequence function | the shipped evaluation, the proxy | Echo time in s, written to the MRD header; one per echo for a multi-echo sequence |
| `EffectiveEchoTime` | the sequence function | the shipped evaluation, the proxy | Contrast-equivalent echo time of a variable-refocusing train in s, shown in place of `TE` |
| `TR` | the sequence function | the shipped evaluation, the proxy | Repetition time in s, written to the MRD header |
| `TI` | the sequence function | the proxy | Inversion time in s, written to the MRD header |
| `EchoSpacing` | the sequence function | the shipped evaluation | Echo spacing in s |
| `SliceThickness` | the sequence function | the shipped evaluation | Slice thickness in m |
| `ReconParameters` | {func}`~pulserver.design.set_recon_parameters` | the proxy | Names of the definitions copied into the MRD header as user parameters, such as `QsmAnatomy` |

Additional definitions may supply reconstruction-specific metadata or record
sequence parameters, such as `TRPeriphery` and `EchoTrainLengthPeriphery` in a
dual-region fast spin echo. Pulserver's services do not interpret these
additional definitions.
