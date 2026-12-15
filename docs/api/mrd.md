# MRD data API

Acquisitions, header entries and images as a reconstruction plugin reads them,
and the definitions and readouts a Pulseq sequence states.

```{eval-rst}
.. currentmodule:: pulserver.mrd
```

The acquisition and header objects are those of the `ismrmrd` package; the
functions here read flags, counters and user parameters from them by their MRD
names. {class}`ReadoutTable` and {class}`SequenceDefinitions` are read from the
sequence files of a design and are what the reconstruction proxy enriches a
stream from (see {doc}`../explanations/raw-data`).

## Acquisitions

| Object | Description |
| --- | --- |
| {obj}`~pulserver.mrd.AcquisitionFlag` | ISMRMRD acquisition flags as bit masks, combinable with `\|`. |
| {obj}`~pulserver.mrd.has_acquisition_flag` | Whether an acquisition carries a flag. |
| {obj}`~pulserver.mrd.acquisition_label` | One encoding counter of an acquisition, by MRD field name. |
| {obj}`~pulserver.mrd.AcquisitionBucket` | Acquisitions accumulated up to a boundary, split as Gadgetron splits them. |

## Header

| Object | Description |
| --- | --- |
| {obj}`~pulserver.mrd.EncodingSpace` | Buffer layout of one encoding space. |
| {obj}`~pulserver.mrd.user_parameter` | A header user parameter by name. |
| {obj}`~pulserver.mrd.diffusion_table` | The b-value and logical direction of each volume, as the proxy states them. |

## Images

| Object | Description |
| --- | --- |

## Sequence definitions and readouts

| Object | Description |
| --- | --- |
