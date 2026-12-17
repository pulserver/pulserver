# MRD data

Raw-data acquisitions and header metadata read by reconstruction plugins.

```{eval-rst}
.. currentmodule:: pulserver.mrd
```

Acquisition and header objects are provided by the `ismrmrd` package. The functions below read flags, counters and user parameters by their MRD names. For the conversion of Pulseq sequence metadata to MRD, see {doc}`../explanations/raw-data`. The {doc}`recon` reference describes the reconstruction buffers and plugin contract.

The Course lesson {doc}`MRD data received by the recon </generated/gallery/01-course/06_reconstruction_plugin>` illustrates the labels, headers and encoding spaces available to a plugin.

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
