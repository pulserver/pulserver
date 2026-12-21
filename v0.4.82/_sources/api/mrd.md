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
| {obj}`~pulserver.mrd.has_acquisition_flag` | Test whether an acquisition has a specified flag. |
| {obj}`~pulserver.mrd.acquisition_label` | Return an acquisition encoding counter by MRD field name. |
| {obj}`~pulserver.mrd.AcquisitionBucket` | Acquisitions accumulated up to a reconstruction boundary and separated into imaging and calibration data according to Gadgetron's grouping conventions. |

## Header

| Object | Description |
| --- | --- |
| {obj}`~pulserver.mrd.EncodingSpace` | Buffer layout of one encoding space. |
| {obj}`~pulserver.mrd.user_parameter` | Return a header user parameter by name. |
| {obj}`~pulserver.mrd.diffusion_table` | Return the b-value and diffusion-encoding direction in the logical frame for each volume, as specified by the proxy. |
