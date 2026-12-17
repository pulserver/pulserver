# Reconstruction plugins

The programming interface for reconstruction of a series of MRD acquisitions.

```{eval-rst}
.. currentmodule:: pulserver.recon
```

A plugin file defines a {class}`ReconPlugin` subclass and a module-level `PLUGIN` instance. The same hooks process a live MRD stream, an ISMRMRD HDF5 file ({meth}`ReconPlugin.reconstruct_file`) or an assembled {class}`~pulserver.mrd.AcquisitionBucket` (by calling the plugin instance). The `recon()` hook receives a reconstruction unit as {class}`ReconData` and can return a {class}`ReconResult`. The runtime derives image geometry from the reconstruction unit; see {doc}`../explanations/reconstruction`.

The Course lessons {doc}`MRD data received by the recon </generated/gallery/01-course/06_reconstruction_plugin>`, {doc}`Recon plugin </generated/gallery/01-course/07_recon_plugin>` and {doc}`Per-readout processing with gadgets </generated/gallery/01-course/08_receive>` demonstrate the plugin interfaces.

## Plugin

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.ReconPlugin` | Base class for reconstruction plugins. |
| {obj}`~pulserver.recon.ReconContext` | Header, exam cache and configuration passed to every hook. |
| {obj}`~pulserver.recon.ReconData` | Imaging and calibration data, encoding counters and waveforms of a reconstruction unit. |
| {obj}`~pulserver.recon.ReconResult` | Image array the runtime packages as an MRD image or DICOM dataset, with the acquisition its geometry is taken from and the rescale of its DICOM pixels. |

## K-space buffering

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.ReconBuffer` | K-space and sampling information of one encoding space. |

The corresponding acquisition flags, encoding counters and encoding spaces are listed in {doc}`mrd`.

## Readout gadgets

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.Gadget` | Base class for per-acquisition processing before k-space buffering. |
| {obj}`~pulserver.recon.Prewhiten` | Prewhiten receiver channels using noise calibration. |
| {obj}`~pulserver.recon.CompressChannels` | Compress receiver channels as readouts arrive, using a basis estimated from calibration or leading imaging readouts. |
| {obj}`~pulserver.recon.ZeroFillAsymmetricEcho` | Zero-fill a partial echo to the full echo that is symmetric about its `center_sample`. |
| {obj}`~pulserver.recon.RemoveReadoutOversampling` | Crop a full echo to the readout field of view of the reconstruction. |

## Calibration

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.coil_maps` | Return the coil sensitivities of a unit from its calibration k-space, the stream or the exam. |
| {obj}`~pulserver.recon.CoilCompression` | Reduce the receive channels of a unit's k-space to virtual channels. |
| {obj}`~pulserver.recon.MissingCalibration` | No source holds coil sensitivities the unit can use. |

For the calibration model, see {doc}`../explanations/calibration-context` and {doc}`../technical-reference/calibration`.

## Scan context

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.ExamCache` | Thread-safe store of artifacts shared by the series of one exam. |
| {obj}`~pulserver.recon.ExamImage` | A map and its acquisition geometry, with methods to resample onto another grid. |

## Image correction

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.Corrections` | Image corrections used by shipped reconstructions: Fermi filtering, gradient nonlinearity and N4 receive field correction. |

## Plugin loading

| Object | Description |
| --- | --- |
| {obj}`~pulserver.recon.load_recon_plugin` | Import a plugin file and return its `PLUGIN` instance. |
