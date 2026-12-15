# Reconstruction units and calibration context

```{admonition} TL;DR
:class: tldr

- A recon plugin receives k-space sorted into units, one per image or group of images, closed by MRD flags.
- Its images carry the values it returned, with the geometry of the acquisition nearest the k-space centre.
- Coil maps are shared across an exam and resliced onto a later series' grid where coils, whitening and frame of reference match.
```

As in Gadgetron, gadgets act on each readout and a reconstruction runs when
its closing flag arrives. pulserver sorts the readouts into k-space and
carries calibration between the series of an exam. Lessons 7 and 8 of the
{doc}`Course <../examples/course>` write a plugin.

## Background

An MR reconstruction processes data in two ways. Some steps act on a readout as
it arrives: removing the readout oversampling, whitening the noise, compressing
the receiver channels. Others need k-space gathered: a Fourier transform, a
parallel-imaging solve, a coil-sensitivity estimate. Gadgetron expresses the
first kind as gadgets in a chain and the second as a step triggered when a flag
such as the last readout of a slice arrives. A pulserver recon plugin has the
same two parts: **gadgets** that act on each readout, and a `recon` function
that receives a **unit**, the k-space collected up to the trigger.

Calibration complicates this. Coil sensitivities, the noise covariance and
field maps usually come from a different series than the images, such as a
fast calibration scan at the start of the exam. pulserver stores what a
calibration series produces under the exam, and a later series finds it
there, resliced onto its own grid, if the coils, whitening and geometry
match. The plugin states what to compute; pulserver decides what can be reused.

## Capabilities

:::{container} capabilities

- **Runs the plugin's gadgets on each readout before buffering.**

  Code: {class}`~pulserver.recon.Gadget`. Tests: *gadgets run before a readout is buffered* (`test_units.py`); *the completed echo is symmetric about the sample at its echo* (`test_gadgets.py`).
- **Groups readouts into units by branch, encoding space and image counters.**

  Code: {class}`~pulserver.recon.ReconPlugin`. Tests: *an image counter separates units unless it is an axis of the unit*; *interleaved slices each close at their own flag with their own readouts* (`test_units.py`).
- **Closes a unit when its flag has arrived at every position along its axes.**

  Code: `triggers` of {class}`~pulserver.recon.ReconPlugin`. Test: *a unit waits for its flag at every position along its axes* (`test_units.py`).
- **Places each readout in k-space by its counters, calibration readouts in `ref`.**

  Code: {class}`~pulserver.recon.ReconBuffer`. Tests: *each acquisition lands where its own counters say*; *a partial fourier scan keeps its lines where the centre puts them* (`test_buffers.py`).
- **Holds only the open units, not the series.**

  Code: {class}`~pulserver.recon.ReconData`. Test: *the bytes held stay those of one frame over a hundred frames* (`test_units.py`).
- **Reconstructs closed units in a worker thread while readouts arrive, outputs in closing order.**

  Code: `recon_in_worker` of {class}`~pulserver.recon.ReconPlugin`. Tests: *units reconstructed in a worker give the outputs of the stream in its order*; *an exception raised by a unit in the worker reaches the stream* (`test_units.py`).
- **Takes image geometry from the readout nearest the k-space centre.**

  Code: {class}`~pulserver.recon.ReconResult`. Tests: *the position and physiology are those of the acquisition nearest the k space centre*; *the ratios between the images of a series survive to the mrd images and the dicom pixels* (`test_images.py`).
- **Prewhitens on arrival, from the series' noise readouts or the exam's noise covariance.**

  Code: {class}`~pulserver.recon.Prewhiten`. Test: *noise readouts whiten the imaging readouts* (`test_prewhiten.py`).
- **Compresses coils on arrival (one basis per stream) or on closing (one basis per slice).**

  Code: {class}`~pulserver.recon.CompressChannels`, {class}`~pulserver.recon.CoilCompression`. Tests: *virtual channels are uncorrelated and carry the leading eigenvalues*; *compressed data and maps reconstruct the uncompressed image* (`test_coil_compression.py`).
- **Takes coil maps from the unit, the stream or the exam, resliced onto the unit's grid.**

  Code: {func}`~pulserver.recon.coil_maps`, `CoilSensitivities`. Tests: *a later unit without calibration readouts is given the maps of its slice*; *maps that differ in a field are refused naming it with both values* (`test_calibration.py`).
- **Shares an exam cache across the series of one exam.**

  Code: {class}`~pulserver.recon.ExamCache`. Test: *a value one cache stores is read by the next on its directory* (`test_app.py`).
- **Ships a `pics` plugin with prewhitening, coil compression, partial Fourier and asymmetric echo.**

  Code: `src/pulserver/_zoo/recon/pics.py`. Tests: *every other phase encode and the centre reconstruct to the image of all lines*; *a partial fourier image is closer to the full one than the solve of its lines alone* (`test_pics.py`).
- **Corrects every shipped reconstruction: Fermi filter, gradient nonlinearity, N4 receive field.**

  Code: {class}`~pulserver.recon.Corrections`, `fermi_filtered`, `gradient_unwarped`, `IntensityCorrection`. Tests: *each correction is made unless the header turns it off*; *the corrections run in order fermi then unwarp then n4 and each says so* (`test_pics.py`).
- **Computes per-series calibration once.**

  Code: {meth}`~pulserver.recon.ReconContext.memoized`. Tests: *a value is computed once for its key and reused after* (`test_memo.py`); *the maps density and eigenvalue of a slice are computed once for all its repetitions* (`test_pics_noncart.py`).
- **Reconstructs a non-Cartesian stack as one volume.**

  Code: `PicsNoncartRecon` in `src/pulserver/recon/handlers/pics_noncart.py`. Tests: *a stack of segments is one solve its partitions the kz encodes of its shots*; *the image of a stack of blades is the object it samples partition by partition* (`test_pics_noncart.py`).
- **Keeps data on the host; the encoding runs on the GPU.**

  Code: `pics_image` in `src/pulserver/recon/handlers/pics.py`. Test: *the solve on host k space is bartorchs pics with the image on the host* (`test_pics.py`).
- **Runs a plugin offline on a kept series, unchanged.**

  Code: `python -m pulserver.recon`. Test: *plugin runs unchanged offline* (`test_app.py`).

:::

## Division of responsibility

- **bartorch** computes the whitening, compression basis, coil maps, reconstruction, Fermi window, gradient nonlinearity correction and N4 field.
- **The plugin** chooses the gadgets, axes, triggers and reconstruction.

## Method

```{figure} ../_static/context.svg
:figclass: only-light

Calibration from one series of an exam, resliced onto a later series' grid.
```

```{figure} ../_static/context-dark.svg
:figclass: only-dark

Calibration from one series of an exam, resliced onto a later series' grid.
```

### Units

A unit is the readouts of one branch (such as `imaging` or `navigator`) and
encoding space sharing slice, contrast, phase, repetition, set and average
counters. Counters named in `axes`, such as echoes, become k-space axes.
Calibration readouts go to `ref`, calibration-and-imaging to both, phase
correction to neither, as in Gadgetron. A unit still open at the end of the
stream is reconstructed then.

### Images

An image takes the position, orientation and time stamps of the readout
nearest the k-space centre. Values are written as returned, so intensity
ratios within a series are preserved.

### Calibration context

Coil maps hold only for data with the same channels, whitening, compression
and grid, which a stored set records. A unit uses, in order: its own
calibration readouts; maps its series stored, where every field matches; the
exam's maps, where coils, whitening, frame of reference and table position
match, resliced and projected onto its basis. Otherwise
{class}`~pulserver.recon.MissingCalibration` names each source and why it
failed ({doc}`../developer-guide/internals/calibration`).

## Examples

- {doc}`../generated/gallery/01-course/07_recon_plugin`: a plugin over the units of `gre2d`.
- {doc}`../user-guide/reconstruction-plugins`: writing a plugin, with prewhitening, compression and maps.
- {doc}`../api/recon`: the plugin interface.
