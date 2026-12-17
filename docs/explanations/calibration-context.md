# Calibration context

```{admonition} TL;DR
:class: tldr

- Calibration data can be shared between reconstruction units and between series of the same exam.
- Reusing coil sensitivity maps requires compatible receive channels, prewhitening, coil compression and acquisition geometry.
- Maps acquired in a separate calibration series can be resliced onto the imaging grid.
```

MRI reconstruction often requires quantities measured or estimated in separate
calibration acquisitions, such as receiver noise covariance, coil sensitivity
maps, and $B_0$ and $B_1$ field maps. Sharing these quantities across series
avoids redundant calibration acquisitions.

## Sharing calibration data

The {class}`~pulserver.recon.ReconContext` passed to each reconstruction
plugin hook provides access to both series-specific and exam-wide calibration
data.

Within a series, a plugin may reuse quantities such as coil sensitivity maps
and density compensation weights across multiple reconstruction units.

Between series, plugins can share coil sensitivity maps and $B_0$ and $B_1$
field maps through dedicated attributes of the reconstruction context.
Additional quantities can be stored in the {class}`~pulserver.recon.ExamCache`.

## Reusing coil sensitivity maps

Consider a low-resolution calibration acquisition used to estimate coil
sensitivity maps for the reconstruction of subsequent high-resolution imaging
series. The imaging series need not have the same resolution, position or
orientation as the calibration acquisition.

The {func}`~pulserver.recon.coil_maps` function obtains sensitivity maps from
three sources, in order of preference:

1. **Calibration within the current unit.** Maps are estimated from its
   calibration readouts, for example from an autocalibration region embedded
   in the imaging k-space of a self-calibrated acquisition.
2. **Calibration within the same series.** Compatible maps estimated from a
   previous reconstruction unit are reused, for example from a dedicated
   calibration acquisition integrated into the sequence or from an earlier
   echo of the same acquisition.
3. **Calibration from a separate series.** Compatible maps stored in the exam
   cache are reused.

Maps from a separate series can be resliced onto the imaging grid using the
known acquisition geometries, provided that the calibration volume covers the
imaging field of view and that the frame of reference and table position match.

```{figure} ../_static/context.svg
:figclass: only-light

Coil sensitivity maps estimated during a calibration series are resliced onto
an imaging series with a compatible geometry.
```

```{figure} ../_static/context-dark.svg
:figclass: only-dark

Coil sensitivity maps estimated during a calibration series are resliced onto
an imaging series with a compatible geometry.
```

The maps must also describe the same receive channels, in the same order and
with the same prewhitening transformation. Uncompressed maps can be projected
onto the coil compression basis of the imaging data, whereas previously
compressed maps require a matching basis.

If no compatible calibration is available, {func}`~pulserver.recon.coil_maps`
raises a {class}`~pulserver.recon.MissingCalibration` exception or, when
calibration is explicitly requested as optional, returns `None`.

**API reference:** {class}`~pulserver.recon.ReconContext`,
{class}`~pulserver.recon.ExamCache`, {func}`~pulserver.recon.coil_maps`.

**Further reading:** The {doc}`calibration technical reference <../developer-guide/internals/calibration>`
describes the compatibility criteria. The
{doc}`receiver calibration lesson <../generated/gallery/01-course/08_receive>`
in the course demonstrates sharing calibration data between series.
