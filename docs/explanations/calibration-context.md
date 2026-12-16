# Calibration context

```{admonition} TL;DR
:class: tldr

- Reconstruction plugins can share coil sensitivity maps, noise calibration and field maps between series of an exam.
- Coil sensitivity reuse depends on the receive channels, prewhitening, compression basis and acquisition geometry.
- Compatible maps from a separate calibration series can be resliced onto the imaging grid and projected onto its coil compression basis.
```

MRI reconstruction often requires quantities measured or estimated in a
separate calibration acquisition, such as the receiver noise covariance, coil
sensitivities, and $B_0$ and $B_1$ field maps. Sharing these quantities across
series avoids redundant calibration scans, provided the calibration remains
applicable to the imaging data.

## Exam cache

The reconstruction context distinguishes calibration retained within a single
series from calibration shared across an exam. A plugin can reuse within a
series quantities such as density compensation weights or the largest
eigenvalue of an encoding operator for reconstruction units with the same
calibration inputs. The {class}`~pulserver.recon.ExamCache` provides a separate
store for calibration explicitly published by a plugin for reuse in subsequent
series. Its directory can be shared by reconstruction proxies processing the
same exam; closing one proxy does not remove calibration still in use by
another.

## Reuse conditions

When a plugin requests coil sensitivity maps, pulserver uses the first of the
following applicable sources, in order:

1. Calibration k-space contained in the reconstruction unit, from which the maps
   are estimated and retained for the corresponding slice (and set, if applicable).
2. Maps already estimated in the same series for the corresponding slice and
   set, or for the slice alone, provided the receive channels, prewhitening,
   compression basis and geometry match.
3. Maps from a separate calibration series, retained in the exam cache.

For maps from the exam cache, the receive channels and their order,
prewhitening, frame of reference and table position must match the imaging
acquisition. If the imaging grid, position or orientation differs, the maps
are resliced using the two acquisition geometries. Reslicing requires known
geometry and an imaging grid fully contained within the calibration volume;
it does not perform image registration.

Maps estimated from uncompressed data can be projected onto the imaging unit's
coil compression basis. Maps estimated after compression require the same
basis in the imaging unit. These compatibility checks establish whether maps
can be reused according to the recorded acquisition and processing parameters;
they do not establish the accuracy of the calibration itself.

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

If no applicable source contains the required maps,
{class}`~pulserver.recon.MissingCalibration` reports the reason each source
could not be used. When maps are optional, the plugin can request a `None` result instead and
handle their absence explicitly.

```{note}
{func}`~pulserver.recon.coil_maps` implements coil sensitivity resolution. The
{doc}`calibration reference <../developer-guide/internals/calibration>` describes
the matching criteria, prewhitening and coil compression; the
{doc}`../api/recon` lists the reconstruction interfaces.
```

```{tip}
{doc}`../generated/gallery/01-course/08_receive` demonstrates calibration
sharing between series on the {doc}`virtual-scanner`.
```
