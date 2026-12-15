# Calibration context

Coil sensitivities, the noise covariance and field maps usually come from a different series than the images, such as a fast calibration scan at the start of the exam. This page describes how pulserver stores what a calibration series produces under the exam, and when a later series may reuse it.

## Reuse conditions

A set of coil maps $S_c(\mathbf{r})$ holds only for data with the same receive channels, noise whitening, compression basis and grid. A stored set records these. A later unit uses, in order:

1. its own calibration readouts;
2. maps its series stored, where every field matches;
3. the exam's maps, where coils, whitening, frame of reference and table position match, resliced onto the unit's grid and projected onto its compression basis.

Otherwise {class}`~pulserver.recon.MissingCalibration` names each source and why it failed. Maps that differ in a field are refused naming it with both values.

The plugin states what to compute; pulserver decides what can be reused. Calibration that is computed per series, such as maps, density and eigenvalues of a slice, is computed once for all its repetitions.

```{figure} ../_static/context.svg
:figclass: only-light

Calibration from one series of an exam, resliced onto a later series' grid.
```

```{figure} ../_static/context-dark.svg
:figclass: only-dark

Calibration from one series of an exam, resliced onto a later series' grid.
```

## Exam cache

The series of one exam share an {class}`~pulserver.recon.ExamCache`, a directory the proxy keeps for the exam. A value one series stores is read by the next, and a closed proxy leaves the exam root for the proxies still running.

Worked example. A fast calibration series with 32 receive channels stores noise covariance and coil maps. A later imaging series has the same coils, the same whitening and the same frame of reference, with a table position that has not moved. It reads the maps, reslices them onto its own matrix and applies its compression basis, so it needs no calibration readouts. If the table had moved, the exam's maps would not match, and the series would raise {class}`~pulserver.recon.MissingCalibration` unless it carried its own.

```{note}
{func}`~pulserver.recon.coil_maps` returns the maps for a unit, {class}`~pulserver.recon.ExamCache` holds the exam's calibration and {class}`~pulserver.recon.MissingCalibration` reports what failed; {doc}`../api/recon` lists the objects. {doc}`../developer-guide/internals/calibration` states the matching rules.
```

```{tip}
{doc}`../generated/gallery/01-course/08_receive` takes maps from the calibration of an exam.
```
