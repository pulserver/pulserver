# Calibration context

Coil sensitivities, the noise covariance and field maps usually come from a different series than the images, such as a fast calibration scan at the start of the exam. In the example exam, the calibration scan runs first; pulserver stores what it produces under the exam, and the gradient echo reuses it where the two series match.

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

Worked example. The calibration scan stores the noise covariance and coil maps of the receive array. The gradient echo has the same coils, the same whitening and the same frame of reference, and the table has not moved. Its units read the maps, reslice them onto the 64 x 64 matrix of each oblique slice and project them onto their compression basis, so the gradient echo needs no calibration readouts. Had the table moved, the exam's maps would not match, and the series would raise {class}`~pulserver.recon.MissingCalibration` unless it carried its own.

Every step so far needs a scanner to produce the readouts, and scanner time is the scarcest resource in testing a plugin ({doc}`virtual-scanner`).

```{note}
{func}`~pulserver.recon.coil_maps` returns the maps for a unit, {class}`~pulserver.recon.ExamCache` holds the exam's calibration and {class}`~pulserver.recon.MissingCalibration` reports what failed; {doc}`../api/recon` lists the objects. {doc}`../developer-guide/internals/calibration` states the matching rules.
```

```{tip}
{doc}`../generated/gallery/01-course/08_receive` takes maps from the calibration of an exam.
```
