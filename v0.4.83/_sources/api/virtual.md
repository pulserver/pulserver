# Virtual scanner

Run and test acquisitions on digital phantoms using the production sequence design, conversion and reconstruction interfaces. The signal model is described in {doc}`../explanations/virtual-scanner`.

```{eval-rst}
.. currentmodule:: pulserver.virtual
```

Start with {doc}`First scan on the virtual scanner </generated/gallery/01-course/01_protocol_to_image>`. For operation from the command line and a browser console, see {doc}`../user-guide/virtual-scanner`.

## Console

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.Console` | Virtual scanner console for protocol editing, exam setup, acquisition and reconstruction. |

## Phantom

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.Phantom` | Digital phantom composed of ellipses, with receive sensitivities and a spatial pose. |
| {obj}`~pulserver.virtual.BrainWeb` | BrainWeb anatomical phantom with tissue relaxation and proton-density maps and susceptibility-induced off-resonance. |
| {obj}`~pulserver.virtual.Ellipse` | Elliptical tissue region with uniform MR properties. |
| {obj}`~pulserver.virtual.localizer` | Generate DICOM axial, coronal and sagittal localizers through a point directly from the phantom's proton-density ground truth, without sequence simulation. |

## Coils

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.Coil` | Transmit and receive coil models or field maps, including the default transmit shim and VOP data where supplied. |
| {obj}`~pulserver.virtual.COILS` | Available coil models indexed by `transmit/receive`: body transmit/receive coil, body transmit coil with 48-channel receive head array, and 8-channel parallel-transmit head coil with 32-channel receive head array. |

## Fourier engine

Positions are expressed in metres and k-space locations in 1/m, along the physical scanner axes. Chemical shifts are in ppm from water, and frequencies in Hz from the scanner's centre frequency.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.simulate` | Simulate the raw data of a prepared sequence on a digital phantom. |

## Scan clock and sound

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.Scan` | Simulate a virtual acquisition with a scan clock and optional gradient sound. |

## Reconstruction client

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.write_series` | Write a simulated series in MRD format. |
| {obj}`~pulserver.virtual.send_series` | Stream a simulated series to the reconstruction proxy and receive its output. |

## Physical effects

| Object | Description |
| --- | --- |
| {obj}`~pulserver.virtual.RigidMotion` | Rigid-body motion of the subject during a virtual acquisition. |
| {obj}`~pulserver.virtual.Girf` | Gradient impulse response function on each physical axis. |
| {obj}`~pulserver.virtual.ReceiveNoise` | Correlated complex Gaussian noise in the receiver channels. |
| {obj}`~pulserver.virtual.PhysiologicalField` | Time-varying off-resonance from physiological field fluctuations. |
