# `pics_wave`

Apply ``pics`` with support for wave-CAIPI reconstruction.

For wave-encoded volumes, estimate the wave encoding from the wave-free
calibration data and reconstruct using the corresponding point-spread
function. Cartesian units are reconstructed as in ``pics``. Return one
image per slice and loop position.

Paired with: [`gre3d`](../sequences/gre3d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/pics_wave.py
:language: python
```
:::

