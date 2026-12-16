# `pics_noncart`

Coil maps by nonlinear inversion (``bart nlinv --phase-pole 6 -t``), then a wavelet-regularised non-Cartesian ``pics`` solve (``bart pics -t``), one image per slice and loop position.

Paired with: [`gre_radial2d`](../sequences/gre_radial2d.md), [`gre_spiral2d`](../sequences/gre_spiral2d.md), [`gre_stack_of_spirals3d`](../sequences/gre_stack_of_spirals3d.md), [`gre_stack_of_stars3d`](../sequences/gre_stack_of_stars3d.md), [`se_radial2d`](../sequences/se_radial2d.md), [`se_spiral2d`](../sequences/se_spiral2d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/pics_noncart.py
:language: python
```
:::

