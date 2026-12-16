# `pics`

Coil maps by nonlinear inversion (``bart nlinv --phase-pole 6``), then a wavelet-regularised ``pics`` solve (``bart pics``), one image per slice and loop position.

Paired with: [`gre2d`](../sequences/gre2d.md), [`gre_multiecho2d`](../sequences/gre_multiecho2d.md), [`se2d`](../sequences/se2d.md), [`se3d`](../sequences/se3d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/pics.py
:language: python
```
:::

