# `pics_noncart`

Reconstruct non-Cartesian data with wavelet-regularized PICS.

Estimate coil sensitivities by nonlinear inversion and reconstruct with
bartorch (corresponding BART commands: ``bart nlinv --phase-pole 6 -t`` and ``bart pics -t``).
Return one image per slice and loop position.

Paired with: [`gre_radial2d`](../sequences/gre_radial2d.md), [`gre_spiral2d`](../sequences/gre_spiral2d.md), [`gre_stack_of_spirals3d`](../sequences/gre_stack_of_spirals3d.md), [`gre_stack_of_stars3d`](../sequences/gre_stack_of_stars3d.md), [`se_radial2d`](../sequences/se_radial2d.md), [`se_spiral2d`](../sequences/se_spiral2d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/pics_noncart.py
:language: python
```
:::

