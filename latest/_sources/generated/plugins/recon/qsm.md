# `qsm`

Multi-echo 3D gradient echo with fast-qsm: RSS, T2* and QSM, SWI outside a phantom and DECOMPOSE for the brain, each its own series; the echoes are not sent.

Every echo after the first takes the coil sensitivities the first echo
estimated rather than estimating its own from its calibration readouts: one
set of maps keeps the echo-to-echo phase evolution intact (maps estimated per
echo absorb part of each echo's phase), avoids fitting maps to the low-SNR
late echoes, and saves one NLINV per echo.

Paired with: [`gre_multiecho3d`](../sequences/gre_multiecho3d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/qsm.py
:language: python
```
:::

