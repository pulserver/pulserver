# `qsm`

Reconstruct multi-echo 3D gradient-echo data with fast-qsm.

Return separate series for RSS, T2* and QSM, for SWI outside phantoms, and
for DECOMPOSE in brain imaging. The individual echoes are not returned.

Coil sensitivities are estimated from the first echo and reused for all
subsequent echoes. Using the same sensitivity maps preserves echo-to-echo
phase evolution: estimating maps independently at each echo would absorb
part of its phase. Reuse also avoids estimating maps from low-SNR late
echoes and eliminates one NLINV calculation per subsequent echo.

Paired with: [`gre_multiecho3d`](../sequences/gre_multiecho3d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/qsm.py
:language: python
```
:::

