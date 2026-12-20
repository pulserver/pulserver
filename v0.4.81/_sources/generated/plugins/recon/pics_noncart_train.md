# `pics_noncart_train`

Apply ``pics_noncart`` to acquisitions in which an echo train samples one image.

Merge the echo counter (``ECO``) within each reconstruction unit, returning
one image per slice and loop position.

Paired with: [`mprage_stack_of_spirals3d`](../sequences/mprage_stack_of_spirals3d.md), [`mprage_stack_of_stars3d`](../sequences/mprage_stack_of_stars3d.md).

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/pics_noncart_train.py
:language: python
```
:::

