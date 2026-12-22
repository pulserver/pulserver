# `pics_train`

Apply ``pics`` to acquisitions in which an echo train samples one image.

Merge the echo counter (``ECO``) within each reconstruction unit, returning
one image per slice and loop position.


:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/recon/pics_train.py
:language: python
```
:::

