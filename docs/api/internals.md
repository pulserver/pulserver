# Service internals

The objects the design calls, an interpreter and the reconstruction proxy use.
A plugin author needs none of them.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`host` | `pulserver.host` | Design calls, the design store, the wire blocks and the playout model |
| {doc}`ir` | `pulserver.ir` | Conversion of a design into the IR cache, its checks and playout |
| {doc}`validate` | `pulserver.validate` | Playout validation against a recording or the IR cache |
| {doc}`proxy` | `pulserver.proxy` | Reconstruction proxy, design lookup and MRD enrichment |

The C library an interpreter links is documented in its public headers,
[`src/c/include/pulseg/`](https://github.com/pulserver/pulserver/tree/main/src/c/include/pulseg),
starting from `pulseg.h`.

```{toctree}
:hidden:

host
ir
validate
proxy
```
