# Service internals

Interfaces for service and interpreter integration. The sequence checking and
conversion tools described in {doc}`ir` are also useful during plugin development.
For service operation, see {doc}`../user-guide/running`; for the implementation
specifications, see {doc}`../technical-reference/index`.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`host` | `pulserver.host` | Design calls, the design store, the wire blocks and the playout model |
| {doc}`ir` | `pulserver.ir` | Conversion of a design into the IR cache, its checks and playout |
| {doc}`validate` | `pulserver.validate` | Playout validation against a recording or the IR cache |
| {doc}`proxy` | `pulserver.proxy` | Reconstruction proxy, design lookup and MRD enrichment |

The interpreter-side C library API is documented in its public headers,
[`src/c/include/pulseg/`](https://github.com/pulserver/pulserver/tree/main/src/c/include/pulseg),
starting from `pulseg.h`.

```{toctree}
:hidden:

host
ir
validate
proxy
```
