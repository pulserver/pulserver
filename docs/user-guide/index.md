# User guide

Installing pulserver, running its services and writing their plugins.
Concepts are in {doc}`../explanations/index`, interfaces in
{doc}`../api/index`.

| Page | Contents |
| --- | --- |
| {doc}`installation` | Platforms, installation and site packages |
| {doc}`running` | Design calls, design server, reconstruction proxy and server, playout validation |
| {doc}`scanner-limits` | The `[Limits]` block: gradient, RF, conversion and safety limits |
| {doc}`scanner-sequences` | Writing a sequence plugin: protocol entries, evaluation, layouts, options |
| {doc}`reconstruction-plugins` | Writing a reconstruction plugin; offline reconstruction |
| {doc}`virtual-scanner` | Phantom scans through a stored design, the proxy and a plugin |

pulserver's checks compute estimates; they do not establish scanner or patient
safety ({doc}`../explanations/safety-checks`).

```{toctree}
:hidden:

installation
running
scanner-limits
scanner-sequences
reconstruction-plugins
virtual-scanner
```
