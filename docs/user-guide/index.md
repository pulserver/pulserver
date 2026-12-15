# User guide

Installing pulserver, running its services and writing the plugins they load.
The concepts behind them are in {doc}`../explanations/index`, the interfaces,
units and defaults in {doc}`../api/index`, and the wire formats in
{doc}`../developer-guide/internals/index`.

| Page | Contents |
| --- | --- |
| {doc}`installation` | Platforms, installation, site packages and reporting problems |
| {doc}`running` | Design calls, design server, reconstruction proxy and server, playout validation |
| {doc}`scanner-sequences` | Writing a sequence plugin: protocol entries, evaluation, layouts, options |
| {doc}`reconstruction-plugins` | Writing a reconstruction plugin; offline reconstruction |
| {doc}`virtual-scanner` | Phantom scans through a stored design, the proxy and a plugin |

pulserver's checks compute estimates and do not establish scanner or patient
safety ({doc}`../explanations/safety-checks`).

```{toctree}
:hidden:

installation
running
scanner-sequences
reconstruction-plugins
virtual-scanner
```
