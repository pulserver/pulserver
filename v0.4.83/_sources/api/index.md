# API reference

Find the programming interfaces by task. The {doc}`../examples/course` introduces the plugin interfaces through practical examples; the {doc}`../technical-reference/index` describes implementation details.

## Sequence design

| Task | Reference |
| --- | --- |
| Develop a sequence plugin | {doc}`design`: {class}`~pulserver.design.SequencePlugin`, {class}`~pulserver.design.Protocol` |
| Define console parameters | {class}`~pulserver.design.Float`, {class}`~pulserver.design.Int`, {class}`~pulserver.design.Choice`, {class}`~pulserver.design.Flag` |
| Find console parameter names and presets | {doc}`protocol`: {class}`~pulserver.protocol.UIParam`, {class}`~pulserver.protocol.UserKey`, {class}`~pulserver.protocol.ConfigKey` |
| Evaluate protocol changes and report timing and layouts | {doc}`design`: {class}`~pulserver.design.Evaluation`, {class}`~pulserver.design.RfLayout`, {class}`~pulserver.design.GradLayout`; {doc}`tools` |
| Check or inspect a sequence offline | {doc}`ir`: {func}`~pulserver.ir.check_limits`, {class}`~pulserver.ir.CheckLimits`, {func}`~pulserver.ir.convert`, {func}`~pulserver.ir.played_blocks` |

## Reconstruction

| Task | Reference |
| --- | --- |
| Develop a reconstruction plugin | {doc}`recon`: {class}`~pulserver.recon.ReconPlugin`, {class}`~pulserver.recon.ReconContext`, {class}`~pulserver.recon.ReconData`, {class}`~pulserver.recon.ReconResult` |
| Process individual readouts | {doc}`recon`: {class}`~pulserver.recon.Gadget`, prewhitening, coil compression and readout oversampling removal |
| Reuse calibration data across a scan or an exam | {doc}`recon`: {func}`~pulserver.recon.coil_maps`, {class}`~pulserver.recon.ExamCache` |
| Read MRD acquisition information and k-space layouts | {doc}`mrd`: acquisition flags, labels, encoding spaces and user parameters |

## Simulation

| Task | Reference |
| --- | --- |
| Run a plugin acquisition without a scanner | {doc}`virtual`: {class}`~pulserver.virtual.Console`, {class}`~pulserver.virtual.Phantom`, {class}`~pulserver.virtual.Coil` |
| Simulate readouts and physical effects | {doc}`virtual`: {func}`~pulserver.virtual.simulate`, {class}`~pulserver.virtual.Scan` and simulation models |

## Shipped plugins and integration interfaces

- {doc}`zoo` — the supplied sequence and reconstruction applications, including their parameters and the paired reconstructions.
- {doc}`internals` — service, interpreter and advanced offline integration interfaces.

```{toctree}
:hidden:

writing
simulation
internals
```
