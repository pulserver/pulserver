# IR conversion

Check the generated Pulseq sequence against scanner limits, convert its sequence chain to the scanner's IR cache, and inspect the resulting segmentation and waveforms.

```{eval-rst}
.. currentmodule:: pulserver.ir
```

The Course lesson {doc}`Safety checks and PulSeg representation </generated/gallery/01-course/04_scanner_representation>` demonstrates these tasks. The design constraints are described in {doc}`../explanations/safety-checks`, the representation in {doc}`../explanations/scanner-representation` and the cache format in {doc}`../technical-reference/ir-cache`.

## Checking a design

| Object | Description |
| --- | --- |
| {obj}`~pulserver.ir.check_limits` | Check a sequence chain against timing, gradient, PNS, mechanical resonance and acoustic limits. |
| {obj}`~pulserver.ir.CheckLimits` | Scanner-specific limits and models used for sequence verification, including VOP data for SAR ratios. |

## Conversion

| Object | Description |
| --- | --- |
| {obj}`~pulserver.ir.convert` | Convert a Pulseq sequence chain into its IR cache. |
| {obj}`~pulserver.ir.chain_files` | Return the files in a Pulseq sequence chain in execution order. |

## Inspecting the representation

| Object | Description |
| --- | --- |
| {obj}`~pulserver.ir.segmentation` | Return subsequence, virtual-segment, readout, label and RF spectral information from a Pulseq sequence chain or its IR cache. |
| {obj}`~pulserver.ir.played_blocks` | Iterate through the resolved blocks of an IR cache, optionally including gradient waveforms. |
