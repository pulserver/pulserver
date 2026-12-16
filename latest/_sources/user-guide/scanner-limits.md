(scanner-limits)=
# Scanner limits

The design calls read the scanner's limits from a `[Limits]` block, one
`name: value` per line, in the file `--limits` names:

```text
[Limits]
max_grad: 40.0
grad_unit: mT/m
max_slew: 150.0
slew_unit: T/m/s
B0: 3.0
design_max_grad: 23.094
design_max_slew: 86.603
[Limits End]
```

Unprefixed lines are `pypulseqpp.Opts` arguments; `B0`, in T, is required.
The checks hold the design to them as sent, so include the RF and ADC dead
times, RF ringdown time and ADC sample divisor (left out, the dead times are
zero and the divisor four). `max_b1` is the transmit chain's peak B1, in µT or
`b1_unit`; left out, pulses are not limited. `max_grad` and `max_slew` are the
per-physical-axis coil limits.

## Design limits

| Limit | Meaning |
| --- | --- |
| `design_max_grad` | Gradient amplitude per logical axis, in `grad_unit`: the coil limit scaled by the share the rotation leaves each logical axis |
| `design_max_slew` | Slew rate per logical axis, in `slew_unit`, scaled the same way |
| `design_max_grad_any_rotation`, `design_max_slew_any_rotation` | The same for any rotation, used when `pmc_enable` is 1 and the sequence sets `EnablePmc` |
| `pmc_enable` | `1` when the scan follows the poses its reconstruction publishes |
| `design_rf_dead_time` | Least delay of an RF pulse in its block, in s |
| `design_rf_ringdown_time` | Least time from the end of an RF pulse to the end of its block, in s |
| `design_adc_dead_time` | Least delay of a readout in its block, and least time after it, in s |
| `design_max_b1` | Peak B1 pulses are designed to, in µT, below `max_b1`; pulses are lengthened to fit |
| `design_module_<role>_max_grad`, `design_module_<role>_max_b1` | Gradient amplitude and peak B1 (µT) for the modules of one role (class name or `role`) |
| `design_b1_by_role` | Floor of the peak-B1 search as a fraction of `max_b1`, splitting `design_max_b1` across roles; `0` or absent keeps it scan-wide |
| `plan_b1_roles` | `1` to plan the module roles afresh; otherwise the plugin variant's last plan is used |
| `design_period_<name>_us` | Length in µs asked for the `[Padding]` period `<name>`; read with `design_period` |

A design past `pns_limit` (or, following poses, past `max_slew` summed over
the axes) is designed again at a lower slew rate; one past a gradient
amplitude limit is refused ({ref}`slew-rate-search`). Each file records its
`DesignMaxSlew`, `DesignMaxGrad` and `DesignMaxB1`.

## Conversion options

| Option | Meaning |
| --- | --- |
| `ir_vendor` | `PULSEG_VENDOR_*` code of the cache; 0 is vendor-neutral |
| `ir_label_column_map` | Three Pulseq label state indices, space-separated, for the ADC label columns |
| `ir_cache_ext` | Cache file extension; `.pseg` by default |
| `ir_vendor_file` | Vendor file for grouping and storage ({func}`~pulserver.ir.read_vendor`); unreadable refuses the call |
| `ir_wave_max_samples` | Waveform memory per gradient axis, in samples |
| `ir_wave_raster_us` | Playout gradient raster, in µs; given with `ir_wave_max_samples` |
| `ir_wave_load_us_per_sample` | Load time per sample per axis, in µs; 0 (default) leaves loading unchecked |
| `ir_wave_headroom` | Fraction of the playout time loading may take; 0.5 by default |
| `ir_wave_slots` | Slots per segment position for streaming; 2 by default |

Without the `ir_wave_` options every waveform is held at once on the gradient
raster ({class}`~pulserver.ir.WaveBudget`). Streamed waves that cannot load in
time are refused, naming the TR at which they would; a *Minimum* TR is designed
again at that TR.

## Check limits

{doc}`../explanations/safety-checks` runs a check only when its limits are given. A scanner always sends its nerve model and forbidden
bands, its acoustic transfer function where it has one, and VOPs for pTx.

| Limit | Meaning |
| --- | --- |
| `pns_chronaxie`, `pns_rheobase`, `pns_alpha` | Chronaxie model: chronaxie in s, rheobase in T/m/s, `alpha` 1 by default; rheobase and alpha one value or three (x y z) |
| `pns_<axis>_<field>` | SAFE model, axes `x`, `y`, `z`, fields `a1`–`a3`, `tau1`–`tau3` in ms, `stim_limit` in T/m/s, `g_scale` |
| `pns_limit` | Largest PNS response as a fraction of threshold; 1 by default |
| `forbidden_band_<n>` | Physical axis (`x`, `y`, `z` or `all`), lowest and highest frequency in Hz, optionally the readout amplitude in mT/m above which it is locked; without one, held to 8 mT/m (`RESONANCE_FLOOR`) |
| `vop_file` | `.mat` or `.npz` of VOPs and head SAR matrices; its `safety_factor` scales local SAR, `global_safety_factor` (default 1) global SAR |
| `vop_head_limit`, `vop_local_limit` | Head and local SAR limits in W/kg in the current operating mode |
| `vop_drive_per_hz` | Channel drive per Hz of RF amplitude, one value or one per channel; equal when left out |
| `vop_default_shim` | Magnitude and phase (rad) per channel for a pulse without RF shim; equal weights of unit norm when left out |
| `vop_coil` | Transmit configuration; must match the VOP file's `transmit` |
| `acoustic_file` | HDF5 acoustic transfer function; peak and A-weighted levels held to IEC 60601-2-33 |
| `acoustic_interval_us` | Sampling interval of `acoustic_file`'s bins, in µs |
| `segment_gap_us`, `segment_tail_us`, `segment_min_wait_us`, `segment_raster_us` | Sequencer timing in µs ({class}`~pulserver.ir.SequencerTiming`): gap after each segment, play-past of an active segment, shortest wait, wait raster. `segment_gap_us` is given with any of them |
| `segment_quiet_margin_us`, `segment_rf_tail_us`, `segment_adc_tail_us`, `segment_trigger_tail_us` | Silence kept when a segment ends early (negative or absent: never); busy time after an RF pulse, a readout and a digital output (0 by default) |

Under sequencer timing a design plays the time its file states or is refused;
the manifest records `played_time_s`. Unreadable limits are refused. The
contents of the VOP, vendor and acoustic files are part of the design's
identity.

## See also

* {doc}`running`: the design calls that read the limits.
* {doc}`../explanations/safety-checks`: what each check holds a design to.
* {doc}`../developer-guide/internals/design-calls`: the slew-rate search and the design caches.
