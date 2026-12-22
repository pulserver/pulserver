(scanner-limits)=
# Scanner limits

Specify the scanner limits in the file passed to `--limits`. The file
contains a `[Limits]` block with one `name: value` entry per line:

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

Unprefixed entries are arguments to `pypulseqpp.Opts`. The magnetic field
strength `B0`, in T, is required. The checks use the scanner limits as
specified. Include the RF and ADC dead times, RF ringdown time and ADC sample
divisor: if omitted, the dead times and ringdown time default to zero and
the ADC sample divisor to four.

`max_b1` specifies the transmit chain's peak B1 limit, in µT by default or
the unit specified by `b1_unit`. If omitted, no peak B1 limit is imposed by
this parameter. `max_grad` and `max_slew` specify the gradient coil limits
per physical axis.

## Design limits

| Limit | Meaning |
| --- | --- |
| `design_max_grad` | Gradient amplitude limit per logical axis, in `grad_unit`, derived from the physical-axis coil limits for the prescribed rotation |
| `design_max_slew` | Slew-rate limit per logical axis, in `slew_unit`, derived using the same rotation |
| `design_max_grad_any_rotation`, `design_max_slew_any_rotation` | Rotation-independent gradient amplitude and slew-rate limits per logical axis, used when `pmc_enable` is 1 and the sequence sets `EnablePmc` |
| `pmc_enable` | `1` if prospective motion correction applies the poses reported by reconstruction during the scan |
| `design_rf_dead_time` | Minimum delay of an RF pulse relative to the beginning of its block, in s |
| `design_rf_ringdown_time` | Minimum interval from the end of an RF pulse to the end of its block, in s |
| `design_adc_dead_time` | Minimum delay before, and minimum interval after, a readout within its block, in s |
| `design_max_b1` | Peak B1 limit for sequence design, in µT, capped by `max_b1`; pulses that exceed it are lengthened |
| `design_module_<role>_max_grad`, `design_module_<role>_max_b1` | Gradient amplitude (in `grad_unit`) and peak B1 (in µT) limits for modules of a specified role (class name or `role`) |
| `design_b1_by_role` | Lower bound of the peak-B1 search as a fraction of `max_b1`, with `design_max_b1` distributed across module roles; `0` or omission applies a single scan-wide limit |
| `plan_b1_roles` | `1` to recompute the module role allocation; otherwise reuse the plugin variant's last allocation |
| `design_period_<name>_us` | Requested duration in µs of the named `[Padding]` period; accessed with `design_period` |

If a design exceeds `pns_limit` or, during prospective motion correction,
the combined slew rate across the three axes exceeds `max_slew`, the design
call attempts to regenerate the sequence at a lower slew rate. A gradient amplitude limit
violation results in rejection ({ref}`slew-rate-search`). Each sequence file
records its design limits in `DesignMaxSlew`, `DesignMaxGrad` and
`DesignMaxB1`.

## Conversion options

| Option | Meaning |
| --- | --- |
| `ir_vendor` | `PULSEG_VENDOR_*` code of the cache; 0 is vendor-neutral |
| `ir_label_column_map` | Three space-separated Pulseq label-state indices for the ADC label columns |
| `ir_cache_ext` | Cache file extension; `.pseg` by default |
| `ir_vendor_file` | Vendor file specifying grouping and storage ({func}`~pulserver.ir.read_vendor`); the call fails if the file cannot be read |
| `ir_wave_max_samples` | Waveform memory per gradient axis, in samples |
| `ir_wave_raster_us` | Playout gradient raster, in µs; required with `ir_wave_max_samples` |
| `ir_wave_load_us_per_sample` | Loading time per sample per axis, in µs; a value of 0 (default) disables the loading-time check |
| `ir_wave_headroom` | Maximum fraction of playout time available for loading; 0.5 by default |
| `ir_wave_slots` | Slots per segment position for streaming; 2 by default |

Without the `ir_wave_` options, conversion assumes that all waveforms
sampled on the gradient raster can reside in memory simultaneously
({class}`~pulserver.ir.WaveBudget`). If streamed waveforms cannot be loaded
within the available time, the call reports the required TR and rejects the
conversion. A design requesting *Minimum* TR is regenerated at the required
TR.

## Check limits

The additional checks described in {doc}`../explanations/safety-checks`
require the corresponding limits. A scanner always supplies its peripheral nerve
stimulation model and forbidden mechanical-resonance bands, its acoustic
transfer function if available, and VOPs for parallel transmission.

| Limit | Meaning |
| --- | --- |
| `pns_chronaxie`, `pns_rheobase`, `pns_alpha` | Chronaxie model: chronaxie in s, rheobase in T/m/s and `alpha` (default 1). Specify a single rheobase and alpha for all axes, or three values (x y z) for each |
| `pns_<axis>_<field>` | SAFE model, axes `x`, `y`, `z`, fields `a1`–`a3`, `tau1`–`tau3` in ms, `stim_limit` in T/m/s, `g_scale` |
| `pns_limit` | Maximum permitted PNS response as a fraction of the nerve model's threshold; 1 by default |
| `forbidden_band_<n>` | Physical axis (`x`, `y`, `z` or `all`), lower and upper frequency in Hz, and optional gradient amplitude threshold in mT/m above which the frequency band is prohibited; defaults to 8 mT/m (`RESONANCE_FLOOR`) |
| `vop_file` | `.mat` or `.npz` file of VOPs and head SAR matrices; its `safety_factor` scales local SAR and its `global_safety_factor` (default 1) scales global SAR |
| `vop_head_limit`, `vop_local_limit` | Head and local SAR limits in W/kg in the current operating mode |
| `vop_drive_per_hz` | Relative channel drive per Hz of RF amplitude, specified as one value or one per channel; equal across channels by default |
| `vop_default_shim` | Magnitude and phase (rad) of each channel's weight for a pulse without a specified RF shim; equal weights of unit norm by default |
| `vop_coil` | Transmit configuration; must match the VOP file's `transmit` |
| `acoustic_file` | HDF5 file containing the acoustic transfer function; peak and A-weighted levels are checked against IEC 60601-2-33 limits |
| `acoustic_interval_us` | Sampling interval of `acoustic_file`'s bins, in µs |
| `segment_gap_us`, `segment_tail_us`, `segment_min_wait_us`, `segment_raster_us` | Sequencer timing in µs ({class}`~pulserver.ir.SequencerTiming`): gap after each segment, additional duration of an active (non-delay) segment after its last block, minimum wait and wait raster. `segment_gap_us` is required with any of these parameters |
| `segment_quiet_margin_us`, `segment_rf_tail_us`, `segment_adc_tail_us`, `segment_trigger_tail_us` | Minimum quiet interval when terminating a segment early (negative or omitted: no early termination); additional busy times after an RF pulse, a readout and a digital output (all 0 by default) |

When sequencer timing constraints are specified, conversion either
preserves the specified sequence timing or fails. The design manifest records
the actual playout duration in `played_time_s`. A call fails if a required
limits file cannot be read. The contents of the VOP, vendor and acoustic
files are included in the design's identity.

## See also

* {doc}`running`: the design calls that read the limits.
* {doc}`../explanations/safety-checks`: the conditions evaluated by the checks.
* {doc}`../technical-reference/design-calls`: the slew-rate search and the design caches.
