/**
 * @file pulseg_getters.c
 * @brief Read-only accessors over a loaded collection.
 *
 * Every getter here is a projection of the internal descriptor tables onto
 * the public value types (pulseg_segment_info, pulseg_block_info, the
 * waveform accessors, ...), so consumers never see pulseg_internal.h.
 *
 * All of them take (seg_idx, blk_idx) in COLLECTION coordinates -- segment
 * indices are global across chained subsequences -- and go through
 * resolve_segment() / resolve_block(), which map those onto the owning
 * descriptor plus subsequence-local indices. A getter that bypasses those
 * two helpers is a bug.
 */

#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "pulseg_internal.h"
#include "pulseg.h"

/* ================================================================== */
/*  Resolve helpers                                                   */
/* ================================================================== */

static int resolve_segment(
    const pulseg_collection *coll,
    const pulseg_sequence_descriptor **out_desc,
    int *out_local_seg,
    int seg_idx)
{
    int i, num_segs, global_idx;

    if (!coll || seg_idx < 0 || seg_idx >= coll->total_unique_segments)
        return 0;

    /* Deduplicated global segment space: resolve through the representative
     * (subseq, local) map built by pulseg__build_segment_remap(). */
    if (coll->seg_repr_subseq && coll->seg_repr_local)
    {
        int s = coll->seg_repr_subseq[seg_idx];
        int l = coll->seg_repr_local[seg_idx];
        if (s < 0 || s >= coll->num_subsequences)
            return 0;
        if (out_desc)
            *out_desc = &coll->descriptors[s];
        if (out_local_seg)
            *out_local_seg = l;
        return 1;
    }

    /* Fallback (remap not built): contiguous per-subsequence offset walk. */
    global_idx = 0;
    for (i = 0; i < coll->num_subsequences; ++i)
    {
        num_segs = coll->descriptors[i].num_unique_segments;
        if (seg_idx < global_idx + num_segs)
        {
            if (out_desc)
                *out_desc = &coll->descriptors[i];
            if (out_local_seg)
                *out_local_seg = seg_idx - global_idx;
            return 1;
        }
        global_idx += num_segs;
    }
    return 0;
}

static int resolve_block(
    const pulseg_collection *coll,
    const pulseg_sequence_descriptor **out_desc,
    const pulseg_virtual_segment **out_seg,
    int *out_local_blk,
    int seg_idx,
    int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;
    const pulseg_virtual_segment *seg;

    desc = NULL;
    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return 0;

    seg = &desc->segment_definitions[local_seg];
    if (blk_idx < 0 || blk_idx >= seg->num_blocks)
        return 0;

    if (out_desc)
        *out_desc = desc;
    if (out_seg)
        *out_seg = seg;
    if (out_local_blk)
        *out_local_blk = blk_idx;
    return 1;
}

/* The per-(segment, block-position) record frozen at parse time from the
 * segment's representative (max-energy) scan instance -- see
 * src/cpp/ir/structure.cpp step 11e.  NULL when the descriptor predates the record
 * (no representative resolvable); callers then use the same fallbacks the
 * pre-computation resolution used when no instance was found. */
static const pulseg_block_initial_state *resolve_initial_state(
    const pulseg_sequence_descriptor *desc,
    const pulseg_virtual_segment *seg,
    int local_blk)
{
    if (!desc || !seg || !seg->initial_states)
        return NULL;
    if (local_blk < 0 || local_blk >= seg->num_blocks)
        return NULL;

    return &seg->initial_states[local_blk];
}

static int resolve_grad_def_via_max_energy_instance(
    const pulseg_sequence_descriptor *desc,
    const pulseg_virtual_segment *seg,
    int local_blk,
    int axis)
{
    const pulseg_block_initial_state *st;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return -1;

    return st->grad_def_id[axis];
}

/* ================================================================== */
/*  Subsequence accessors (internal helpers for batch getters)         */
/* ================================================================== */

static int get_num_subsequences(const pulseg_collection *coll)
{
    if (!coll)
        return 0;
    return coll->num_subsequences;
}

static float get_tr_duration_us(const pulseg_collection *coll, int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_tr_descriptor *tr;

    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0.0f;

    desc = &coll->descriptors[subseq_idx];
    tr = &desc->tr_descriptor;
    return tr->tr_duration_us;
}

static int get_num_trs(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].tr_descriptor.num_trs;
}

static int get_tr_size(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].tr_descriptor.tr_size;
}

static int get_num_unique_adcs(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].num_unique_adcs;
}

static int is_pmc_enabled(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].enable_pmc;
}

/* Whether the scan asks to be costed under the scanner's SAR burst limits.
 * Declared by the head file of a chain; a scanner grants or refuses it. */
static int is_sar_burst_requested(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].enable_sar_burst_mode;
}

static int get_subseq_segment_offset(const pulseg_collection *coll, int subseq_idx)
{
    int i, offset = 0;
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    for (i = 0; i < subseq_idx; ++i)
        offset += coll->descriptors[i].num_unique_segments;
    return offset;
}

static float get_total_duration_us(const pulseg_collection *coll)
{
    if (!coll)
        return 0.0f;
    return coll->total_duration_us;
}

static int segment_def_is_pure_delay(const pulseg_sequence_descriptor *desc, int local_seg)
{
    const pulseg_virtual_segment *seg = &desc->segment_definitions[local_seg];
    const pulseg_base_block *bdef;

    if (seg->num_blocks == 1)
    {
        bdef = &desc->base_blocks[seg->unique_block_indices[0]];
        if (bdef->rf_id == -1 && bdef->gx_id == -1 && bdef->gy_id == -1 && bdef->gz_id == -1 &&
            bdef->adc_id == -1 && !seg->has_digitalout[0])
            return 1;
    }
    return 0;
}

/* Whether stream position pos is the first block of a segment instance.
 * A new instance begins when the seg_id changes, or when enough blocks have
 * elapsed to complete one full instance of the segment (counted from the
 * start of the same-seg_id run). */
static int exec_starts_instance(const pulseg_sequence_descriptor *desc, int pos)
{
    const int seg_id = pulseg__exec_seg_id(desc, pos);

    if (pos == 0 || seg_id != pulseg__exec_seg_id(desc, pos - 1))
        return 1;
    if (seg_id >= 0 && seg_id < desc->num_unique_segments)
    {
        int nb = desc->segment_definitions[seg_id].num_blocks;
        const int run_start = pulseg__exec_seg_run_start(desc, pos);
        if (nb <= 0)
            nb = 1;
        return (((pos - run_start) % nb) == 0) ? 1 : 0;
    }
    return 0;
}

int pulseg_get_scan_time(const pulseg_collection *coll, pulseg_scan_time_info *info)
{
    int i, n, bt_idx;
    const pulseg_sequence_descriptor *desc;
    const pulseg_block_table_element *bte;
    const pulseg_base_block *bdef;
    int prev_seg, cur_seg;
    /* A float sum of a million blocks loses whole microseconds per addition
     * once it passes a few minutes. */
    double total_us = 0.0;

    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;
    if (coll->num_subsequences <= 0)
        return PULSEG_ERR_COLLECTION_EMPTY;

    info->total_duration_us = 0.0f;
    info->total_segment_boundaries = 0;

    for (i = 0; i < coll->num_subsequences; ++i)
    {
        desc = &coll->descriptors[i];
        if (desc->prescan_only)
            continue;
        prev_seg = -1;

        for (n = 0; n < desc->exec_stream_len; ++n)
        {
            bt_idx = pulseg__exec_block_idx(desc, n);
            bte = &desc->block_table[bt_idx];
            bdef = &desc->base_blocks[bte->id];

            /* Duration: pure delay uses instance value, normal uses definition */
            total_us += (bte->duration_us >= 0) ? (double)bte->duration_us
                                                : (double)bdef->duration_us;

            /* Count segment boundaries (transitions) */
            cur_seg = pulseg__exec_seg_id(desc, n);
            if (cur_seg >= 0 && cur_seg != prev_seg)
                info->total_segment_boundaries += 1;
            prev_seg = cur_seg;
        }
    }

    info->total_duration_us = (float)total_us;
    return PULSEG_SUCCESS;
}

int pulseg_get_segment_plays(
    const pulseg_collection *coll, int short_delay_us, pulseg_segment_plays *info)
{
    int i, n, bt_idx, seg_id, delay_us;
    /* Whether the last instance played was not a pure delay. It carries over
     * from one subsequence to the next: a scan plays them as one stream. */
    int prev_active = 0;
    const pulseg_sequence_descriptor *desc;
    const pulseg_block_table_element *bte;

    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;
    if (coll->num_subsequences <= 0)
        return PULSEG_ERR_COLLECTION_EMPTY;

    info->segment_instances = 0;
    info->short_delays = 0;

    for (i = 0; i < coll->num_subsequences; ++i)
    {
        desc = &coll->descriptors[i];
        if (desc->prescan_only)
            continue;

        for (n = 0; n < desc->exec_stream_len; ++n)
        {
            if (!exec_starts_instance(desc, n))
                continue;
            seg_id = pulseg__exec_seg_id(desc, n);
            if (seg_id < 0 || seg_id >= desc->num_unique_segments)
                continue;
            info->segment_instances += 1;

            if (segment_def_is_pure_delay(desc, seg_id))
            {
                bt_idx = pulseg__exec_block_idx(desc, n);
                bte = &desc->block_table[bt_idx];
                delay_us = (bte->duration_us >= 0) ? bte->duration_us
                                                   : desc->base_blocks[bte->id].duration_us;
                if (prev_active && delay_us <= short_delay_us)
                    info->short_delays += 1;
                prev_active = 0;
            }
            else
            {
                prev_active = 1;
            }
        }
    }

    return PULSEG_SUCCESS;
}

static long round_down_to(long value, int raster)
{
    long r;
    if (raster <= 1)
        return value;
    r = value % raster;
    if (r < 0)
        r += raster;
    return value - r;
}

static long round_up_to(long value, int raster)
{
    long down = round_down_to(value, raster);
    return (down == value) ? value : down + raster;
}

int pulseg_wait_segment_us(const pulseg_sequencer_timing *timing)
{
    if (!timing)
        return 0;
    return timing->min_wait_us + 2 * timing->gap_us + timing->tail_us;
}

int pulseg_delay_wait_us(const pulseg_sequencer_timing *timing, int delay_us, int after_active,
                         int waits_trigger, long *lag_us)
{
    long wait;
    const int raster = (timing->raster_us > 0) ? timing->raster_us : 1;

    if (waits_trigger)
        wait = round_up_to(delay_us, raster) - (after_active ? timing->tail_us : 0);
    else
    {
        wait = round_down_to((long)delay_us - *lag_us - timing->gap_us, raster);
        if (wait < timing->min_wait_us)
            wait = round_up_to(timing->min_wait_us, raster);
    }
    *lag_us = 0;
    return (int)wait;
}

int pulseg_segment_early_end_us(const pulseg_sequencer_timing *timing, int quiet_tail_us)
{
    const int raster = (timing && timing->raster_us > 0) ? timing->raster_us : 1;
    long early;

    if (!timing || timing->quiet_margin_us < 0)
        return 0;
    early = round_down_to((long)quiet_tail_us - timing->quiet_margin_us, raster);
    if (early > (long)timing->gap_us + timing->tail_us)
        early = round_down_to((long)timing->gap_us + timing->tail_us, raster);
    return (early > 0) ? (int)early : 0;
}

/* Whether a block's gradient on @p axis is sampled at the centres of the
 * gradient raster, rather than given by corners. */
static int grad_on_raster_centres(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    const pulseg_grad_definition *gdef;
    int local_blk, grad_id;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return 0;
    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id < 0 || grad_id >= desc->num_unique_grads)
        return 0;
    gdef = &desc->grad_definitions[grad_id];
    return gdef->type != 0 && gdef->unused_or_time_shape_id <= 0;
}

/* The time a gradient on @p axis of a block stays away from zero, from its
 * block's start: to the corner where its last piece that is not zero at both
 * ends returns to zero.  A waveform that ends away from zero is active to its
 * last corner, or, sampled at raster centres, to the end of its last sample's
 * raster interval. */
static long grad_active_end_us(const pulseg_collection *coll, const pulseg_block_info *bi,
                               int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc = NULL;
    int num_shots = 0, num_samples = 0, s, k, last = -1, local_seg;
    float **wave;
    float *times;
    double end_t;
    long end = 0;

    if (!bi->has_grad[axis])
        return 0;
    wave = pulseg_get_grad_amplitude(coll, &num_shots, &num_samples, seg_idx, blk_idx, axis);
    times = pulseg_get_grad_time_us(coll, seg_idx, blk_idx, axis);
    if (wave && times && num_samples > 0)
    {
        for (s = 0; s < num_shots; ++s)
            for (k = num_samples - 1; k > last; --k)
                if (wave[s][k] != 0.0f)
                {
                    last = k;
                    break;
                }
        if (last >= 0)
        {
            if (last + 1 < num_samples)
                end_t = times[last + 1];
            else if (grad_on_raster_centres(coll, seg_idx, blk_idx, axis) &&
                     resolve_segment(coll, &desc, &local_seg, seg_idx))
                end_t = (double)times[last] + 0.5 * desc->grad_raster_us;
            else
                end_t = times[last];
            end = (long)bi->grad_delay_us[axis] + (long)ceil(end_t - 1e-3);
        }
    }
    if (wave)
    {
        for (s = 0; s < num_shots; ++s)
            PULSEG_FREE(wave[s]);
        PULSEG_FREE(wave);
    }
    if (times)
        PULSEG_FREE(times);
    return end;
}

/* What a segment's quiet tail counts from: its last event. */
#define QUIET_AFTER_NOTHING 0
#define QUIET_AFTER_GRADIENT 1
#define QUIET_AFTER_RF 2
#define QUIET_AFTER_ADC 3
#define QUIET_AFTER_OUTPUT 4

/* The time a block's digital output keeps the playout busy until, from its
 * segment's start. */
static long output_busy_end_us(const pulseg_sequencer_timing *timing, const pulseg_block_info *bi)
{
    return (long)bi->start_time_us + bi->digitalout_delay_us + bi->digitalout_duration_us +
        timing->trigger_tail_us;
}

/* The latest end of an event of block @p blk of segment @p seg_idx, from
 * the segment's start (0 for none), and what it is: one of QUIET_AFTER_*,
 * with the axis of a gradient.  -1 when the block cannot be read. */
static long block_last_event(const pulseg_collection *coll, const pulseg_sequencer_timing *timing,
                             int seg_idx, int blk, const pulseg_block_info *bi, int *kind,
                             int *axis_out)
{
    long last = 0, end;
    int axis;

    *kind = QUIET_AFTER_NOTHING;
    for (axis = 0; axis < 3; ++axis)
    {
        end = grad_active_end_us(coll, bi, seg_idx, blk, axis);
        if (end > 0 && bi->start_time_us + end > last)
        {
            last = bi->start_time_us + end;
            *kind = QUIET_AFTER_GRADIENT;
            *axis_out = axis;
        }
    }
    if (bi->has_rf)
    {
        end = (long)bi->start_time_us + bi->rf_delay_us + bi->rf_duration_us + timing->rf_tail_us;
        if (end > last)
        {
            last = end;
            *kind = QUIET_AFTER_RF;
        }
    }
    if (bi->has_adc)
    {
        pulseg_adc_def def = PULSEG_ADC_DEF_INIT;
        if (PULSEG_FAILED(pulseg_get_adc_def(coll, &def, bi->adc_def_id)))
            return -1;
        end = (long)bi->start_time_us + bi->adc_delay_us
            + ((long)def.num_samples * def.dwell_ns + 999) / 1000 + timing->adc_tail_us;
        if (end > last)
        {
            last = end;
            *kind = QUIET_AFTER_ADC;
        }
    }
    if (bi->has_digitalout)
    {
        end = output_busy_end_us(timing, bi);
        if (end > last)
        {
            last = end;
            *kind = QUIET_AFTER_OUTPUT;
        }
    }
    return last;
}

/* pulseg_get_segment_quiet_tail_us(), and what its last event is: one of
 * QUIET_AFTER_*, with the axis of a gradient. */
static int segment_quiet_tail(const pulseg_collection *coll, const pulseg_sequencer_timing *timing,
                              int seg_idx, int *kind, int *axis_out)
{
    pulseg_segment_info si = PULSEG_SEGMENT_INFO_INIT;
    long last = 0, end;
    int blk, what = QUIET_AFTER_NOTHING, what_axis = -1, block_kind, block_axis;

    if (!coll || !timing || PULSEG_FAILED(pulseg_get_segment_info(coll, &si, seg_idx)))
        return 0;
    if (si.pure_delay || si.num_blocks <= 0)
        return 0;
    /* From the last block back: no event outlasts its own block, so the walk
     * stops at a block that ends before the latest event found. */
    for (blk = si.num_blocks - 1; blk >= 0; --blk)
    {
        pulseg_block_info bi = PULSEG_BLOCK_INFO_INIT;
        if (PULSEG_FAILED(pulseg_get_block_info(coll, &bi, seg_idx, blk)))
            return 0;
        if ((long)bi.start_time_us + bi.duration_us <= last)
            break;
        block_axis = -1;
        end = block_last_event(coll, timing, seg_idx, blk, &bi, &block_kind, &block_axis);
        if (end < 0)
            return 0;
        if (end > last)
        {
            last = end;
            what = block_kind;
            what_axis = block_axis;
        }
    }
    if (kind)
        *kind = what;
    if (axis_out)
        *axis_out = what_axis;
    end = (long)si.duration_us - last;
    return (end > 0) ? (int)end : 0;
}

int pulseg_get_segment_quiet_tail_us(const pulseg_collection *coll,
                                     const pulseg_sequencer_timing *timing, int seg_idx)
{
    return segment_quiet_tail(coll, timing, seg_idx, NULL, NULL);
}

/* How much shorter than its definition the instance at stream position
 * @p pos of local segment @p seg_id ends (us): the pure delays the segment
 * ends on are this instance's own durations.  Never negative: a playout ends
 * every instance early by its definition's quiet tail, so an instance whose
 * delays play longer ends on no more silence than its definition. */
static long instance_shortening_us(const pulseg_sequence_descriptor *desc, int seg_id, int pos)
{
    const pulseg_virtual_segment *seg = &desc->segment_definitions[seg_id];
    const pulseg_base_block *bdef;
    const pulseg_block_table_element *bte;
    long longer = 0;
    int b;

    for (b = seg->num_blocks - 1; b >= 0; --b)
    {
        bdef = &desc->base_blocks[seg->unique_block_indices[b]];
        if (!pulseg__block_def_is_pure_delay(bdef) || seg->has_digitalout[b] ||
            pos + b >= desc->exec_stream_len)
            break;
        bte = &desc->block_table[pulseg__exec_block_idx(desc, pos + b)];
        if (bte->duration_us >= 0)
            longer += (long)bte->duration_us - bdef->duration_us;
    }
    return (longer < 0) ? -longer : 0;
}

/* Whether the pure-delay instance at stream position @p pos waits for an
 * input trigger. */
static int instance_waits_trigger(const pulseg_sequence_descriptor *desc, int pos)
{
    const pulseg_block_table_element *bte =
        &desc->block_table[pulseg__exec_block_idx(desc, pos)];

    return bte->digitalout_id >= 0 && bte->digitalout_id < desc->num_triggers &&
        desc->trigger_events[bte->digitalout_id].trigger_type == PULSEG_TRIGGER_TYPE_INPUT;
}

/* The duration of the pure-delay instance at stream position @p pos (us). */
static int instance_delay_us(const pulseg_sequence_descriptor *desc, int pos)
{
    const pulseg_block_table_element *bte =
        &desc->block_table[pulseg__exec_block_idx(desc, pos)];

    return (bte->duration_us >= 0) ? bte->duration_us : desc->base_blocks[bte->id].duration_us;
}

/* The active instance a join check stopped at. */
typedef struct joined_instance
{
    int subseq;   /* subsequence */
    int segment;  /* global segment */
    int block;    /* file block (1-based) its instance ends on */
    long quiet;   /* its quiet tail (us) */
    long missing; /* silence it lacks for the gap, tail and margin (us) */
} joined_instance;

/* Name the active instance a cut follows and what its quiet tail counts
 * from.  A diagnostic holds PULSEG_DIAG_MSG_LEN characters, so every message
 * written here stays well under it. */
static void describe_end(const pulseg_collection *coll, const pulseg_sequencer_timing *timing,
                         const joined_instance *a, pulseg_diagnostic *diag)
{
    static const char axes[3] = {'x', 'y', 'z'};
    int kind = QUIET_AFTER_NOTHING, axis = -1;

    segment_quiet_tail(coll, timing, a->segment, &kind, &axis);
    pulseg__diag_printf(diag, " segment %d of subsequence %d ends at block %d, %ld us after ",
                        a->segment, a->subseq, a->block, a->quiet);
    if (kind == QUIET_AFTER_GRADIENT && axis >= 0 && axis < 3)
        pulseg__diag_printf(diag, "its gradient on %c returns to zero", axes[axis]);
    else if (kind == QUIET_AFTER_RF)
        pulseg__diag_printf(diag, "its RF pulse and %d us busy", timing->rf_tail_us);
    else if (kind == QUIET_AFTER_ADC)
        pulseg__diag_printf(diag, "its readout and %d us busy", timing->adc_tail_us);
    else if (kind == QUIET_AFTER_OUTPUT)
        pulseg__diag_printf(diag, "its output trigger and %d us busy", timing->trigger_tail_us);
    else
        pulseg__diag_printf(diag, "its start");
}

/* What pulseg_check_segment_joins() works out once per segment, from its
 * start (us): its quiet tail (-1 until worked out), the end of its blocks,
 * and the latest time a digital output keeps the playout busy until, with
 * that output's block (-1 for both where it has none). */
typedef struct segment_end
{
    long quiet;
    long blocks;
    long output;
    int output_block;
} segment_end;

static void work_out_segment_end(const pulseg_collection *coll,
                                 const pulseg_sequencer_timing *timing, int seg_idx,
                                 segment_end *e)
{
    const pulseg_sequence_descriptor *desc = NULL;
    const pulseg_virtual_segment *seg;
    pulseg_segment_info si = PULSEG_SEGMENT_INFO_INIT;
    int local, b;

    e->quiet = pulseg_get_segment_quiet_tail_us(coll, timing, seg_idx);
    e->blocks = PULSEG_SUCCEEDED(pulseg_get_segment_info(coll, &si, seg_idx)) ? si.duration_us : 0;
    e->output = -1;
    e->output_block = -1;
    if (!resolve_segment(coll, &desc, &local, seg_idx))
        return;
    seg = &desc->segment_definitions[local];
    for (b = 0; b < seg->num_blocks; ++b)
    {
        pulseg_block_info bi = PULSEG_BLOCK_INFO_INIT;
        long end;

        if (!seg->has_digitalout[b] || PULSEG_FAILED(pulseg_get_block_info(coll, &bi, seg_idx, b)))
            continue;
        end = output_busy_end_us(timing, &bi);
        if (end > e->output)
        {
            e->output = end;
            e->output_block = b;
        }
    }
}

/* The walk of pulseg_check_segment_joins(): the timing, the silence a cut
 * needs, each segment's ends once worked out, and the active instance the
 * last cut followed with the part of its gap and tail left to give back. */
typedef struct join_walk
{
    const pulseg_collection *coll;
    const pulseg_sequencer_timing *timing;
    long need;
    segment_end *ends;
    joined_instance prev;
    long uncovered;
} join_walk;

/* Refuse the active instance of local segment @p seg_id at stream position
 * @p n of subsequence @p subseq where a digital output keeps the playout busy
 * past the end of its blocks.  Sets @p g to the global segment, -1 where
 * there is none, and @p shortening to instance_shortening_us(). */
static int check_output(join_walk *w, const pulseg_sequence_descriptor *desc, int subseq, int n,
                        int seg_id, int *g, long *shortening, pulseg_diagnostic *diag)
{
    const segment_end *e;
    long end;

    *g = pulseg__global_segment(w->coll, subseq, seg_id);
    *shortening = instance_shortening_us(desc, seg_id, n);
    if (*g < 0 || *g >= w->coll->total_unique_segments)
    {
        *g = -1;
        return PULSEG_SUCCESS;
    }
    if (w->ends[*g].quiet < 0)
        work_out_segment_end(w->coll, w->timing, *g, &w->ends[*g]);
    e = &w->ends[*g];
    end = e->blocks - *shortening;
    if (e->output <= end)
        return PULSEG_SUCCESS;
    if (diag)
    {
        diag->code = PULSEG_ERR_SEG_OUTPUT_PAST_END;
        pulseg__diag_printf(diag,
                            " the output trigger at block %d of subsequence %d keeps the "
                            "playout busy %d us after it ends, %ld us past the end of "
                            "segment %d",
                            pulseg__exec_block_idx(desc, n + e->output_block) + 1, subseq,
                            w->timing->trigger_tail_us, e->output - end, *g);
    }
    return PULSEG_ERR_SEG_OUTPUT_PAST_END;
}

/* Refuse the pure-delay instance at stream position @p n of subsequence
 * @p subseq where it cannot give back what the instance before it left and
 * its own gap, and still wait the least wait on the raster. */
static int check_wait(join_walk *w, const pulseg_sequence_descriptor *desc, int subseq, int n,
                      pulseg_diagnostic *diag)
{
    const pulseg_sequencer_timing *timing = w->timing;
    const int delay_us = instance_delay_us(desc, n);
    const long wait = (long)delay_us - timing->gap_us - w->uncovered;

    if (instance_waits_trigger(desc, n) ||
        (wait >= timing->min_wait_us && wait % timing->raster_us == 0))
        return PULSEG_SUCCESS;
    if (!diag)
        return PULSEG_ERR_SEG_GAP_UNCOVERED;
    diag->code = PULSEG_ERR_SEG_GAP_UNCOVERED;
    if (w->uncovered > 0)
    {
        describe_end(w->coll, timing, &w->prev, diag);
        pulseg__diag_printf(diag,
                            "; the %d us pure delay after it (block %d) cannot give back "
                            "%ld us and its %d us gap and wait %d us",
                            delay_us, pulseg__exec_block_idx(desc, n) + 1, w->uncovered,
                            timing->gap_us, timing->min_wait_us);
    }
    else
        pulseg__diag_printf(diag,
                            " the %d us pure delay at block %d of subsequence %d cannot give "
                            "back its %d us gap and wait %d us on the %d us raster",
                            delay_us, pulseg__exec_block_idx(desc, n) + 1, subseq,
                            timing->gap_us, timing->min_wait_us, timing->raster_us);
    return PULSEG_ERR_SEG_GAP_UNCOVERED;
}

/* Take the active instance of local segment @p seg_id at stream position
 * @p n of subsequence @p subseq: refuse it where the instance before it left
 * a gap to give back or where a digital output outlasts it, else note what
 * its own end leaves. */
static int join_active(join_walk *w, const pulseg_sequence_descriptor *desc, int subseq, int n,
                       int seg_id, pulseg_diagnostic *diag)
{
    const int nb = desc->segment_definitions[seg_id].num_blocks;
    int g, rc;
    long shortening;

    if (w->uncovered > 0)
    {
        if (diag)
        {
            diag->code = PULSEG_ERR_SEG_GAP_UNCOVERED;
            describe_end(w->coll, w->timing, &w->prev, diag);
            pulseg__diag_printf(diag,
                                "; segment %d follows at once: %ld us missing of the %ld us of "
                                "silence its gap, tail and margin need",
                                pulseg__global_segment(w->coll, subseq, seg_id),
                                w->prev.missing, w->need);
        }
        return PULSEG_ERR_SEG_GAP_UNCOVERED;
    }
    rc = check_output(w, desc, subseq, n, seg_id, &g, &shortening, diag);
    if (PULSEG_FAILED(rc) || g < 0)
        return rc;
    w->prev.subseq = subseq;
    w->prev.segment = g;
    w->prev.block = pulseg__exec_block_idx(desc, n + nb - 1) + 1;
    w->prev.quiet = w->ends[g].quiet - shortening;
    w->prev.missing = w->need - w->prev.quiet;
    w->uncovered = (long)w->timing->gap_us + w->timing->tail_us
        - pulseg_segment_early_end_us(w->timing, (int)w->prev.quiet);
    return PULSEG_SUCCESS;
}

int pulseg_check_segment_joins(const pulseg_collection *coll, const pulseg_sequencer_timing *timing,
                               pulseg_diagnostic *diag)
{
    const pulseg_sequence_descriptor *desc;
    join_walk w;
    int i, n, seg_id, g, rc = PULSEG_SUCCESS;
    long shortening;

    if (!coll || !timing)
        return PULSEG_ERR_NULL_POINTER;
    if (timing->raster_us <= 0 || timing->gap_us % timing->raster_us ||
        timing->tail_us % timing->raster_us)
    {
        if (diag)
        {
            diag->code = PULSEG_ERR_INVALID_ARGUMENT;
            pulseg__diag_printf(diag, " the sequencer's %d us gap and %d us tail are off its %d us raster",
                                timing->gap_us, timing->tail_us, timing->raster_us);
        }
        return PULSEG_ERR_INVALID_ARGUMENT;
    }
    if (coll->total_unique_segments <= 0)
        return PULSEG_SUCCESS;
    memset(&w, 0, sizeof(w));
    w.coll = coll;
    w.timing = timing;
    w.need = (long)timing->gap_us + timing->tail_us +
        ((timing->quiet_margin_us > 0) ? timing->quiet_margin_us : 0);
    w.ends = (segment_end *)PULSEG_ALLOC((size_t)coll->total_unique_segments *
                                         sizeof(segment_end));
    if (!w.ends)
        return PULSEG_ERR_ALLOC_FAILED;
    for (n = 0; n < coll->total_unique_segments; ++n)
        w.ends[n].quiet = -1;

    for (i = 0; i < coll->num_subsequences && PULSEG_SUCCEEDED(rc); ++i)
    {
        desc = &coll->descriptors[i];
        for (n = 0; n < desc->exec_stream_len && PULSEG_SUCCEEDED(rc); ++n)
        {
            if (!exec_starts_instance(desc, n))
                continue;
            seg_id = pulseg__exec_seg_id(desc, n);
            if (seg_id < 0 || seg_id >= desc->num_unique_segments)
                continue;
            if (segment_def_is_pure_delay(desc, seg_id))
            {
                if (desc->prescan_only)
                    continue;
                rc = check_wait(&w, desc, i, n, diag);
                w.uncovered = 0;
            }
            else if (desc->prescan_only)
                rc = check_output(&w, desc, i, n, seg_id, &g, &shortening, diag);
            else
                rc = join_active(&w, desc, i, n, seg_id, diag);
        }
    }
    PULSEG_FREE(w.ends);
    return rc;
}

int pulseg_get_played_time(const pulseg_collection *coll, const pulseg_sequencer_timing *timing,
                           pulseg_played_time *info)
{
    pulseg_scan_time_info blocks = PULSEG_SCAN_TIME_INFO_INIT;
    int i, n, seg_id, delay_us, rc, wait;
    int after_active = 0;
    int *early;
    long lag = 0, extra = 0;
    const pulseg_sequence_descriptor *desc;

    if (!coll || !timing || !info)
        return PULSEG_ERR_NULL_POINTER;
    rc = pulseg_get_scan_time(coll, &blocks);
    if (PULSEG_FAILED(rc))
        return rc;

    info->segment_instances = 0;
    /* How early each segment ends, worked out once per segment. */
    early = NULL;
    if (timing->quiet_margin_us >= 0 && coll->total_unique_segments > 0)
    {
        early = (int *)PULSEG_ALLOC((size_t)coll->total_unique_segments * sizeof(int));
        if (!early)
            return PULSEG_ERR_ALLOC_FAILED;
        for (n = 0; n < coll->total_unique_segments; ++n)
            early[n] = -1;
    }
    for (i = 0; i < coll->num_subsequences; ++i)
    {
        desc = &coll->descriptors[i];
        if (desc->prescan_only)
            continue;
        for (n = 0; n < desc->exec_stream_len; ++n)
        {
            if (!exec_starts_instance(desc, n))
                continue;
            seg_id = pulseg__exec_seg_id(desc, n);
            if (seg_id < 0 || seg_id >= desc->num_unique_segments)
                continue;
            info->segment_instances += 1;
            if (segment_def_is_pure_delay(desc, seg_id))
            {
                delay_us = instance_delay_us(desc, n);
                wait = pulseg_delay_wait_us(
                    timing, delay_us, after_active, instance_waits_trigger(desc, n), &lag);
                extra += (long)wait + timing->gap_us - delay_us;
                after_active = 0;
            }
            else
            {
                lag = (long)timing->tail_us + timing->gap_us;
                if (early)
                {
                    const int g = pulseg__global_segment(coll, i, seg_id);
                    if (g >= 0 && g < coll->total_unique_segments)
                    {
                        if (early[g] < 0)
                            early[g] = pulseg_segment_early_end_us(
                                timing, pulseg_get_segment_quiet_tail_us(coll, timing, g));
                        lag -= early[g];
                    }
                }
                extra += lag;
                after_active = 1;
            }
        }
    }
    if (early)
        PULSEG_FREE(early);
    info->blocks_us = (double)blocks.total_duration_us;
    info->played_us = info->blocks_us + (double)extra;
    return PULSEG_SUCCESS;
}

/* ================================================================== */
/*  RF accessors                                                      */
/* ================================================================== */

static int get_num_unique_rf(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].num_unique_rfs;
}

int pulseg_get_rf_stats(
    const pulseg_collection *coll,
    pulseg_rf_stats *stats,
    int subseq_idx,
    int rf_idx)
{
    const pulseg_sequence_descriptor *desc;

    if (!coll || !stats)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;
    desc = &coll->descriptors[subseq_idx];
    if (rf_idx < 0 || rf_idx >= desc->num_unique_rfs)
        return PULSEG_ERR_INVALID_ARGUMENT;

    *stats = desc->rf_definitions[rf_idx].stats;
    return PULSEG_SUCCESS;
}

/*
 * pulseg_get_tr_rf_ids --
 *   Return an array of RF definition IDs for each block position
 *   within the first main TR.  Blocks without RF get -1.
 *
 *   out_rf_ids must point to a pre-allocated array of tr_size ints.
 *   Returns tr_size on success, negative error code on failure.
 */
int pulseg_get_tr_rf_ids(const pulseg_collection *coll, int *out_rf_ids, int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_tr_descriptor *trd;
    const pulseg_block_table_element *bte;
    int i, block_idx, tr_size;

    if (!coll || !out_rf_ids)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    desc = &coll->descriptors[subseq_idx];
    trd = &desc->tr_descriptor;
    tr_size = trd->tr_size;

    for (i = 0; i < tr_size; ++i)
    {
        block_idx = i;
        bte = &desc->block_table[block_idx];
        if (bte->rf_id >= 0 && bte->rf_id < desc->rf_table_size)
            out_rf_ids[i] = desc->rf_table[bte->rf_id].id;
        else
            out_rf_ids[i] = -1;
    }

    return tr_size;
}

/* ================================================================== */
/*  Variable-RF-amplitude safety arrays                                */
/* ================================================================== */

/*
 * pulseg__rf_pulse_at --
 *   RF occurrence at absolute walk position @p st (a block_table index, or
 *   an exec_stream slot when @p use_exec_stream). Returns 0 (no RF / out of
 *   range) or 1, filling *out_amp (|amplitude|, Hz) and *out_rf_def_id
 *   (index into desc->rf_definitions) when non-NULL.
 */
static int pulseg__rf_pulse_at(
    const pulseg_sequence_descriptor *desc,
    int use_exec_stream,
    int st,
    float *out_amp,
    int *out_rf_def_id)
{
    int blk_idx, rf_def_id;
    const pulseg_block_table_element *bte;

    if (use_exec_stream)
    {
        if (st < 0 || st >= desc->exec_stream_len)
            return 0;
        blk_idx = pulseg__exec_block_idx(desc, st);
    }
    else
    {
        blk_idx = st;
    }
    if (blk_idx < 0 || blk_idx >= desc->num_blocks)
        return 0;

    bte = &desc->block_table[blk_idx];
    if (bte->rf_id < 0 || bte->rf_id >= desc->rf_table_size)
        return 0;

    rf_def_id = desc->rf_table[bte->rf_id].id;
    if (rf_def_id < 0 || rf_def_id >= desc->num_unique_rfs)
        return 0;

    if (out_amp)
    {
        float a = desc->rf_table[bte->rf_id].amplitude;
        *out_amp = (a < 0.0f) ? -a : a;
    }
    if (out_rf_def_id)
        *out_rf_def_id = rf_def_id;

    return 1;
}

/*
 * pulseg__rf_position_max --
 *   Worst-case |amplitude| at canonical position @p pos across every TR
 *   instance (degenerate path) or pass (non-degenerate path). Feeds
 *   pulseg_rf_stats.peak_amplitude_hz: peak-only consumers (peak-B1 checks)
 *   need per-position dominance across every instance --
 *   Â_pos >= |A_{u,pos}| for every instance u by construction.
 *
 *   The walk mirrors pulseg_get_rf_array's own instance layout so the
 *   envelope and the canonical-instance value coincide exactly for a
 *   periodic sequence (Â_pos == |A_{0,pos}|), which is the regression
 *   contract.
 */
static float pulseg__rf_position_max(
    const pulseg_sequence_descriptor *desc,
    int use_exec_stream,
    int base_start,
    int unit_size,
    int num_units,
    int pos)
{
    float best = 0.0f;
    int u;

    for (u = 0; u < num_units; ++u)
    {
        float amp;
        if (pulseg__rf_pulse_at(
                desc,
                use_exec_stream,
                base_start + u * unit_size + pos,
                &amp,
                NULL) &&
            amp > best)
            best = amp;
    }
    return best;
}

/*
 * pulseg__rf_worst_b1rms_instance --
 *   Among @p num_units TR instances (or passes) of @p count positions each,
 *   find the instance with the largest time-averaged B1^2 energy,
 *   Sum_j A_{u,j}^2 * total_b1sq_power_j. TR duration is constant across
 *   instances here (only RF amplitude may vary -- pulseg_core.c's
 *   periodicity gate), so it is a common divisor and dropped from the
 *   ranking; the sum alone orders instances by B1rms.
 *
 *   total_b1sq_power is integral |h_norm(t)|^2 dt of the unit-peak-
 *   normalised pulse shape (pulseg_dedup.c), so A^2 * total_b1sq_power
 *   recovers integral |B1(t)|^2 dt for this occurrence directly -- no
 *   separate duration factor needed.
 *
 *   Returns the winning instance index in [0, num_units); 0 when num_units
 *   <= 1 or no RF pulses are found anywhere (degenerates to the canonical
 *   instance).
 *
 *   Bounds are small in practice (num_units is the periodicity-checked TR
 *   count, not multiplied by NEX; count is one TR's block span) --
 *   O(num_units * count) float multiply-adds, no memoization needed.
 */
static int pulseg__rf_worst_b1rms_instance(
    const pulseg_sequence_descriptor *desc,
    int use_exec_stream,
    int base_start,
    int unit_size,
    int num_units,
    int count)
{
    int u, pos, best_u;
    double best_score;

    best_u = 0;
    best_score = -1.0;

    for (u = 0; u < num_units; ++u)
    {
        double score = 0.0;

        for (pos = 0; pos < count; ++pos)
        {
            float amp;
            int rf_def_id;

            if (!pulseg__rf_pulse_at(
                    desc,
                    use_exec_stream,
                    base_start + u * unit_size + pos,
                    &amp,
                    &rf_def_id))
                continue;

            score += (double)amp * (double)amp *
                (double)desc->rf_definitions[rf_def_id].stats.total_b1sq_power;
        }

        if (score > best_score)
        {
            best_score = score;
            best_u = u;
        }
    }

    return best_u;
}

/*
 * pulseg__rf_costed_instance --
 *   The TR instance whose pulses the RF of a subsequence is costed from: the
 *   worst-B1rms one when the RF varies across instances (amplitude, or a
 *   single-channel pulse; pulseg_core.c), the canonical one (0) otherwise.
 *   Shared by pulseg_get_rf_array and pulseg_get_rf_event_array, which must
 *   stay index-aligned.
 */
static int pulseg__rf_costed_instance(const pulseg_sequence_descriptor *desc, int count)
{
    const pulseg_tr_descriptor *trd = &desc->tr_descriptor;

    if (!desc->rf_amplitude_variable || trd->num_trs <= 1)
        return 0;
    return pulseg__rf_worst_b1rms_instance(desc, 0, 0, trd->tr_size, trd->num_trs, count);
}

/*
 * pulseg__rf_costed_block --
 *   The block at canonical position @p pos in instance @p instance, when it
 *   plays an RF definition; @p canonical (that position in instance 0)
 *   otherwise. The pulse costed at a position is the costed instance's own:
 *   its definition, amplitude, shim and TRID label.
 */
static const pulseg_block_table_element *pulseg__rf_costed_block(
    const pulseg_sequence_descriptor *desc,
    const pulseg_block_table_element *canonical,
    int instance,
    int pos)
{
    const int blk = instance * desc->tr_descriptor.tr_size + pos;
    const pulseg_block_table_element *bte;

    if (instance <= 0 || blk < 0 || blk >= desc->num_blocks)
        return canonical;
    bte = &desc->block_table[blk];
    if (bte->rf_id < 0 || bte->rf_id >= desc->rf_table_size)
        return canonical;
    if (desc->rf_table[bte->rf_id].id < 0 || desc->rf_table[bte->rf_id].id >= desc->num_unique_rfs)
        return canonical;
    return bte;
}

/* ================================================================== */
/*  pulseg_get_rf_array --                                         */
/*    Build an ordered array of RF stats for a TR region.             */
/*    Each entry gets the base rf_stats patched with the actual       */
/*    amplitude from the rf_table and the repetition count for        */
/*    that region.  The library allocates; caller must free().        */
/* ================================================================== */
int pulseg_get_rf_array(const pulseg_collection *coll, pulseg_rf_stats **out_pulses, int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_tr_descriptor *trd;
    const pulseg_block_table_element *bte;
    const pulseg_rf_definition *rfdef;
    int start, count, num_instances;
    int use_exec_stream;
    int i, n, num_rf;
    /* Variable-RF-amplitude instance walk (only used when
     * rf_amplitude_variable): the u-th instance's position p lives at
     * env_base + u*env_stride + p. env_base == start (u=0 IS the canonical
     * instance already extracted below), so the walk and the canonical
     * fill stay position-aligned. */
    int env_base, env_stride, env_units;
    int winner_u;

    if (!coll || !out_pulses)
        return PULSEG_ERR_NULL_POINTER;
    *out_pulses = NULL;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    desc = &coll->descriptors[subseq_idx];
    trd = &desc->tr_descriptor;

    use_exec_stream = 0;
    {
        start = 0;
        count = trd->tr_size;
        num_instances = trd->num_trs;
        if (num_instances < 0)
            num_instances = 0;

        env_base = start;
        env_stride = trd->tr_size;
        env_units = trd->num_trs;
    }
    if (env_units < 1)
        env_units = 1;

    /* Clamp to available block range */
    if (use_exec_stream)
    {
        if (start + count > desc->exec_stream_len)
            count = desc->exec_stream_len - start;
    }
    else if (start + count > desc->num_blocks)
    {
        count = desc->num_blocks - start;
    }
    if (count < 0)
        count = 0;

    /* Instance carrying the worst (largest) time-averaged B1^2 energy over
     * this TR/pass, real amplitudes only -- see
     * pulseg__rf_worst_b1rms_instance(). u=0 (the canonical instance
     * already selected by start/count above) when the sequence is
     * periodic, which keeps this a no-op for the regression contract. */
    winner_u = pulseg__rf_costed_instance(desc, count);

    /* Pass 1: count RF-bearing blocks */
    num_rf = 0;
    for (i = 0; i < count; ++i)
    {
        int blk_idx = use_exec_stream ? pulseg__exec_block_idx(desc, start + i) : (start + i);
        bte = &desc->block_table[blk_idx];
        if (bte->rf_id >= 0 && bte->rf_id < desc->rf_table_size)
        {
            int id = desc->rf_table[bte->rf_id].id;
            if (id >= 0 && id < desc->num_unique_rfs)
                num_rf++;
        }
    }

    if (num_rf == 0)
        return 0;

    /* Allocate output array (caller frees with PULSEG_FREE) */
    *out_pulses = (pulseg_rf_stats *)PULSEG_ALLOC((size_t)num_rf * sizeof(pulseg_rf_stats));
    if (!*out_pulses)
        return PULSEG_ERR_ALLOC_FAILED;

    /* Pass 2: fill entries */
    n = 0;
    for (i = 0; i < count; ++i)
    {
        int blk_idx = use_exec_stream ? pulseg__exec_block_idx(desc, start + i) : (start + i);
        int rf_def_id;
        float act_amp;

        bte = &desc->block_table[blk_idx];
        if (bte->rf_id < 0 || bte->rf_id >= desc->rf_table_size)
            continue;

        rf_def_id = desc->rf_table[bte->rf_id].id;
        if (rf_def_id < 0 || rf_def_id >= desc->num_unique_rfs)
            continue;

        /* The costed instance's own pulse at this position: a single-channel
         * pulse may differ between instances under the permissive gate. */
        bte = pulseg__rf_costed_block(desc, bte, winner_u, i);
        rf_def_id = desc->rf_table[bte->rf_id].id;
        rfdef = &desc->rf_definitions[rf_def_id];

        /* Hard-copy base stats */
        (*out_pulses)[n] = rfdef->stats;

        /* Patch event-specific amplitude-dependent stats from rf_table.
         * See pulseg_rf_stats.act_amplitude_hz / peak_amplitude_hz for the
         * worst-B1rms-instance vs positional-max split; both collapse to
         * the canonical instance's value when !rf_amplitude_variable
         * (periodic sequence), which is the regression contract. */
        if (desc->rf_amplitude_variable && env_units > 1)
        {
            float winner_amp = 0.0f;
            (void)pulseg__rf_pulse_at(
                desc,
                use_exec_stream,
                env_base + winner_u * env_stride + i,
                &winner_amp,
                NULL);
            act_amp = winner_amp;
            (*out_pulses)[n].peak_amplitude_hz =
                pulseg__rf_position_max(desc, use_exec_stream, env_base, env_stride, env_units, i);
        }
        else
        {
            act_amp = desc->rf_table[bte->rf_id].amplitude;
            act_amp = (act_amp >= 0.0f) ? act_amp : -act_amp;
            (*out_pulses)[n].peak_amplitude_hz = act_amp;
        }
        (*out_pulses)[n].act_amplitude_hz = act_amp;

        /* base_amplitude_hz retains definition-level nominal amplitude
         * from the hard-copy above (rfdef->stats.base_amplitude_hz). */
        (*out_pulses)[n].flip_angle_rad = rfdef->stats.flip_angle_rad;

        /* Set repetition count */
        (*out_pulses)[n].num_instances = num_instances;

        /* The TRID label in force rides on the per-occurrence block-table
         * entry, never on the deduplicated rfdef->stats hard-copied above.
         * It is reported only: no segmentation, check or playout uses it. */
        (*out_pulses)[n].trid = bte->trid;

        n++;
    }

    return n;
}

/* ================================================================== */
/*  pulseg_get_rf_event_array --                                      */
/*    Build an ordered array of RF event identities for a TR region.  */
/*    Walk logic is index-aligned with pulseg_get_rf_array() above    */
/*    (same use_exec_stream/start/count selection, same clamps, same   */
/*    skip conditions) -- keep the two walks in sync.                 */
/* ================================================================== */
int pulseg_get_rf_event_array(
    const pulseg_collection *coll,
    pulseg_rf_event **out_events,
    int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_tr_descriptor *trd;
    const pulseg_block_table_element *bte;
    const pulseg_rf_definition *rfdef;
    int start, count, num_instances;
    int use_exec_stream;
    int i, n, num_rf;
    int winner_u;

    if (!coll || !out_events)
        return PULSEG_ERR_NULL_POINTER;
    *out_events = NULL;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    desc = &coll->descriptors[subseq_idx];
    trd = &desc->tr_descriptor;

    use_exec_stream = 0;
    {
        start = 0;
        count = trd->tr_size;
        num_instances = trd->num_trs;
        if (num_instances < 0)
            num_instances = 0;
    }

    (void)num_instances; /* not part of the event identity */

    /* Clamp to available block range */
    if (use_exec_stream)
    {
        if (start + count > desc->exec_stream_len)
            count = desc->exec_stream_len - start;
    }
    else if (start + count > desc->num_blocks)
    {
        count = desc->num_blocks - start;
    }
    if (count < 0)
        count = 0;

    /* The instance pulseg_get_rf_array costs, so the two stay index-aligned */
    winner_u = pulseg__rf_costed_instance(desc, count);

    /* Pass 1: count RF-bearing blocks */
    num_rf = 0;
    for (i = 0; i < count; ++i)
    {
        int blk_idx = use_exec_stream ? pulseg__exec_block_idx(desc, start + i) : (start + i);
        bte = &desc->block_table[blk_idx];
        if (bte->rf_id >= 0 && bte->rf_id < desc->rf_table_size)
        {
            int id = desc->rf_table[bte->rf_id].id;
            if (id >= 0 && id < desc->num_unique_rfs)
                num_rf++;
        }
    }

    if (num_rf == 0)
        return 0;

    /* Allocate output array (caller frees with PULSEG_FREE) */
    *out_events = (pulseg_rf_event *)PULSEG_ALLOC((size_t)num_rf * sizeof(pulseg_rf_event));
    if (!*out_events)
        return PULSEG_ERR_ALLOC_FAILED;

    /* Pass 2: fill entries */
    n = 0;
    for (i = 0; i < count; ++i)
    {
        int blk_idx = use_exec_stream ? pulseg__exec_block_idx(desc, start + i) : (start + i);
        int rf_def_id;
        float act_amp;

        bte = &desc->block_table[blk_idx];
        if (bte->rf_id < 0 || bte->rf_id >= desc->rf_table_size)
            continue;

        rf_def_id = desc->rf_table[bte->rf_id].id;
        if (rf_def_id < 0 || rf_def_id >= desc->num_unique_rfs)
            continue;

        bte = pulseg__rf_costed_block(desc, bte, winner_u, i);
        rf_def_id = desc->rf_table[bte->rf_id].id;
        rfdef = &desc->rf_definitions[rf_def_id];

        act_amp = desc->rf_table[bte->rf_id].amplitude;

        (*out_events)[n].rf_def_id = rf_def_id;
        (*out_events)[n].amplitude_hz = (act_amp >= 0.0f) ? act_amp : -act_amp;
        (*out_events)[n].rf_shim_id = bte->rf_shim_id;
        (*out_events)[n].num_channels = (rfdef->num_channels > 1) ? rfdef->num_channels : 1;

        n++;
    }

    return n;
}

/* ================================================================== */
/*  Repetition timing and RF energy windows                           */
/* ================================================================== */

/* Execution-stream positions per repetition; the whole stream where the
 * subsequence does not repeat. */
static int stream_repetition_size(const pulseg_sequence_descriptor *desc)
{
    int size = desc->tr_descriptor.tr_size;
    return (size > 0 && size < desc->exec_stream_len) ? size : desc->exec_stream_len;
}

static const pulseg_sequence_descriptor *timed_subsequence(const pulseg_collection *coll, int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;

    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return NULL;
    desc = &coll->descriptors[subseq_idx];
    if (desc->exec_stream_len <= 0 || !desc->exec_runs || !desc->block_table)
        return NULL;
    return desc;
}

/* The smallest period of @p copies[0..n), a last period cut short allowed:
 * n less the longest proper prefix that is also a suffix (prefix function). */
static int smallest_period(const double *copies, int *border, int n)
{
    int i, j;

    border[0] = 0;
    for (i = 1; i < n; ++i)
    {
        j = border[i - 1];
        while (j > 0 && copies[i] != copies[j])
            j = border[j - 1];
        if (copies[i] == copies[j])
            ++j;
        border[i] = j;
    }
    return n - border[n - 1];
}

/* The hyper-repetition of @p desc into @p out, whose num_copies is set: the
 * shortest run of copies whose durations repeat over the whole copies.  The
 * durations are whole microseconds summed exactly in a double: a copy may be
 * the whole scan, past the 2^31 us (36 min) a 32-bit long holds. */
static int time_hyper_repetition(
    const pulseg_sequence_descriptor *desc,
    int size,
    pulseg_tr_timing *out)
{
    double *copies;
    int *border;
    double copy = 0.0;
    int n, c = 0, k;

    copies = (double *)PULSEG_ALLOC((size_t)out->num_copies * sizeof(double));
    border = (int *)PULSEG_ALLOC((size_t)out->num_copies * sizeof(int));
    if (!copies || !border)
    {
        if (copies)
            PULSEG_FREE(copies);
        if (border)
            PULSEG_FREE(border);
        return PULSEG_ERR_ALLOC_FAILED;
    }
    for (n = 0; n < desc->exec_stream_len && c < out->num_copies; ++n)
    {
        copy += (double)pulseg__played_duration_us(desc, pulseg__exec_block_idx(desc, n));
        if ((n + 1) % size == 0)
        {
            copies[c++] = copy;
            copy = 0.0;
        }
    }
    out->hyper_copies = smallest_period(copies, border, out->num_copies);
    out->hyper_us = 0.0;
    for (k = 0; k < out->hyper_copies; ++k)
        out->hyper_us += copies[k];
    PULSEG_FREE(copies);
    PULSEG_FREE(border);
    return PULSEG_SUCCESS;
}

int pulseg_get_tr_timing(const pulseg_collection *coll, pulseg_tr_timing *out, int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;
    double t = 0.0, copy_start = 0.0, copy;
    int n, size;

    if (!coll || !out)
        return PULSEG_ERR_NULL_POINTER;
    out->num_copies = 0;
    out->played_us = 0.0;
    out->shortest_copy_us = 0.0;
    out->longest_copy_us = 0.0;
    out->hyper_copies = 0;
    out->hyper_us = 0.0;
    desc = timed_subsequence(coll, subseq_idx);
    if (!desc)
        return PULSEG_ERR_INVALID_ARGUMENT;

    size = stream_repetition_size(desc);
    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        t += (double)pulseg__played_duration_us(desc, pulseg__exec_block_idx(desc, n));
        if ((n + 1) % size == 0)
        {
            /* A copy cut short at the end is not a repetition, and is left out. */
            copy = t - copy_start;
            if (out->num_copies == 0 || copy < out->shortest_copy_us)
                out->shortest_copy_us = copy;
            if (copy > out->longest_copy_us)
                out->longest_copy_us = copy;
            out->num_copies++;
            copy_start = t;
        }
    }
    out->played_us = t;
    return out->num_copies > 0 ? time_hyper_repetition(desc, size, out) : PULSEG_SUCCESS;
}

/* The RF plays of a subsequence in play order: each at the start of its
 * block, numbered within its repetition as pulseg_get_rf_array() numbers the
 * repetition's pulses. */
typedef struct rf_play_walk
{
    const pulseg_sequence_descriptor *desc;
    int size;      /* positions per repetition */
    int next;      /* next execution-stream position */
    double end_us; /* where the blocks walked so far end */
    int ordinal;   /* RF plays so far in the current repetition */
    double at_us;  /* the current play */
    int position;  /* its pulse within the repetition */
} rf_play_walk;

static void rf_play_walk_start(rf_play_walk *w, const pulseg_sequence_descriptor *desc)
{
    w->desc = desc;
    w->size = stream_repetition_size(desc);
    w->next = 0;
    w->end_us = 0.0;
    w->ordinal = 0;
    w->at_us = 0.0;
    w->position = -1;
}

/* Advance @p w to the next RF play; 0 when there is none. */
static int rf_play_walk_next(rf_play_walk *w)
{
    const pulseg_sequence_descriptor *desc = w->desc;

    while (w->next < desc->exec_stream_len)
    {
        const int n = w->next++;
        const int blk = pulseg__exec_block_idx(desc, n);
        const pulseg_block_table_element *bte = &desc->block_table[blk];
        const double start = w->end_us;
        int id;

        if (n % w->size == 0)
            w->ordinal = 0;
        w->end_us += (double)pulseg__played_duration_us(desc, blk);
        if (bte->rf_id < 0 || bte->rf_id >= desc->rf_table_size)
            continue;
        id = desc->rf_table[bte->rf_id].id;
        if (id < 0 || id >= desc->num_unique_rfs)
            continue;
        w->at_us = start;
        w->position = w->ordinal++;
        return 1;
    }
    return 0;
}

int pulseg_get_rf_window(
    const pulseg_collection *coll,
    int subseq_idx,
    const pulseg_tr_timing *timing,
    double window_us,
    const double *weights,
    int num_weights,
    int *counts,
    double *start_us,
    double *span_us)
{
    const pulseg_sequence_descriptor *desc;
    rf_play_walk lead, lag;
    int have_lead, k, plays = 0;
    double sum = 0.0, best = -1.0, from = 0.0, to;

    if (start_us)
        *start_us = 0.0;
    if (span_us)
        *span_us = 0.0;
    if (!coll || !timing || (num_weights > 0 && (!weights || !counts)))
        return PULSEG_ERR_NULL_POINTER;
    desc = timed_subsequence(coll, subseq_idx);
    if (!desc || num_weights < 0 || !(window_us > 0.0))
        return PULSEG_ERR_INVALID_ARGUMENT;
    if (num_weights == 0)
        return 0; /* no RF */
    for (k = 0; k < num_weights; ++k)
        counts[k] = 0;

    if (timing->hyper_copies > 0 && timing->hyper_copies < timing->num_copies &&
        timing->hyper_us < window_us)
        to = timing->hyper_us; /* every hyper-repetition plays the same */
    else if (timing->played_us <= window_us)
        to = timing->played_us;
    else
    {
        /* The densest span starts at a play: slide its start over the plays
         * and its end ahead of them, each walk passing over the stream once. */
        rf_play_walk_start(&lead, desc);
        rf_play_walk_start(&lag, desc);
        have_lead = rf_play_walk_next(&lead);
        while (rf_play_walk_next(&lag))
        {
            while (have_lead && lead.at_us < lag.at_us + window_us)
            {
                if (lead.position >= num_weights)
                    return PULSEG_ERR_INVALID_ARGUMENT;
                sum += weights[lead.position];
                have_lead = rf_play_walk_next(&lead);
            }
            if (sum > best)
            {
                best = sum;
                from = lag.at_us;
            }
            sum -= weights[lag.position];
        }
        if (best < 0.0)
            return 0; /* no RF */
        /* A span past the stream's end holds no more than the one ending there. */
        if (from + window_us > timing->played_us)
            from = timing->played_us - window_us;
        to = from + window_us;
    }

    rf_play_walk_start(&lag, desc);
    while (rf_play_walk_next(&lag) && lag.at_us < to)
    {
        if (lag.at_us < from)
            continue;
        if (lag.position >= num_weights)
            return PULSEG_ERR_INVALID_ARGUMENT;
        counts[lag.position]++;
        plays++;
    }
    if (start_us)
        *start_us = from;
    if (span_us)
        *span_us = to - from;
    return plays;
}

/* ================================================================== */
/*  ADC collection accessors                                          */
/* ================================================================== */

static int get_total_readouts(const pulseg_collection *coll)
{
    if (!coll)
        return 0;
    return coll->total_readouts;
}

static int get_max_adc_samples(const pulseg_collection *coll)
{
    int i, j, max_samples;

    if (!coll)
        return 0;

    max_samples = 0;
    for (i = 0; i < coll->num_subsequences; ++i)
    {
        for (j = 0; j < coll->descriptors[i].num_unique_adcs; ++j)
        {
            if (coll->descriptors[i].adc_definitions[j].num_samples > max_samples)
                max_samples = coll->descriptors[i].adc_definitions[j].num_samples;
        }
    }
    return max_samples;
}

static int get_adc_dwell_ns(const pulseg_collection *coll, int adc_idx)
{
    int i, global_idx, num_adcs, local;

    if (!coll || adc_idx < 0 || adc_idx >= coll->total_unique_adcs)
        return 0;

    global_idx = 0;
    for (i = 0; i < coll->num_subsequences; ++i)
    {
        num_adcs = coll->descriptors[i].num_unique_adcs;
        if (adc_idx < global_idx + num_adcs)
        {
            local = adc_idx - global_idx;
            return coll->descriptors[i].adc_definitions[local].dwell_time;
        }
        global_idx += num_adcs;
    }
    return 0;
}

static int get_adc_num_samples(const pulseg_collection *coll, int adc_idx)
{
    int i, global_idx, num_adcs, local;

    if (!coll || adc_idx < 0 || adc_idx >= coll->total_unique_adcs)
        return 0;

    global_idx = 0;
    for (i = 0; i < coll->num_subsequences; ++i)
    {
        num_adcs = coll->descriptors[i].num_unique_adcs;
        if (adc_idx < global_idx + num_adcs)
        {
            local = adc_idx - global_idx;
            return coll->descriptors[i].adc_definitions[local].num_samples;
        }
        global_idx += num_adcs;
    }
    return 0;
}

/* ================================================================== */
/*  Segment accessors (internal helpers for batch getters)             */
/* ================================================================== */

static int get_num_segments(const pulseg_collection *coll)
{
    if (!coll)
        return 0;
    return coll->total_unique_segments;
}

static int get_segment_duration_us(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg, k, total;
    const pulseg_virtual_segment *seg;
    const pulseg_base_block *bdef;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    seg = &desc->segment_definitions[local_seg];

    /* Segment-definition pure delays are canonicalized to one block raster;
     * scan-loop instances still expose per-instance delay from block table. */
    if (seg->num_blocks == 1)
    {
        bdef = &desc->base_blocks[seg->unique_block_indices[0]];
        if (bdef->rf_id == -1 && bdef->gx_id == -1 && bdef->gy_id == -1 && bdef->gz_id == -1 &&
            bdef->adc_id == -1 && !seg->has_digitalout[0])
        {
            if (desc->block_raster_us > 0.0f)
                return (int)(desc->block_raster_us);
            return 0;
        }
    }

    total = 0;
    for (k = 0; k < seg->num_blocks; ++k)
        total += desc->base_blocks[seg->unique_block_indices[k]].duration_us;

    return total;
}

static int is_segment_pure_delay(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    return segment_def_is_pure_delay(desc, local_seg);
}

static int get_segment_num_blocks(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    return desc->segment_definitions[local_seg].num_blocks;
}

static int get_segment_start_block(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    return desc->segment_definitions[local_seg].start_block;
}

/* ================================================================== */
/*  Segment table queries                                             */
/* ================================================================== */

int pulseg_get_canonical_segment_sequence(
    const pulseg_collection *coll,
    int *out_ids,
    int subseq_idx)
{
    const pulseg_sequence_descriptor *desc;
    int n_main, w, i;

    if (!coll)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    desc = &coll->descriptors[subseq_idx];
    n_main = desc->segment_table.num_main_segments;

    if (!out_ids)
        return n_main;

    w = 0;
    for (i = 0; i < n_main; ++i)
        out_ids[w++] = desc->segment_table.main_segment_table[i];

    return w;
}

/* ================================================================== */
/*  Segment timing queries                                            */
/* ================================================================== */

static int get_segment_rf_adc_gap_us(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;
    const pulseg_segment_timing *tm;
    int r, a;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    tm = &desc->segment_definitions[local_seg].timing;

    /* For each RF anchor (in order), find the first ADC anchor whose
     * start is after the RF end.  Return the smallest such gap. */
    {
        int best = -1;
        for (r = 0; r < tm->num_rf_anchors; ++r)
        {
            int rf_end = tm->rf_anchors[r].end_us;
            for (a = 0; a < tm->num_adc_anchors; ++a)
            {
                int adc_start = tm->adc_anchors[a].start_us;
                if (adc_start >= rf_end)
                {
                    int gap = adc_start - rf_end;
                    if (best < 0 || gap < best)
                        best = gap;
                    break; /* first matching ADC for this RF */
                }
            }
        }
        return best;
    }
}

static int get_segment_adc_adc_gap_us(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;
    const pulseg_segment_timing *tm;
    int a, r, best;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    tm = &desc->segment_definitions[local_seg].timing;
    if (tm->num_adc_anchors < 2)
        return -1;

    best = -1;
    for (a = 1; a < tm->num_adc_anchors; ++a)
    {
        int adc_prev_end = (int)tm->adc_anchors[a - 1].end_us;
        int adc_curr_start = (int)tm->adc_anchors[a].start_us;

        /* skip this ADC pair if any RF event starts between them */
        int interleaved = 0;
        for (r = 0; r < tm->num_rf_anchors; ++r)
        {
            int rf_start = (int)tm->rf_anchors[r].start_us;
            if (rf_start > adc_prev_end && rf_start < adc_curr_start)
            {
                interleaved = 1;
                break;
            }
        }
        if (interleaved)
            continue;

        {
            int gap = adc_curr_start - adc_prev_end;
            if (best < 0 || gap < best)
                best = gap;
        }
    }
    return best;
}

/* ================================================================== */
/*  Per-block RF isocenter from the segment timing anchors            */
/* ================================================================== */

float pulseg_get_rf_isocenter_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;
    int local_blk, k;
    float start_us = 0.0f;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1.0f;

    for (k = 0; k < local_blk; ++k)
        start_us += (float)desc->base_blocks[seg->unique_block_indices[k]].duration_us;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id < 0 || bdef->rf_id >= desc->num_unique_rfs)
        return -1.0f;

    rdef = &desc->rf_definitions[bdef->rf_id];
    return start_us + (float)rdef->delay + rdef->stats.duration_us
         - (float)rdef->stats.isodelay_us;
}

/* ================================================================== */
/*  Block-level queries (internal helpers for batch getter)            */
/* ================================================================== */

static int get_block_start_time_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, k, start_time;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    start_time = 0;
    for (k = 0; k < local_blk; ++k)
        start_time += desc->base_blocks[seg->unique_block_indices[k]].duration_us;

    return start_time;
}

static int get_block_duration_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    if (seg->num_blocks == 1 && local_blk == 0)
    {
        bdef = &desc->base_blocks[seg->unique_block_indices[0]];
        if (bdef->rf_id == -1 && bdef->gx_id == -1 && bdef->gy_id == -1 && bdef->gz_id == -1 &&
            bdef->adc_id == -1 && !seg->has_digitalout[0])
        {
            if (desc->block_raster_us > 0.0f)
                return (int)(desc->block_raster_us);
            return 0;
        }
    }

    return desc->base_blocks[seg->unique_block_indices[local_blk]].duration_us;
}

/* ================================================================== */
/*  RF queries (internal helpers + public waveform getters)            */
/* ================================================================== */

static int block_has_rf(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    return (bdef->rf_id != -1) ? 1 : 0;
}

static int get_rf_num_samples(const pulseg_collection *coll, int seg_idx, int blk_idx);

/* 1 when the RF samples sit at the centres of consecutive RF raster periods:
 * no time shape, or one that places them there, as a writer may state the
 * default explicitly. */
static int block_rf_has_uniform_raster(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, i, n, uniform;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;
    float *t, r;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return -1;

    rdef = &desc->rf_definitions[bdef->rf_id];
    if (rdef->time_shape_id == 0)
        return 1;

    t = pulseg_get_rf_time_us(coll, seg_idx, blk_idx);
    if (!t)
        return 0;
    n = get_rf_num_samples(coll, seg_idx, blk_idx);
    r = desc->rf_raster_us;
    uniform = (n > 0 && r > 0.0f);
    for (i = 0; uniform && i < n; ++i)
        uniform = fabs((double)t[i] - (i + 0.5) * r) <= 1e-3 * r;
    PULSEG_FREE(t);
    return uniform;
}

static float *alloc_uniform_time_us(int num_samples, float raster_us)
{
    float *t;
    int i;

    if (num_samples <= 0 || raster_us <= 0.0f)
        return NULL;

    t = (float *)PULSEG_ALLOC((size_t)num_samples * sizeof(float));
    if (!t)
        return NULL;

    for (i = 0; i < num_samples; ++i)
        t[i] = ((float)i + 0.5f) * raster_us;

    return t;
}

static int block_rf_is_complex(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return -1;

    rdef = &desc->rf_definitions[bdef->rf_id];
    return (rdef->phase_shape_id != 0) ? 1 : 0;
}

static int get_rf_num_samples(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, shape_idx, total, nch;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;
    const pulseq_shape *shape;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return -1;

    rdef = &desc->rf_definitions[bdef->rf_id];
    total = -1;

    /* try mag, then phase, then time shape */
    if (rdef->mag_shape_id > 0)
    {
        shape_idx = rdef->mag_shape_id - 1;
        if (shape_idx >= 0 && shape_idx < desc->num_shapes)
        {
            shape = &desc->shapes[shape_idx];
            if (shape->num_uncompressed_samples > 0)
                total = shape->num_uncompressed_samples;
        }
    }
    if (total < 0 && rdef->phase_shape_id > 0)
    {
        shape_idx = rdef->phase_shape_id - 1;
        if (shape_idx >= 0 && shape_idx < desc->num_shapes)
        {
            shape = &desc->shapes[shape_idx];
            if (shape->num_uncompressed_samples > 0)
                total = shape->num_uncompressed_samples;
        }
    }
    if (total < 0 && rdef->time_shape_id > 0)
    {
        shape_idx = rdef->time_shape_id - 1;
        if (shape_idx >= 0 && shape_idx < desc->num_shapes)
        {
            shape = &desc->shapes[shape_idx];
            if (shape->num_uncompressed_samples > 0)
                total = shape->num_uncompressed_samples;
        }
    }
    if (total < 0)
        return -1;

    nch = (rdef->num_channels > 1) ? rdef->num_channels : 1;
    return total / nch;
}

static int get_rf_delay_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return -1;

    return desc->rf_definitions[bdef->rf_id].delay;
}

static int get_rf_duration_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return -1;

    rdef = &desc->rf_definitions[bdef->rf_id];
    /* stats.duration_us is the shape duration: the samples on the RF raster,
     * or the last time-shape sample rounded up onto it. */
    return (int)(rdef->stats.duration_us);
}

static int get_rf_num_channels(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return -1;

    rdef = &desc->rf_definitions[bdef->rf_id];
    return (rdef->num_channels > 1) ? rdef->num_channels : 1;
}

#define PULSEG__RF_SHAPE_MAG 0
#define PULSEG__RF_SHAPE_PHASE 1

/* Shared decompress+split body for magnitude/phase RF waveform getters,
 * keyed off an already-resolved rf definition. Returns a malloc'd
 * (PULSEG_ALLOC) array of *num_channels row pointers, each *num_samples
 * floats, or NULL (shape absent / decompress failure / alloc failure). */
static float **get_rf_def_shape(
    const pulseg_sequence_descriptor *desc,
    int *num_channels,
    int *num_samples,
    const pulseg_rf_definition *rdef,
    int which_shape)
{
    int shape_id, shape_idx, nch, npts, ch;
    pulseq_shape decompressed;
    float *flat;
    float **result;

    *num_channels = 0;
    *num_samples = 0;

    shape_id = (which_shape == PULSEG__RF_SHAPE_MAG) ? rdef->mag_shape_id : rdef->phase_shape_id;
    if (shape_id <= 0)
        return NULL;

    shape_idx = shape_id - 1;
    if (shape_idx < 0 || shape_idx >= desc->num_shapes)
        return NULL;

    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;

    if (!pulseq_decompress_shape(&decompressed, &desc->shapes[shape_idx], 1.0f))
        return NULL;

    flat = decompressed.samples;
    nch = (rdef->num_channels > 1) ? rdef->num_channels : 1;
    npts = decompressed.num_samples / nch;

    /* allocate channel-pointer array */
    result = (float **)PULSEG_ALLOC((size_t)nch * sizeof(float *));
    if (!result)
    {
        PULSEG_FREE(flat);
        return NULL;
    }

    /* split tiled flat array into per-channel rows */
    for (ch = 0; ch < nch; ++ch)
    {
        result[ch] = (float *)PULSEG_ALLOC((size_t)npts * sizeof(float));
        if (!result[ch])
        {
            int k;
            for (k = 0; k < ch; ++k)
                PULSEG_FREE(result[k]);
            PULSEG_FREE(result);
            PULSEG_FREE(flat);
            return NULL;
        }
        memcpy(result[ch], flat + ch * npts, (size_t)npts * sizeof(float));
    }

    PULSEG_FREE(flat);
    *num_channels = nch;
    *num_samples = npts;
    return result;
}

float **pulseg_get_rf_magnitude(
    const pulseg_collection *coll,
    int *num_channels,
    int *num_samples,
    int seg_idx,
    int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;

    if (!num_channels || !num_samples)
        return NULL;
    *num_channels = 0;
    *num_samples = 0;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return NULL;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return NULL;

    rdef = &desc->rf_definitions[bdef->rf_id];
    return get_rf_def_shape(desc, num_channels, num_samples, rdef, PULSEG__RF_SHAPE_MAG);
}

float **pulseg_get_rf_phase(
    const pulseg_collection *coll,
    int *num_channels,
    int *num_samples,
    int seg_idx,
    int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;

    if (!num_channels || !num_samples)
        return NULL;
    *num_channels = 0;
    *num_samples = 0;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return NULL;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return NULL;

    rdef = &desc->rf_definitions[bdef->rf_id];
    return get_rf_def_shape(desc, num_channels, num_samples, rdef, PULSEG__RF_SHAPE_PHASE);
}

int pulseg__rf_channel_peaks(
    const pulseg_sequence_descriptor *desc,
    const pulseg_rf_definition *rdef,
    float *peaks,
    int max_channels)
{
    int nch = 0, ns = 0, ch, k;
    float **mag = get_rf_def_shape(desc, &nch, &ns, rdef, PULSEG__RF_SHAPE_MAG);

    if (!mag)
        return 0;
    for (ch = 0; ch < nch; ++ch)
    {
        float peak = 0.0f;

        for (k = 0; k < ns; ++k)
            if ((float)fabs((double)mag[ch][k]) > peak)
                peak = (float)fabs((double)mag[ch][k]);
        if (ch < max_channels)
            peaks[ch] = peak;
        PULSEG_FREE(mag[ch]);
    }
    PULSEG_FREE(mag);
    return nch < max_channels ? nch : max_channels;
}

float *pulseg_get_rf_time_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, shape_idx, nch, npts;
    const pulseg_base_block *bdef;
    const pulseg_rf_definition *rdef;
    pulseq_shape decompressed;
    float *result;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return NULL;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return NULL;

    rdef = &desc->rf_definitions[bdef->rf_id];
    if (rdef->time_shape_id <= 0)
    {
        npts = get_rf_num_samples(coll, seg_idx, blk_idx);
        return alloc_uniform_time_us(npts, desc->rf_raster_us);
    }

    shape_idx = rdef->time_shape_id - 1;
    if (shape_idx < 0 || shape_idx >= desc->num_shapes)
        return NULL;

    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;

    if (!pulseq_decompress_shape(&decompressed, &desc->shapes[shape_idx], desc->rf_raster_us))
        return NULL;

    nch = (rdef->num_channels > 1) ? rdef->num_channels : 1;
    npts = decompressed.num_samples / nch;

    if (nch > 1)
    {
        /* return only first channel's time (all channels share time base) */
        result = (float *)PULSEG_ALLOC((size_t)npts * sizeof(float));
        if (!result)
        {
            PULSEG_FREE(decompressed.samples);
            return NULL;
        }
        memcpy(result, decompressed.samples, (size_t)npts * sizeof(float));
        PULSEG_FREE(decompressed.samples);
    }
    else
    {
        result = decompressed.samples;
    }

    return result;
}

/* ================================================================== */
/*  Definition-keyed RF waveform getters (pTx SAR: keyed by subseq_idx +   */
/*  rf_def_id, not seg/blk -- one lookup per unique RF definition,        */
/*  independent of where it is played in the sequence).                   */
/* ================================================================== */

float **pulseg_get_rf_def_magnitude(
    const pulseg_collection *coll,
    int *num_channels,
    int *num_samples,
    int subseq_idx,
    int rf_def_id)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_rf_definition *rdef;

    if (!num_channels || !num_samples)
        return NULL;
    *num_channels = 0;
    *num_samples = 0;

    if (!coll)
        return NULL;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return NULL;

    desc = &coll->descriptors[subseq_idx];
    if (rf_def_id < 0 || rf_def_id >= desc->num_unique_rfs)
        return NULL;

    rdef = &desc->rf_definitions[rf_def_id];
    return get_rf_def_shape(desc, num_channels, num_samples, rdef, PULSEG__RF_SHAPE_MAG);
}

float **pulseg_get_rf_def_phase(
    const pulseg_collection *coll,
    int *num_channels,
    int *num_samples,
    int subseq_idx,
    int rf_def_id)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_rf_definition *rdef;

    if (!num_channels || !num_samples)
        return NULL;
    *num_channels = 0;
    *num_samples = 0;

    if (!coll)
        return NULL;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return NULL;

    desc = &coll->descriptors[subseq_idx];
    if (rf_def_id < 0 || rf_def_id >= desc->num_unique_rfs)
        return NULL;

    rdef = &desc->rf_definitions[rf_def_id];
    return get_rf_def_shape(desc, num_channels, num_samples, rdef, PULSEG__RF_SHAPE_PHASE);
}

float *pulseg_get_rf_def_time(
    const pulseg_collection *coll,
    int *num_samples,
    int subseq_idx,
    int rf_def_id)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_rf_definition *rdef;
    int shape_idx, nch, npts;
    pulseq_shape decompressed;
    float *result;

    if (!num_samples)
        return NULL;
    *num_samples = 0;

    if (!coll)
        return NULL;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return NULL;

    desc = &coll->descriptors[subseq_idx];
    if (rf_def_id < 0 || rf_def_id >= desc->num_unique_rfs)
        return NULL;

    rdef = &desc->rf_definitions[rf_def_id];
    if (rdef->time_shape_id <= 0)
        return NULL; /* no time shape -- caller falls back to uniform raster */

    shape_idx = rdef->time_shape_id - 1;
    if (shape_idx < 0 || shape_idx >= desc->num_shapes)
        return NULL;

    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;

    if (!pulseq_decompress_shape(&decompressed, &desc->shapes[shape_idx], desc->rf_raster_us))
        return NULL;

    nch = (rdef->num_channels > 1) ? rdef->num_channels : 1;
    npts = decompressed.num_samples / nch;

    if (nch > 1)
    {
        /* return only first channel's time (all channels share time base) */
        result = (float *)PULSEG_ALLOC((size_t)npts * sizeof(float));
        if (!result)
        {
            PULSEG_FREE(decompressed.samples);
            return NULL;
        }
        memcpy(result, decompressed.samples, (size_t)npts * sizeof(float));
        PULSEG_FREE(decompressed.samples);
    }
    else
    {
        result = decompressed.samples;
    }

    *num_samples = npts;
    return result;
}

float pulseg_get_rf_initial_amplitude_hz(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_block_initial_state *st;
    const pulseg_base_block *bdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return 0.0f;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    if (bdef->rf_id == -1)
        return 0.0f;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return desc->rf_definitions[bdef->rf_id].stats.base_amplitude_hz;

    return st->rf_amplitude_hz;
}

float pulseg_get_rf_max_amplitude_hz(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    return (float)fabs(pulseg_get_rf_initial_amplitude_hz(coll, seg_idx, blk_idx));
}

/* ================================================================== */
/*  Gradient queries (internal helpers + public waveform getters)      */
/* ================================================================== */

static int block_has_grad(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    return (grad_id != -1) ? 1 : 0;
}

static int block_grad_is_trapezoid(
    const pulseg_collection *coll,
    int seg_idx,
    int blk_idx,
    int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id;
    const pulseg_grad_definition *gdef;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id == -1)
        return -1;

    gdef = &desc->grad_definitions[grad_id];
    if (gdef->type == 0)
        return 1;
    if (gdef->unused_or_time_shape_id > 0)
        return 1;
    return 0;
}

/* The gradient definition a block plays on one axis: the index into the
 * descriptor's definitions, which is what a mechanical-resonance refusal
 * names. -1 when the axis is silent. */
static int get_grad_def_id(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;
    return resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
}

static int get_grad_num_samples(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id, shape_idx;
    const pulseg_grad_definition *gdef;
    const pulseq_shape *shape;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id == -1)
        return -1;

    gdef = &desc->grad_definitions[grad_id];

    if (gdef->type == 0)
    {
        return (gdef->flat_time_or_unused > 0) ? 4 : 3;
    }

    /* arbitrary: every shape a definition plays has the same sample count,
     * that being part of what makes them one definition, so any of them
     * answers this. */
    if (gdef->spectral.shape_id > 0)
    {
        shape_idx = gdef->spectral.shape_id - 1;
        if (shape_idx >= 0 && shape_idx < desc->num_shapes)
        {
            shape = &desc->shapes[shape_idx];
            if (shape->num_uncompressed_samples > 0)
                return shape->num_uncompressed_samples;
        }
    }
    return -1;
}

static int get_grad_num_shots(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id == -1)
        return -1;

    (void)grad_id;
    return 1; /* one waveform per definition; instances swap it */
}

static int get_grad_delay_us(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return -1;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id == -1)
        return -1;

    return desc->grad_definitions[grad_id].delay;
}

float **pulseg_get_grad_amplitude(
    const pulseg_collection *coll,
    int *num_shots,
    int *num_samples,
    int seg_idx,
    int blk_idx,
    int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id, shot, k, shape_idx;
    const pulseg_grad_definition *gdef;
    float **waveforms;
    float *trap_waveform;
    int samples_per_shot;
    int flat_time;
    pulseq_shape decompressed;

    if (!num_shots || !num_samples)
    {
        if (num_shots)
            *num_shots = 0;
        if (num_samples)
            *num_samples = 0;
        return NULL;
    }
    *num_shots = 0;
    *num_samples = 0;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return NULL;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return NULL;

    /* Resolve through the frozen representative (max-energy) instance record
     * so that the grad_definition (and thus the set of shot waveforms)
     * matches the actual physical block at that instance. */
    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id < 0)
        return NULL;
    gdef = &desc->grad_definitions[grad_id];

    waveforms = (float **)PULSEG_ALLOC(sizeof(float *));
    if (!waveforms)
        return NULL;

    *num_shots = 1;

    if (gdef->type == 0)
    {
        flat_time = gdef->flat_time_or_unused;
        samples_per_shot = (flat_time > 0) ? 4 : 3;
        *num_samples = samples_per_shot;

        for (shot = 0; shot < 1; ++shot)
        {
            trap_waveform = (float *)PULSEG_ALLOC(samples_per_shot * sizeof(float));
            if (!trap_waveform)
            {
                for (k = 0; k < shot; ++k)
                    PULSEG_FREE(waveforms[k]);
                PULSEG_FREE(waveforms);
                *num_shots = 0;
                *num_samples = 0;
                return NULL;
            }

            trap_waveform[0] = 0.0f;
            trap_waveform[1] = 1.0f;
            if (flat_time > 0)
            {
                trap_waveform[2] = 1.0f;
                trap_waveform[3] = 0.0f;
            }
            else
            {
                trap_waveform[2] = 0.0f;
            }

            waveforms[shot] = trap_waveform;
        }
    }
    else
    {
        for (shot = 0; shot < 1; ++shot)
        {
            /* The shape the representative (max-energy) instance plays -- the
             * same one the initial state names, and the one pulse generation
             * binds.
             * NOT a safety representative: those answer "what is the worst
             * case", and this answers "what does this block actually play". */
            int init_shape = pulseg_get_grad_initial_shape_id(coll, seg_idx, blk_idx, axis);
            if (init_shape <= 0)
            {
                waveforms[shot] = NULL;
                continue;
            }

            shape_idx = init_shape - 1;
            if (shape_idx < 0 || shape_idx >= desc->num_shapes)
            {
                waveforms[shot] = NULL;
                continue;
            }

            decompressed.num_samples = 0;
            decompressed.num_uncompressed_samples = 0;
            decompressed.samples = NULL;

            if (!pulseq_decompress_shape(&decompressed, &desc->shapes[shape_idx], 1.0f))
            {
                waveforms[shot] = NULL;
                continue;
            }

            waveforms[shot] = decompressed.samples;
            if (*num_samples == 0)
                *num_samples = decompressed.num_samples;
        }
    }

    return waveforms;
}

float pulseg_get_grad_initial_amplitude_hz_per_m(
    const pulseg_collection *coll,
    int seg_idx,
    int blk_idx,
    int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_block_initial_state *st;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return 1.0f;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return 1.0f;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return 1.0f;

    return st->grad_amplitude_hz_per_m[axis];
}

int pulseg_get_grad_initial_shape_id(
    const pulseg_collection *coll,
    int seg_idx,
    int blk_idx,
    int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;
    const pulseg_block_initial_state *st;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return 0;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return 0;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return 0;

    return st->grad_shape_id[axis];
}

float pulseg_get_grad_max_amplitude_hz_per_m(
    const pulseg_collection *coll,
    int seg_idx,
    int blk_idx,
    int axis)
{
    float init_amp;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return 0.0f;
    init_amp = pulseg_get_grad_initial_amplitude_hz_per_m(coll, seg_idx, blk_idx, axis);
    return (init_amp >= 0.0f) ? init_amp : -init_amp;
}

float *pulseg_get_grad_time_us(const pulseg_collection *coll, int seg_idx, int blk_idx, int axis)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, grad_id, shape_idx;
    const pulseg_grad_definition *gdef;
    float *time_waveform;
    float accum;
    int rise_time, flat_time, fall_time, ns;
    pulseq_shape decompressed;

    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return NULL;
    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return NULL;

    /* Resolve through the frozen representative-instance record (see comment
     * in pulseg_get_grad_amplitude for rationale). */
    grad_id = resolve_grad_def_via_max_energy_instance(desc, seg, local_blk, axis);
    if (grad_id < 0)
        return NULL;
    gdef = &desc->grad_definitions[grad_id];

    if (gdef->type == 0)
    {
        rise_time = gdef->rise_time_or_unused;
        flat_time = gdef->flat_time_or_unused;
        fall_time = gdef->fall_time_or_num_uncompressed_samples;

        ns = (flat_time > 0) ? 4 : 3;

        time_waveform = (float *)PULSEG_ALLOC((size_t)ns * sizeof(float));
        if (!time_waveform)
            return NULL;

        accum = 0.0f;
        time_waveform[0] = accum;
        accum += (float)rise_time;
        time_waveform[1] = accum;
        if (flat_time > 0)
        {
            accum += (float)flat_time;
            time_waveform[2] = accum;
            accum += (float)fall_time;
            time_waveform[3] = accum;
        }
        else
        {
            accum += (float)fall_time;
            time_waveform[2] = accum;
        }

        return time_waveform;
    }

    /* arbitrary: decompress time shape */
    if (gdef->unused_or_time_shape_id <= 0)
    {
        ns = get_grad_num_samples(coll, seg_idx, blk_idx, axis);
        return alloc_uniform_time_us(ns, desc->grad_raster_us);
    }

    shape_idx = gdef->unused_or_time_shape_id - 1;
    if (shape_idx < 0 || shape_idx >= desc->num_shapes)
        return NULL;

    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;

    if (!pulseq_decompress_shape(&decompressed, &desc->shapes[shape_idx], desc->grad_raster_us))
        return NULL;

    return decompressed.samples;
}

/* The block table element at the cursor, with its descriptor; NULL when the
 * cursor is on no block. */
static const pulseg_block_table_element *cursor_block(
    const pulseg_collection *coll,
    const pulseg_sequence_descriptor **out_desc)
{
    const pulseg_block_cursor *cursor = &coll->block_cursor;
    const pulseg_sequence_descriptor *desc;
    int idx;

    if (cursor->sequence_index < 0 || cursor->sequence_index >= coll->num_subsequences)
        return NULL;
    desc = &coll->descriptors[cursor->sequence_index];
    idx = pulseg__exec_block_idx(desc, cursor->exec_stream_position);
    if (idx < 0 || idx >= desc->num_blocks)
        return NULL;
    *out_desc = desc;
    return &desc->block_table[idx];
}

/* The gradient table element a block plays on an axis: 1 when it plays one,
 * 0 when it plays none, a negative error code when the element names no
 * definition. */
static int block_grad(
    const pulseg_sequence_descriptor *desc,
    const pulseg_block_table_element *bte,
    int axis,
    const pulseg_grad_table_element **out)
{
    int id = (axis == PULSEG_GRAD_AXIS_X) ? bte->gx_id
             : (axis == PULSEG_GRAD_AXIS_Y) ? bte->gy_id
                                            : bte->gz_id;

    if (id < 0 || id >= desc->grad_table_size)
        return 0;
    if (desc->grad_table[id].id < 0 || desc->grad_table[id].id >= desc->num_unique_grads)
        return PULSEG_ERR_INVALID_ARGUMENT;
    *out = &desc->grad_table[id];
    return 1;
}

/* The 3 or 4 corners of a trapezoid, normalised, timed from its start. */
static int trapezoid_waveform(
    const pulseg_grad_definition *gdef,
    float **amplitude,
    float **time_us)
{
    int n = (gdef->flat_time_or_unused > 0) ? 4 : 3;
    float *a = (float *)PULSEG_ALLOC((size_t)n * sizeof(float));
    float *t = (float *)PULSEG_ALLOC((size_t)n * sizeof(float));

    if (!a || !t)
    {
        PULSEG_FREE(a);
        PULSEG_FREE(t);
        return PULSEG_ERR_ALLOC_FAILED;
    }
    a[0] = 0.0f;
    a[1] = 1.0f;
    a[n - 1] = 0.0f;
    t[0] = 0.0f;
    t[1] = (float)gdef->rise_time_or_unused;
    if (n == 4)
    {
        a[2] = 1.0f;
        t[2] = t[1] + (float)gdef->flat_time_or_unused;
    }
    t[n - 1] = t[n - 2] + (float)gdef->fall_time_or_num_uncompressed_samples;
    *amplitude = a;
    *time_us = t;
    return n;
}

/* The samples of pulseq shape @p shape_id on the definition's time shape, or
 * on the gradient raster when it has none. */
static int shape_waveform(
    const pulseg_sequence_descriptor *desc,
    const pulseg_grad_definition *gdef,
    int shape_id,
    float **amplitude,
    float **time_us)
{
    pulseq_shape decompressed;
    int time_shape = gdef->unused_or_time_shape_id;
    int n;

    if (shape_id < 1 || shape_id > desc->num_shapes)
        return PULSEG_ERR_INVALID_ARGUMENT;
    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;
    if (!pulseq_decompress_shape(&decompressed, &desc->shapes[shape_id - 1], 1.0f))
        return PULSEG_ERR_ALLOC_FAILED;
    *amplitude = decompressed.samples;
    n = decompressed.num_samples;
    if (time_shape <= 0 || time_shape > desc->num_shapes)
    {
        *time_us = alloc_uniform_time_us(n, desc->grad_raster_us);
        return *time_us ? n : PULSEG_ERR_ALLOC_FAILED;
    }
    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;
    if (!pulseq_decompress_shape(
            &decompressed, &desc->shapes[time_shape - 1], desc->grad_raster_us) ||
        decompressed.num_samples != n)
    {
        PULSEG_FREE(decompressed.samples);
        return PULSEG_ERR_INVALID_ARGUMENT;
    }
    *time_us = decompressed.samples;
    return n;
}

int pulseg_get_cursor_grad_waveform(
    const pulseg_collection *coll,
    int axis,
    float **amplitude,
    float **time_us)
{
    const pulseg_sequence_descriptor *desc = NULL;
    const pulseg_block_table_element *bte;
    const pulseg_grad_table_element *gte = NULL;
    const pulseg_grad_definition *gdef;
    int n;

    if (!coll || !amplitude || !time_us)
        return PULSEG_ERR_NULL_POINTER;
    *amplitude = NULL;
    *time_us = NULL;
    if (axis < PULSEG_GRAD_AXIS_X || axis > PULSEG_GRAD_AXIS_Z)
        return PULSEG_ERR_INVALID_ARGUMENT;
    bte = cursor_block(coll, &desc);
    if (!bte)
        return PULSEG_ERR_INVALID_ARGUMENT;
    n = block_grad(desc, bte, axis, &gte);
    if (n <= 0)
        return n;
    gdef = &desc->grad_definitions[gte->id];
    if (gdef->type == 0)
        return trapezoid_waveform(gdef, amplitude, time_us);
    n = shape_waveform(desc, gdef, gte->shape_id, amplitude, time_us);
    if (n < 0)
    {
        PULSEG_FREE(*amplitude);
        PULSEG_FREE(*time_us);
        *amplitude = NULL;
        *time_us = NULL;
    }
    return n;
}

int pulseg_get_cursor_adc_phase_modulation(const pulseg_collection *coll, float **phase_rad)
{
    const pulseg_sequence_descriptor *desc = NULL;
    const pulseg_block_table_element *bte;
    const pulseg_adc_table_element *ate;
    pulseq_shape decompressed;

    if (!coll || !phase_rad)
        return PULSEG_ERR_NULL_POINTER;
    *phase_rad = NULL;
    bte = cursor_block(coll, &desc);
    if (!bte)
        return PULSEG_ERR_INVALID_ARGUMENT;
    if (bte->adc_id < 0 || bte->adc_id >= desc->adc_table_size)
        return 0;
    ate = &desc->adc_table[bte->adc_id];
    if (ate->phase_shape_id < 1)
        return 0;
    if (ate->phase_shape_id > desc->num_shapes)
        return PULSEG_ERR_INVALID_ARGUMENT;
    decompressed.num_samples = 0;
    decompressed.num_uncompressed_samples = 0;
    decompressed.samples = NULL;
    if (!pulseq_decompress_shape(&decompressed, &desc->shapes[ate->phase_shape_id - 1], 1.0f))
        return PULSEG_ERR_ALLOC_FAILED;
    *phase_rad = decompressed.samples;
    return decompressed.num_samples;
}

/* ================================================================== */
/*  ADC block queries (internal helpers)                               */
/* ================================================================== */

static int block_has_adc(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    /* Use OR-reduced flag: true if at least one segment instance has an ADC
     * event at this block position (not just the canonical block def). */
    if (seg->has_adc && seg->has_adc[local_blk])
        return 1;

    /* Fallback to canonical block definition (pre-11d sequences / cache) */
    {
        const pulseg_base_block *bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
        return (bdef->adc_id != -1) ? 1 : 0;
    }
}

/* True iff this block position's duration actually differs across at least
 * two scan-table instances of the segment (see src/cpp/ir/structure.cpp step 11d).
 * A NULL is_dynamic_delay array (pre-11d sequences / older cache) falls back
 * to the pre-existing conservative behavior of always treating an adjustable
 * pure delay as dynamic. */
static int block_is_dynamic_delay(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return 0;

    if (seg->is_dynamic_delay)
        return seg->is_dynamic_delay[local_blk] ? 1 : 0;
    return 1;
}

static int get_adc_delay_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, adc_id;
    const pulseg_base_block *bdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    adc_id = bdef->adc_id;
    if (adc_id < 0 || adc_id >= desc->num_unique_adcs)
        return -1;

    return desc->adc_definitions[adc_id].delay;
}

static int get_adc_library_index(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, adc_id, global_adc_idx, i;
    const pulseg_base_block *bdef;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    bdef = &desc->base_blocks[seg->unique_block_indices[local_blk]];
    adc_id = bdef->adc_id;
    if (adc_id < 0 || adc_id >= desc->num_unique_adcs)
        return -1;

    /* compute global index: sum ADC counts from prior subsequences */
    global_adc_idx = 0;
    for (i = 0; i < coll->num_subsequences; ++i)
    {
        if (&coll->descriptors[i] == desc)
            break;
        global_adc_idx += coll->descriptors[i].num_unique_adcs;
    }
    return global_adc_idx + adc_id;
}

/* ================================================================== */
/*  Digital output / trigger / flag queries (internal helpers)         */
/* ================================================================== */

static int block_has_digitalout(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    return seg->has_digitalout[local_blk];
}

static int get_digitalout_delay_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, digitalout_id;
    const pulseg_block_initial_state *st;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    if (!seg->has_digitalout[local_blk])
        return -1;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return -1;
    digitalout_id = st->digitalout_id;
    if (digitalout_id == -1 || digitalout_id >= desc->num_triggers)
        return -1;

    return (int)desc->trigger_events[digitalout_id].delay;
}

static int get_digitalout_duration_us(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, digitalout_id;
    const pulseg_block_initial_state *st;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    if (!seg->has_digitalout[local_blk])
        return -1;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return -1;
    digitalout_id = st->digitalout_id;
    if (digitalout_id == -1 || digitalout_id >= desc->num_triggers)
        return -1;

    return (int)desc->trigger_events[digitalout_id].duration;
}

static int get_digitalout_channel(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk, digitalout_id;
    const pulseg_block_initial_state *st;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    if (!seg->has_digitalout[local_blk])
        return -1;

    st = resolve_initial_state(desc, seg, local_blk);
    if (!st)
        return -1;
    digitalout_id = st->digitalout_id;
    if (digitalout_id == -1 || digitalout_id >= desc->num_triggers)
        return -1;

    return desc->trigger_events[digitalout_id].trigger_channel;
}

/* ---- Segment-level physio trigger queries ------------------------ */

static int segment_has_trigger(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return 0;

    return (desc->segment_definitions[local_seg].trigger_id >= 0) ? 1 : 0;
}

static int get_segment_trigger_delay_us(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg, tid;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    tid = desc->segment_definitions[local_seg].trigger_id;
    if (tid < 0 || tid >= desc->num_triggers)
        return -1;

    return (int)desc->trigger_events[tid].delay;
}

static int get_segment_trigger_duration_us(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg, tid;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    tid = desc->segment_definitions[local_seg].trigger_id;
    if (tid < 0 || tid >= desc->num_triggers)
        return -1;

    return (int)desc->trigger_events[tid].duration;
}

static int get_segment_trigger_channel(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg, tid;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return -1;

    tid = desc->segment_definitions[local_seg].trigger_id;
    if (tid < 0 || tid >= desc->num_triggers ||
        desc->trigger_events[tid].trigger_type != PULSEG_TRIGGER_TYPE_INPUT)
        return -1;

    return desc->trigger_events[tid].trigger_channel;
}

static int get_segment_trigger_type(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg, tid;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return 0;

    tid = desc->segment_definitions[local_seg].trigger_id;
    if (tid < 0 || tid >= desc->num_triggers)
        return 0;

    return desc->trigger_events[tid].trigger_type;
}

/* ---- Navigator flag query ---------------------------------------- */

static int segment_is_nav(const pulseg_collection *coll, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    int local_seg;

    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return 0;

    return desc->segment_definitions[local_seg].is_nav;
}

static int block_has_rotation(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    return seg->has_rotation[local_blk];
}

static int block_has_norot(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    return seg->norot_flag[local_blk];
}

static int block_has_nopos(const pulseg_collection *coll, int seg_idx, int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return -1;

    return seg->nopos_flag[local_blk];
}

/* The frozen per-position record (pulseg_block_initial_state), or NULL. */
static const pulseg_block_initial_state *block_initial_state(
    const pulseg_collection *coll,
    int seg_idx,
    int blk_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_blk;

    if (!resolve_block(coll, &desc, &seg, &local_blk, seg_idx, blk_idx))
        return NULL;
    if (!seg->initial_states)
        return NULL;

    return &seg->initial_states[local_blk];
}

int pulseg_cursor_next(pulseg_collection *coll)
{
    pulseg_block_cursor *cursor;
    const pulseg_sequence_descriptor *desc;
    int next_pos;

    cursor = &coll->block_cursor;

    if (cursor->sequence_index >= coll->num_subsequences)
        return PULSEG_CURSOR_DONE;

    desc = &coll->descriptors[cursor->sequence_index];
    next_pos = cursor->exec_stream_position + 1;

    /* Past end of scan table: advance to next subsequence */
    if (next_pos >= desc->exec_stream_len)
    {
        cursor->sequence_index += 1;
        cursor->exec_stream_position = 0;
        cursor->from_last_reset = 0;
        if (cursor->sequence_index >= coll->num_subsequences)
            return PULSEG_CURSOR_DONE;
        return PULSEG_CURSOR_BLOCK;
    }

    /* Normal advance */
    cursor->exec_stream_position = next_pos;
    cursor->from_last_reset += 1;
    return PULSEG_CURSOR_BLOCK;
}

int pulseg_cursor_advance(pulseg_collection *coll, pulseg_cursor_info *info)
{
    int status = pulseg_cursor_next(coll);
    if (status != PULSEG_CURSOR_BLOCK)
        return status; /* PULSEG_CURSOR_DONE */

    status = pulseg_cursor_get_info(coll, info);
    if (PULSEG_FAILED(status))
        return status; /* propagate info-retrieval error */

    return PULSEG_CURSOR_BLOCK;
}

void pulseg_cursor_rewind(pulseg_collection *coll)
{
    pulseg_block_cursor *cursor;

    cursor = &coll->block_cursor;

    /* Go back by the number of blocks advanced since the last mark */
    cursor->exec_stream_position -= cursor->from_last_reset;
    cursor->from_last_reset = 0;
}

void pulseg_cursor_reset(pulseg_collection *coll)
{
    if (!coll)
        return;

    /* Full rewind to the absolute start of the collection (pristine load
     * state {0, -1, 0}).  Unlike pulseg_cursor_rewind(), this also clears
     * sequence_index, so a collection whose cursor has already run to its
     * terminal PULSEG_CURSOR_DONE state (sequence_index == num_subsequences)
     * can be replayed from the top.  Required when one loaded collection is
     * traversed more than once without being freed in between, e.g. by a
     * prescan and then by the scan. */
    coll->block_cursor.sequence_index = 0;
    coll->block_cursor.exec_stream_position = -1; /* -1 = before first block */
    coll->block_cursor.from_last_reset = 0;
}

int pulseg_cursor_seek(pulseg_collection *coll, int subseq_idx, int exec_stream_position)
{
    if (!coll)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences || exec_stream_position < 0 ||
        exec_stream_position >= coll->descriptors[subseq_idx].exec_stream_len)
        return PULSEG_ERR_INDEX;
    coll->block_cursor.sequence_index = subseq_idx;
    coll->block_cursor.exec_stream_position = exec_stream_position - 1;
    coll->block_cursor.from_last_reset = 0;
    return PULSEG_SUCCESS;
}

void pulseg_cursor_mark(pulseg_collection *coll)
{
    if (!coll)
        return;
    coll->block_cursor.from_last_reset = 0;
}

int pulseg_cursor_get_info(const pulseg_collection *coll, pulseg_cursor_info *info)
{
    const pulseg_block_cursor *cursor;
    const pulseg_sequence_descriptor *desc;
    int pos, seg_id;

    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;

    cursor = &coll->block_cursor;
    if (cursor->sequence_index < 0 || cursor->sequence_index >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    desc = &coll->descriptors[cursor->sequence_index];
    pos = cursor->exec_stream_position;
    if (pos < 0 || pos >= desc->exec_stream_len)
        return PULSEG_ERR_INVALID_ARGUMENT;

    seg_id = pulseg__exec_seg_id(desc, pos);

    info->subseq_idx = cursor->sequence_index;
    info->scan_pos = pos;
    /* Map the subsequence-local segment id to its deduplicated global id.
     * segment_id_offset is the flat index base into seg_local_to_global. */
    {
        int flat = coll->subsequence_info[cursor->sequence_index].segment_id_offset + seg_id;
        if (coll->seg_local_to_global && seg_id >= 0 && flat >= 0 && flat < coll->seg_l2g_len)
            info->segment_id = coll->seg_local_to_global[flat];
        else
            info->segment_id =
                seg_id + coll->subsequence_info[cursor->sequence_index].segment_id_offset;
    }
    /* segment_start fires at the first block of every segment instance,
     * including consecutive instances of the same segment (e.g. the ny
     * phase-encoding readout lines in MPRAGE within one TR). */
    info->segment_start = exec_starts_instance(desc, pos);
    {
        int last_inst;
        if (pos == desc->exec_stream_len - 1 ||
            pulseg__exec_seg_id(desc, pos) != pulseg__exec_seg_id(desc, pos + 1))
        {
            last_inst = 1;
        }
        else if (seg_id >= 0 && seg_id < desc->num_unique_segments)
        {
            int nb = desc->segment_definitions[seg_id].num_blocks;
            int run_start = pulseg__exec_seg_run_start(desc, pos);
            if (nb <= 0)
                nb = 1;
            last_inst = ((((pos - run_start) + 1) % nb) == 0) ? 1 : 0;
        }
        else
        {
            last_inst = 0;
        }
        info->segment_end = last_inst;
    }
    info->tr_start = pulseg__exec_tr_start(desc, pos);
    info->pmc = desc->enable_pmc;

    /* Segment properties via local segment index */
    {
        int local_seg = seg_id; /* seg_id in scan table is local (before offset) */
        if (local_seg >= 0 && local_seg < desc->num_unique_segments)
        {
            info->is_nav = desc->segment_definitions[local_seg].is_nav;
            info->has_trigger = (desc->segment_definitions[local_seg].trigger_id >= 0) ? 1 : 0;
        }
        else
        {
            info->is_nav = 0;
            info->has_trigger = 0;
        }
    }

    return PULSEG_SUCCESS;
}

/* Shared resolver behind pulseg_get_block_instance (cursor) and
 * pulseg_get_block_instance_at (random access).  Fills the per-instance
 * resolved view (PulSeg SegmentInstance, spec 3.3) for one execution-stream
 * position: it reads the existing tables, it does not store anything. */
static int resolve_block_instance(
    const pulseg_sequence_descriptor *desc,
    pulseg_block_instance *inst,
    int exec_stream_position)
{
    const pulseg_block_table_element *bte;
    const pulseg_base_block *bdef;
    const pulseg_rf_table_element *rte;
    int idx, i;

    if (exec_stream_position < 0 || exec_stream_position >= desc->exec_stream_len)
        return PULSEG_ERR_INVALID_ARGUMENT;

    idx = pulseg__exec_block_idx(desc, exec_stream_position);
    if (idx < 0 || idx >= desc->num_blocks)
        return PULSEG_ERR_INVALID_ARGUMENT;

    bte = &desc->block_table[idx];
    bdef = &desc->base_blocks[bte->id];

    /* Duration: pure delay uses instance value, normal block uses definition */
    inst->duration_us = (bte->duration_us >= 0) ? bte->duration_us : bdef->duration_us;

    /* RF */
    if (bte->rf_id >= 0 && bte->rf_id < desc->rf_table_size)
    {
        inst->rf_amp_hz = desc->rf_table[bte->rf_id].amplitude;
        inst->rf_freq_hz = desc->rf_table[bte->rf_id].freq_offset;
        inst->rf_phase_rad = desc->rf_table[bte->rf_id].phase_offset;
        rte = &desc->rf_table[bte->rf_id];
        inst->rf_use = (rte->id >= 0 && rte->id < desc->num_unique_rfs)
                           ? pulseg__rf_event_use(&desc->rf_definitions[rte->id], rte)
                           : rte->rf_use;
    }
    else
    {
        inst->rf_amp_hz = 0.0f;
        inst->rf_freq_hz = 0.0f;
        inst->rf_phase_rad = 0.0f;
        inst->rf_use = PULSEG_RF_USE_UNKNOWN;
    }

    /* Gradients */
    if (bte->gx_id >= 0 && bte->gx_id < desc->grad_table_size)
    {
        inst->gx_amp_hz_per_m = desc->grad_table[bte->gx_id].amplitude;
        inst->gx_shape_id = desc->grad_table[bte->gx_id].shape_id;
    }
    else
    {
        inst->gx_amp_hz_per_m = 0.0f;
        inst->gx_shape_id = 0;
    }
    if (bte->gy_id >= 0 && bte->gy_id < desc->grad_table_size)
    {
        inst->gy_amp_hz_per_m = desc->grad_table[bte->gy_id].amplitude;
        inst->gy_shape_id = desc->grad_table[bte->gy_id].shape_id;
    }
    else
    {
        inst->gy_amp_hz_per_m = 0.0f;
        inst->gy_shape_id = 0;
    }
    if (bte->gz_id >= 0 && bte->gz_id < desc->grad_table_size)
    {
        inst->gz_amp_hz_per_m = desc->grad_table[bte->gz_id].amplitude;
        inst->gz_shape_id = desc->grad_table[bte->gz_id].shape_id;
    }
    else
    {
        inst->gz_amp_hz_per_m = 0.0f;
        inst->gz_shape_id = 0;
    }

    /* Rotation */
    if (bte->rotation_id >= 0 && bte->rotation_id < desc->num_rotations)
    {
        for (i = 0; i < 9; ++i)
            inst->rotmat[i] = desc->rotation_matrices[bte->rotation_id][i];
    }
    else
    {
        inst->rotmat[0] = 1.0f;
        inst->rotmat[1] = 0.0f;
        inst->rotmat[2] = 0.0f;
        inst->rotmat[3] = 0.0f;
        inst->rotmat[4] = 1.0f;
        inst->rotmat[5] = 0.0f;
        inst->rotmat[6] = 0.0f;
        inst->rotmat[7] = 0.0f;
        inst->rotmat[8] = 1.0f;
    }

    /* Flags */
    inst->norot_flag = bte->norot_flag;
    inst->nopos_flag = bte->nopos_flag;
    inst->noprescan_flag = bte->noprescan_flag;

    /* Digital output: a trigger event of output type.  An input trigger is
     * its segment's, which the segment reports. */
    inst->digitalout_flag = 0;
    inst->digitalout_channel = -1;
    if (bte->digitalout_id >= 0 && bte->digitalout_id < desc->num_triggers &&
        desc->trigger_events[bte->digitalout_id].trigger_type == PULSEQ_TRIGGER_TYPE_OUTPUT)
    {
        inst->digitalout_flag = 1;
        inst->digitalout_channel = desc->trigger_events[bte->digitalout_id].trigger_channel;
    }

    /* ADC */
    if (bte->adc_id >= 0 && bte->adc_id < desc->adc_table_size)
    {
        inst->adc_flag = 1;
        inst->adc_freq_hz = desc->adc_table[bte->adc_id].freq_offset;
        inst->adc_phase_rad = desc->adc_table[bte->adc_id].phase_offset;
    }
    else
    {
        inst->adc_flag = 0;
        inst->adc_freq_hz = 0.0f;
        inst->adc_phase_rad = 0.0f;
    }

    /* RF shimming */
    inst->rf_shim_id = bte->rf_shim_id;

    /* TRID label in force (reported only; nothing decides on it) */
    inst->trid = bte->trid;

    /* Variable-amplitude flags (TR-level) */
    {
        int vg_tr_size = desc->tr_descriptor.tr_size;
        int vg_pos;
        if (vg_tr_size > 0 && desc->variable_grad_flags)
        {
            vg_pos = exec_stream_position % vg_tr_size;
            inst->gx_variable = desc->variable_grad_flags[vg_pos * 3 + 0];
            inst->gy_variable = desc->variable_grad_flags[vg_pos * 3 + 1];
            inst->gz_variable = desc->variable_grad_flags[vg_pos * 3 + 2];
        }
        else
        {
            inst->gx_variable = 0;
            inst->gy_variable = 0;
            inst->gz_variable = 0;
        }
        inst->rf_freq_variable = 0;
        inst->rf_freq_mean_hz = 0.0f;
        if (vg_tr_size > 0 && desc->rf_freq_variable && desc->rf_freq_mean_hz &&
            inst->rf_amp_hz != 0.0f)
        {
            vg_pos = exec_stream_position % vg_tr_size;
            inst->rf_freq_variable = desc->rf_freq_variable[vg_pos];
            inst->rf_freq_mean_hz = desc->rf_freq_mean_hz[vg_pos];
        }
    }

    pulseg__block_wave(desc, idx, &inst->wave_id, inst->wave_amp_hz_per_m);

    return PULSEG_SUCCESS;
}

int pulseg_get_block_instance(const pulseg_collection *coll, pulseg_block_instance *inst)
{
    const pulseg_block_cursor *cursor;

    if (!coll || !inst)
        return PULSEG_ERR_NULL_POINTER;

    cursor = &coll->block_cursor;
    if (cursor->sequence_index >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    return resolve_block_instance(
        &coll->descriptors[cursor->sequence_index],
        inst,
        cursor->exec_stream_position);
}

int pulseg_get_block_instance_at(
    const pulseg_collection *coll,
    pulseg_block_instance *inst,
    int subseq_idx,
    int exec_stream_position)
{
    if (!coll || !inst)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    return resolve_block_instance(&coll->descriptors[subseq_idx], inst, exec_stream_position);
}

int pulseg_get_instance_trigger_channel(const pulseg_collection *coll, int subseq_idx,
                                        int exec_stream_position)
{
    const pulseg_sequence_descriptor *desc;
    int local, blocks, k, block, t;

    if (!coll || subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return -1;
    desc = &coll->descriptors[subseq_idx];
    if (exec_stream_position < 0 || exec_stream_position >= desc->exec_stream_len)
        return -1;
    local = pulseg__exec_seg_id(desc, exec_stream_position);
    if (local < 0 || local >= desc->num_unique_segments)
        return -1;
    blocks = desc->segment_definitions[local].num_blocks;
    for (k = 0; k < blocks && exec_stream_position + k < desc->exec_stream_len; ++k)
    {
        if (pulseg__exec_seg_id(desc, exec_stream_position + k) != local)
            break;
        block = pulseg__exec_block_idx(desc, exec_stream_position + k);
        t = (block >= 0 && block < desc->num_blocks) ? desc->block_table[block].digitalout_id : -1;
        if (t >= 0 && t < desc->num_triggers &&
            desc->trigger_events[t].trigger_type == PULSEG_TRIGGER_TYPE_INPUT)
            return desc->trigger_events[t].trigger_channel;
    }
    return -1;
}

/* ================================================================== */
/*  Label getters                                                     */
/* ================================================================== */

int pulseg_get_label_limits(
    const pulseg_collection *coll,
    pulseg_label_limits *limits,
    int subseq_idx)
{
    if (!coll || !limits)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;
    *limits = coll->descriptors[subseq_idx].label_limits;
    return PULSEG_SUCCESS;
}

static int get_num_adc_occurrences(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll)
        return 0;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].label_num_entries;
}

static int get_num_label_columns(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll)
        return 0;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return 0;
    return coll->descriptors[subseq_idx].label_num_columns;
}

int pulseg_get_adc_label(
    const pulseg_collection *coll,
    int *out_values,
    int subseq_idx,
    int occurrence_idx)
{
    const pulseg_sequence_descriptor *desc;
    int ncols, row_start, c;

    if (!coll || !out_values)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    desc = &coll->descriptors[subseq_idx];
    if (!desc->label_table || desc->label_num_entries == 0)
        return PULSEG_ERR_INVALID_ARGUMENT;
    if (occurrence_idx < 0 || occurrence_idx >= desc->label_num_entries)
        return PULSEG_ERR_INVALID_ARGUMENT;

    ncols = desc->label_num_columns;
    row_start = occurrence_idx * ncols;
    for (c = 0; c < ncols; ++c)
        out_values[c] = desc->label_table[row_start + c];

    return PULSEG_SUCCESS;
}

/* ================================================================== */
/*  Batch getters (public API)                                        */
/* ================================================================== */

int pulseg_get_collection_info(const pulseg_collection *coll, pulseg_collection_info *info)
{
    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;

    info->num_subsequences = get_num_subsequences(coll);
    info->num_segments = get_num_segments(coll);
    info->max_adc_samples = get_max_adc_samples(coll);
    info->total_readouts = get_total_readouts(coll);
    info->total_duration_us = get_total_duration_us(coll);

    return PULSEG_SUCCESS;
}

int pulseg_get_subseq_info(const pulseg_collection *coll, pulseg_subseq_info *info, int subseq_idx)
{
    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INVALID_ARGUMENT;

    info->tr_duration_us = get_tr_duration_us(coll, subseq_idx);
    info->num_trs = get_num_trs(coll, subseq_idx);
    info->tr_size = get_tr_size(coll, subseq_idx);
    info->num_unique_adcs = get_num_unique_adcs(coll, subseq_idx);
    info->num_unique_rf = get_num_unique_rf(coll, subseq_idx);
    info->pmc_enabled = is_pmc_enabled(coll, subseq_idx);
    info->sar_burst_requested = is_sar_burst_requested(coll, subseq_idx);
    info->segment_offset = get_subseq_segment_offset(coll, subseq_idx);
    info->num_adc_occurrences = get_num_adc_occurrences(coll, subseq_idx);
    info->num_label_columns = get_num_label_columns(coll, subseq_idx);
    info->num_gain_cal_readouts = coll->descriptors[subseq_idx].num_gain_cal_readouts;

    {
        const pulseg_tr_descriptor *trd = &coll->descriptors[subseq_idx].tr_descriptor;
        info->num_tr_instances = trd->num_trs;
        if (info->num_tr_instances < 1)
            info->num_tr_instances = 1;
    }
    info->rf_amplitude_variable = coll->descriptors[subseq_idx].rf_amplitude_variable;
    info->vop_sar_ratio = coll->descriptors[subseq_idx].vop_sar_ratio;
    info->grad_raster_us = coll->descriptors[subseq_idx].grad_raster_us;
    info->vop_global_sar_ratio = coll->descriptors[subseq_idx].vop_global_sar_ratio;
    info->spl_peak_db = coll->descriptors[subseq_idx].spl_peak_db;
    info->spl_average_dba = coll->descriptors[subseq_idx].spl_average_dba;
    info->prescan_only = coll->descriptors[subseq_idx].prescan_only;

    return PULSEG_SUCCESS;
}

int pulseg_get_segment_info(const pulseg_collection *coll, pulseg_segment_info *info, int seg_idx)
{
    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;

    info->duration_us = get_segment_duration_us(coll, seg_idx);
    info->num_blocks = get_segment_num_blocks(coll, seg_idx);
    info->start_block = get_segment_start_block(coll, seg_idx);
    info->pure_delay = is_segment_pure_delay(coll, seg_idx);
    info->has_trigger = segment_has_trigger(coll, seg_idx);
    info->trigger_type = get_segment_trigger_type(coll, seg_idx);
    info->trigger_delay_us = get_segment_trigger_delay_us(coll, seg_idx);
    info->trigger_duration_us = get_segment_trigger_duration_us(coll, seg_idx);
    info->trigger_channel = get_segment_trigger_channel(coll, seg_idx);
    info->is_nav = segment_is_nav(coll, seg_idx);
    info->rf_adc_gap_us = get_segment_rf_adc_gap_us(coll, seg_idx);
    info->adc_adc_gap_us = get_segment_adc_adc_gap_us(coll, seg_idx);

    return PULSEG_SUCCESS;
}

int pulseg_segment_has_grad(const pulseg_collection *coll, int seg_idx)
{
    pulseg_segment_info si = PULSEG_SEGMENT_INFO_INIT;
    pulseg_block_info bi = PULSEG_BLOCK_INFO_INIT;
    int blk;

    if (!coll)
        return 0;
    if (!PULSEG_SUCCEEDED(pulseg_get_segment_info(coll, &si, seg_idx)))
        return 0;

    for (blk = 0; blk < si.num_blocks; ++blk)
    {
        if (!PULSEG_SUCCEEDED(pulseg_get_block_info(coll, &bi, seg_idx, blk)))
            continue;

        if (bi.has_grad[0] || bi.has_grad[1] || bi.has_grad[2])
            return 1;
    }

    return 0;
}

int pulseg_get_block_info(
    const pulseg_collection *coll,
    pulseg_block_info *info,
    int seg_idx,
    int blk_idx)
{
    int axis;

    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;

    info->duration_us = get_block_duration_us(coll, seg_idx, blk_idx);
    info->start_time_us = get_block_start_time_us(coll, seg_idx, blk_idx);

    /* Gradient (per axis) */
    for (axis = 0; axis < 3; ++axis)
    {
        info->has_grad[axis] = block_has_grad(coll, seg_idx, blk_idx, axis);
        info->grad_is_trapezoid[axis] =
            info->has_grad[axis] ? block_grad_is_trapezoid(coll, seg_idx, blk_idx, axis) : 0;
        info->grad_delay_us[axis] =
            info->has_grad[axis] ? get_grad_delay_us(coll, seg_idx, blk_idx, axis) : -1;
        info->grad_num_shots[axis] =
            info->has_grad[axis] ? get_grad_num_shots(coll, seg_idx, blk_idx, axis) : -1;
        info->grad_num_samples[axis] =
            info->has_grad[axis] ? get_grad_num_samples(coll, seg_idx, blk_idx, axis) : -1;
        info->grad_def_id[axis] =
            info->has_grad[axis] ? get_grad_def_id(coll, seg_idx, blk_idx, axis) : -1;
    }

    /* RF */
    info->has_rf = block_has_rf(coll, seg_idx, blk_idx);
    info->rf_delay_us = info->has_rf ? get_rf_delay_us(coll, seg_idx, blk_idx) : -1;
    info->rf_num_channels = info->has_rf ? get_rf_num_channels(coll, seg_idx, blk_idx) : -1;
    info->rf_num_samples = info->has_rf ? get_rf_num_samples(coll, seg_idx, blk_idx) : -1;
    info->rf_duration_us = info->has_rf ? get_rf_duration_us(coll, seg_idx, blk_idx) : -1;
    info->rf_is_complex = info->has_rf ? block_rf_is_complex(coll, seg_idx, blk_idx) : 0;
    info->rf_uniform_raster =
        info->has_rf ? block_rf_has_uniform_raster(coll, seg_idx, blk_idx) : 0;

    /* ADC */
    info->has_adc = block_has_adc(coll, seg_idx, blk_idx);
    info->adc_delay_us = info->has_adc ? get_adc_delay_us(coll, seg_idx, blk_idx) : -1;
    info->adc_def_id = info->has_adc ? get_adc_library_index(coll, seg_idx, blk_idx) : -1;

    /* Digital output */
    info->has_digitalout = block_has_digitalout(coll, seg_idx, blk_idx);
    info->digitalout_delay_us =
        info->has_digitalout ? get_digitalout_delay_us(coll, seg_idx, blk_idx) : -1;
    info->digitalout_duration_us =
        info->has_digitalout ? get_digitalout_duration_us(coll, seg_idx, blk_idx) : -1;
    info->digitalout_channel =
        info->has_digitalout ? get_digitalout_channel(coll, seg_idx, blk_idx) : -1;

    /* Flags */
    info->has_rotation = block_has_rotation(coll, seg_idx, blk_idx);
    info->norot_flag = block_has_norot(coll, seg_idx, blk_idx);
    info->nopos_flag = block_has_nopos(coll, seg_idx, blk_idx);

    /* Pure-delay block: no RF/gradient/ADC waveform AND no digital-output
     * trigger or rotation -- literally only a duration -- so it CAN be played
     * as a wait whose period is set per instance.  Excluding
     * digitalout/rotation keeps this in lock-step with the segment-dedup
     * delay-flex criterion (a trigger/rotation block must NOT be collapsed
     * onto a fixed-duration wait).
     *
     * is_variable_delay is only set when the duration ALSO actually differs
     * across scan-table instances (block_is_dynamic_delay).  A pure
     * delay whose duration is constant in every instance is "static": it
     * needs no per-instance period and no instruction inside the segment,
     * and is represented purely by its block position -- exactly like any
     * other fixed block. */
    info->is_variable_delay =
        (!info->has_grad[0] && !info->has_grad[1] && !info->has_grad[2] && !info->has_rf &&
         !info->has_adc && !info->has_digitalout && !info->has_rotation &&
         block_is_dynamic_delay(coll, seg_idx, blk_idx))
        ? 1
        : 0;

    /* Frozen at structure-build time, where the gradient shapes still exist:
     * scan loads no SHAPES section and could not re-derive this. */
    info->wave_points = 0;
    info->wave_start_us = 0.0f;
    info->wave_end_us = 0.0f;
    info->wave_axes = 0;
    {
        const pulseg_block_initial_state *st = block_initial_state(coll, seg_idx, blk_idx);
        if (st)
        {
            info->rf_grad_constant = st->rf_grad_constant;
            info->rf_grad_level[0] = st->rf_grad_level[0];
            info->rf_grad_level[1] = st->rf_grad_level[1];
            info->rf_grad_level[2] = st->rf_grad_level[2];
            info->wave_points = st->wave_points;
            info->wave_start_us = st->wave_start_us;
            info->wave_end_us = st->wave_end_us;
            info->wave_axes = st->wave_axes;
        }
    }

    return PULSEG_SUCCESS;
}

int pulseg_get_adc_def(const pulseg_collection *coll, pulseg_adc_def *def, int adc_idx)
{
    if (!coll || !def)
        return PULSEG_ERR_NULL_POINTER;

    def->dwell_ns = get_adc_dwell_ns(coll, adc_idx);
    def->num_samples = get_adc_num_samples(coll, adc_idx);

    return PULSEG_SUCCESS;
}

int pulseg_get_rf_shim_def(
    const pulseg_collection *coll,
    pulseg_rf_shim_def *def,
    int subseq_idx,
    int shim_idx)
{
    const pulseg_sequence_descriptor *desc;
    int i;
    const pulseg_rf_shim_definition *src;

    if (!coll || !def)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INDEX;

    desc = &coll->descriptors[subseq_idx];

    /* shim_idx is LOCAL to its subsequence (same convention as rf_id, gx_id, etc.).
     * Each subseq stores its own rf_shim_definitions[] starting at index 0. */
    if (shim_idx < 0 || shim_idx >= desc->num_rf_shims)
        return PULSEG_ERR_INDEX;

    src = &desc->rf_shim_definitions[shim_idx];
    def->num_channels = src->num_channels;
    for (i = 0; i < src->num_channels && i < PULSEG_MAX_RF_SHIM_CHANNELS; i++)
    {
        def->magnitudes[i] = src->magnitudes[i];
        def->phases[i] = src->phases[i];
    }
    return PULSEG_SUCCESS;
}

int pulseg_get_num_rf_shims(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INDEX;
    return coll->descriptors[subseq_idx].num_rf_shims;
}

/* ================================================================== */
/*  Unique-block and segment-block getters                            */
/* ================================================================== */

int pulseg_get_num_unique_blocks(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INDEX;
    return coll->descriptors[subseq_idx].num_unique_blocks;
}

int pulseg_get_num_unique_segments(const pulseg_collection *coll, int subseq_idx)
{
    if (!coll)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INDEX;
    return coll->descriptors[subseq_idx].num_unique_segments;
}

int pulseg_get_unique_block_id(const pulseg_collection *coll, int subseq_idx, int blk_def_idx)
{
    const pulseg_sequence_descriptor *desc;
    if (!coll)
        return PULSEG_ERR_NULL_POINTER;
    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return PULSEG_ERR_INDEX;
    desc = &coll->descriptors[subseq_idx];
    if (blk_def_idx < 0 || blk_def_idx >= desc->num_unique_blocks)
        return PULSEG_ERR_INDEX;
    /* base_blocks[].id is the 1-based .seq block index */
    return desc->base_blocks[blk_def_idx].id;
}

int pulseg_get_segment_block_def_indices(const pulseg_collection *coll, int *out_ids, int seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int local_seg, i;

    if (!coll || !out_ids)
        return PULSEG_ERR_NULL_POINTER;
    if (!resolve_segment(coll, &desc, &local_seg, seg_idx))
        return PULSEG_ERR_INDEX;

    seg = &desc->segment_definitions[local_seg];
    for (i = 0; i < seg->num_blocks; ++i)
        out_ids[i] = seg->unique_block_indices[i];
    return seg->num_blocks;
}

/* ================================================================== */
/*  Subsequence-local segment layout                                  */
/* ================================================================== */

/* Resolve subsequence-local segment local_seg_idx to its deduplicated
 * global segment id (same space as resolve_segment()'s seg_idx). Falls
 * back to the pre-dedup contiguous offset (identity map) when the
 * cross-subsequence remap has not been built. */
static int resolve_subseq_local_segment_global_id(
    const pulseg_collection *coll,
    int subseq_idx,
    int local_seg_idx)
{
    int offset;

    if (subseq_idx < 0 || subseq_idx >= coll->num_subsequences)
        return -1;
    if (local_seg_idx < 0 || local_seg_idx >= coll->descriptors[subseq_idx].num_unique_segments)
        return -1;

    offset = coll->subsequence_info[subseq_idx].segment_id_offset;
    if (coll->seg_local_to_global)
        return coll->seg_local_to_global[offset + local_seg_idx];
    return offset + local_seg_idx;
}

int pulseg_get_subseq_segment_layout(
    const pulseg_collection *coll,
    pulseg_segment_layout *info,
    int subseq_idx,
    int local_seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int global_id;

    if (!coll || !info)
        return PULSEG_ERR_NULL_POINTER;

    global_id = resolve_subseq_local_segment_global_id(coll, subseq_idx, local_seg_idx);
    if (global_id < 0)
        return PULSEG_ERR_INDEX;

    desc = &coll->descriptors[subseq_idx];
    seg = &desc->segment_definitions[local_seg_idx];

    info->global_index = global_id;
    info->num_blocks = seg->num_blocks;
    info->start_block = seg->start_block;
    info->max_energy_start_block = seg->max_energy_start_block;
    info->from_max_energy_instance =
        (seg->max_energy_start_block >= 0 && desc->exec_runs != NULL &&
         seg->max_energy_start_block + seg->num_blocks <= desc->exec_stream_len)
        ? 1
        : 0;

    return PULSEG_SUCCESS;
}

int pulseg_get_subseq_segment_block_indices(
    const pulseg_collection *coll,
    int *out_indices,
    int subseq_idx,
    int local_seg_idx)
{
    const pulseg_sequence_descriptor *desc;
    const pulseg_virtual_segment *seg;
    int global_id, from_exec, i, blk;

    if (!coll || !out_indices)
        return PULSEG_ERR_NULL_POINTER;

    global_id = resolve_subseq_local_segment_global_id(coll, subseq_idx, local_seg_idx);
    if (global_id < 0)
        return PULSEG_ERR_INDEX;

    desc = &coll->descriptors[subseq_idx];
    seg = &desc->segment_definitions[local_seg_idx];

    from_exec =
        (seg->max_energy_start_block >= 0 && desc->exec_runs != NULL &&
         seg->max_energy_start_block + seg->num_blocks <= desc->exec_stream_len);

    for (i = 0; i < seg->num_blocks; ++i)
    {
        blk = from_exec ? pulseg__exec_block_idx(desc, seg->max_energy_start_block + i)
                        : (seg->start_block + i);
        if (blk < 0 || blk >= desc->num_blocks)
            return 0;
        out_indices[i] = blk;
    }
    return seg->num_blocks;
}
