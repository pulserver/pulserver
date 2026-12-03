/**
 * @file structure.cpp
 * @brief Sequence structure: the repetition, segmentation, execution stream,
 *        and timing anchors.
 *
 * Turns a deduplicated block list into a playable structure: takes the
 * repetition pypulseqpp found, cuts it into virtual segments at zero-gradient
 * boundaries, tiles them over the execution stream, and derives the
 * per-segment RF isocenter / ADC k-zero anchors that frequency modulation,
 * the placement of control instructions and the trajectory all key off.
 */

#include <string.h>
#include <stdlib.h>
#include <math.h>

#include <vector>

/* The passes keep C linkage: the collection is assembled in C, which
 * calls them by the names pulseg_internal.h declares. */
extern "C"
{
#include "pulseg_internal.h"
#include "pulseg.h"
#include "pulseq_file.h"
}

/* ================================================================== */
/*  File-scope constants                                              */
/* ================================================================== */
/* How near rest the gradients must be where a boundary falls, when the caller
 * has stated nothing.  The grouping a machine states carries its own value --
 * see pulseg_grouping -- and this is what a machine that begins a unit by
 * setting its gradients asks for: generous enough to absorb the floating-point
 * noise of shape decompression, far below the smallest real non-zero gradient
 * boundary in practice (~4 600 Hz/m), and not a function of any runtime system
 * parameter, so a unit is the same on every machine that states the same rule. */
#define SEG_ZERO_GRAD_THRESHOLD_HZ_PER_M 100.0f

/* The rule a caller stated, or what a machine that sets its gradients wants. */
static float boundary_tolerance(const pulseg_opts *opts)
{
    if (!opts || opts->grouping.boundary_gradient_hz_per_m < 0.0f)
        return SEG_ZERO_GRAD_THRESHOLD_HZ_PER_M;
    return opts->grouping.boundary_gradient_hz_per_m;
}

/* ================================================================== */
/*  Tiny helpers                                                      */
/* ================================================================== */

/* True if the block at scan-table position scan_pos is an ADJUSTABLE pure
 * delay: no RF/grad/ADC (definition) AND no digital-output trigger or
 * non-identity rotation (table).  Matches pulseg_get_block_info()'s
 * is_variable_delay so the segment-dedup relaxation and the per-instance
 * period stay in lock-step (a trigger/rotation delay must NOT be collapsed onto
 * a fixed wait). */
static int is_adjustable_delay_at(
    const pulseg_sequence_descriptor *desc,
    const int *scan_block_idx,
    int scan_pos)
{
    int bt_idx;
    const pulseg_block_table_element *bt;

    if (scan_pos < 0 || scan_pos >= desc->exec_stream_len)
        return 0;
    bt_idx = scan_block_idx[scan_pos];
    if (bt_idx < 0 || bt_idx >= desc->num_blocks)
        return 0;
    bt = &desc->block_table[bt_idx];
    if (!pulseg__block_def_is_pure_delay(&desc->base_blocks[bt->id]))
        return 0;
    if (bt->digitalout_id != -1)
        return 0;
    if (bt->rotation_id != -1 && bt->rotation_id < desc->num_rotations &&
        !pulseg__is_identity3(desc->rotation_matrices[bt->rotation_id]))
        return 0;
    return 1;
}

/* Compare two expanded segments for dedup equality with pure-delay flex: a
 * position whose two blocks differ is still "equal" iff BOTH are adjustable
 * pure delays (played as waits whose period is set per instance), so
 * segments differing only in such a block's duration share one definition.
 * start_block here is a scan-table position (step 7 runs before it is
 * remapped to a block index). */
static int segs_delay_flex_equal(
    const pulseg_sequence_descriptor *desc,
    const int *scan_block_idx,
    const pulseg_virtual_segment *sa,
    const pulseg_virtual_segment *sb)
{
    int k;
    if (sa->num_blocks != sb->num_blocks)
        return 0;
    for (k = 0; k < sa->num_blocks; ++k)
    {
        if (sa->unique_block_indices[k] == sb->unique_block_indices[k])
            continue;
        if (is_adjustable_delay_at(desc, scan_block_idx, sa->start_block + k) &&
            is_adjustable_delay_at(desc, scan_block_idx, sb->start_block + k))
            continue;
        return 0;
    }
    return 1;
}

/* After strip_pure_delays_scan, pure delays are represented as one-block
 * segments whose block-table entry carries duration_us >= 0. */
static int is_single_pure_delay_segment_scan(
    const pulseg_virtual_segment *seg,
    const pulseg_block_table_element *bt,
    const int *scan_block_idx)
{
    int bt_idx;
    if (!seg || !bt || !scan_block_idx)
        return 0;
    if (seg->num_blocks != 1 || seg->start_block < 0)
        return 0;

    bt_idx = scan_block_idx[seg->start_block];
    return (bt_idx >= 0 && bt[bt_idx].duration_us >= 0) ? 1 : 0;
}

/* Two segments play the same pulses at every position and differ at most in
 * the readouts they digitise with, which split_segments_by_adc refines. */
static int segments_play_same_pulses(
    const pulseg_sequence_descriptor *desc,
    const pulseg_virtual_segment *sa,
    const pulseg_virtual_segment *sb)
{
    int i;

    if (!desc || !sa || !sb)
        return 0;
    if (sa->num_blocks != sb->num_blocks)
        return 0;

    for (i = 0; i < sa->num_blocks; ++i)
    {
        if (!pulseg__block_defs_play_same_pulses(
                desc,
                sa->unique_block_indices[i],
                sb->unique_block_indices[i]))
            return 0;
    }
    return 1;
}

/* Ceiling on the distinct pulse patterns one segment definition may carry.
 * Each one becomes a prepared segment on the scanner, so a sequence that plays
 * a pulse of its own on every repetition is refused rather than turned into a
 * segment table the size of the scan. */
#define SEG_MAX_PULSE_VARIANTS 64

/* The variant of segment @p s whose pulses are @p vec, or -1.  Variant s holds
 * the segment's own pulses; those split off it are the ones from @p num_seg on
 * whose var_seg is s, so a scan that plays every segment as segmented
 * compares one variant per repetition. */
static int pulse_variant(
    const int *var_vec,
    const int *var_seg,
    int nvar,
    int num_seg,
    int maxnb,
    int s,
    const int *vec,
    int nb)
{
    int v, b;

    for (v = s; v < nvar; v = (v == s) ? num_seg : v + 1)
    {
        if (v != s && var_seg[v] != s)
            continue;
        for (b = 0; b < nb; ++b)
            if (var_vec[v * maxnb + b] != vec[b])
                break;
        if (b == nb)
            return v;
    }
    return -1;
}

/* Split each segment definition by the pulses its repetitions play.
 *
 * A prepared segment position plays the RF and gradient definitions of the
 * block it is prepared from; an instance sets only their amplitudes, offsets,
 * rotation and gradient shape.  A repetition found by structure -- a pulse of
 * its own per shot, in blocks of one duration -- plays other definitions at the
 * same positions, so every set of definitions the repetitions of a segment
 * play becomes a segment of its own, prepared from a repetition that plays it.
 * Which readout a position digitises with is left to split_segments_by_adc.
 *
 * Runs on the tiled exec_stream_seg_id, like split_segments_by_adc, and leaves
 * the descriptor untouched when every repetition of a segment plays the
 * definitions it was segmented from. */
static int split_segments_by_pulses(pulseg_sequence_descriptor *desc, pulseg_diagnostic *diag)
{
    int num_seg, scan_len, num_defs, maxnb, n, b, nb, s, v, i, count;
    int nvar, cap, num_final;
    int *rows = NULL;
    int *first = NULL;
    int *pulses = NULL;
    int *vec = NULL;
    int *var_vec = NULL;
    int *var_seg = NULL;
    int *var_repr = NULL;
    int *var_final = NULL;
    pulseg_virtual_segment *grown = NULL;
    int result = PULSEG_SUCCESS;

    num_seg = desc->num_unique_segments;
    scan_len = desc->exec_stream_len;
    num_defs = desc->num_unique_blocks;
    if (num_seg <= 0 || scan_len <= 0 || num_defs <= 0 || !desc->exec_stream_seg_id ||
        !desc->exec_stream_block_idx)
        return PULSEG_SUCCESS;

    maxnb = 0;
    for (s = 0; s < num_seg; ++s)
        if (desc->segment_definitions[s].num_blocks > maxnb)
            maxnb = desc->segment_definitions[s].num_blocks;
    if (maxnb <= 0)
        return PULSEG_SUCCESS;

    /* Per block definition, the class of those that play the same pulses. */
    rows = (int *)PULSEG_ALLOC((size_t)num_defs * 6 * sizeof(int));
    first = (int *)PULSEG_ALLOC((size_t)num_defs * sizeof(int));
    pulses = (int *)PULSEG_ALLOC((size_t)num_defs * sizeof(int));
    cap = 2 * num_seg;
    vec = (int *)PULSEG_ALLOC((size_t)maxnb * sizeof(int));
    var_vec = (int *)PULSEG_ALLOC((size_t)cap * (size_t)maxnb * sizeof(int));
    var_seg = (int *)PULSEG_ALLOC((size_t)cap * sizeof(int));
    var_repr = (int *)PULSEG_ALLOC((size_t)cap * sizeof(int));
    var_final = (int *)PULSEG_ALLOC((size_t)cap * sizeof(int));
    if (!rows || !first || !pulses || !vec || !var_vec || !var_seg || !var_repr || !var_final)
    {
        result = PULSEG_ERR_ALLOC_FAILED;
        goto done;
    }
    for (i = 0; i < num_defs; ++i)
    {
        const pulseg_base_block *bdef = &desc->base_blocks[i];
        rows[i * 6 + 0] = bdef->duration_us;
        rows[i * 6 + 1] = bdef->rf_id;
        rows[i * 6 + 2] = bdef->gx_id;
        rows[i * 6 + 3] = bdef->gy_id;
        rows[i * 6 + 4] = bdef->gz_id;
        rows[i * 6 + 5] = bdef->adc_id >= 0;
    }
    if (pulseg__deduplicate_int_rows(first, pulses, rows, num_defs, 6) <= 0)
    {
        result = PULSEG_ERR_ALLOC_FAILED;
        goto done;
    }

    /* Each definition's own pulses come first and keep its id. */
    for (s = 0; s < num_seg; ++s)
    {
        const pulseg_virtual_segment *seg = &desc->segment_definitions[s];
        var_seg[s] = s;
        var_repr[s] = -1;
        var_final[s] = s;
        for (b = 0; b < seg->num_blocks; ++b)
            var_vec[s * maxnb + b] = pulses[seg->unique_block_indices[b]];
    }
    nvar = num_seg;
    num_final = num_seg;

    /* Pass 1: the distinct pulses each definition is played with. */
    for (n = 0; n < scan_len; /* advance inside */)
    {
        s = desc->exec_stream_seg_id[n];
        if (s < 0 || s >= num_seg)
        {
            ++n;
            continue;
        }
        nb = desc->segment_definitions[s].num_blocks;
        if (nb <= 0 || n + nb > scan_len)
        {
            ++n;
            continue;
        }
        for (b = 1; b < nb; ++b)
            if (desc->exec_stream_seg_id[n + b] != s)
                break;
        if (b < nb)
        {
            ++n;
            continue;
        }

        for (b = 0; b < nb; ++b)
            vec[b] = pulses[desc->block_table[desc->exec_stream_block_idx[n + b]].id];

        if (pulse_variant(var_vec, var_seg, nvar, num_seg, maxnb, s, vec, nb) < 0)
        {
            count = 1;
            for (v = num_seg; v < nvar; ++v)
                if (var_seg[v] == s)
                    ++count;
            if (count >= SEG_MAX_PULSE_VARIANTS)
            {
                pulseg__diag_printf(
                    diag,
                    " segment %d is played with more than %d distinct pulse patterns",
                    s,
                    SEG_MAX_PULSE_VARIANTS);
                result = PULSEG_ERR_SEG_TOO_MANY_PULSE_VARIANTS;
                goto done;
            }
            if (nvar == cap)
            {
                int newcap = cap * 2;
                int *g_vec = (int *)PULSEG_ALLOC((size_t)newcap * (size_t)maxnb * sizeof(int));
                int *g_seg = (int *)PULSEG_ALLOC((size_t)newcap * sizeof(int));
                int *g_repr = (int *)PULSEG_ALLOC((size_t)newcap * sizeof(int));
                int *g_final = (int *)PULSEG_ALLOC((size_t)newcap * sizeof(int));
                if (!g_vec || !g_seg || !g_repr || !g_final)
                {
                    if (g_vec)
                        PULSEG_FREE(g_vec);
                    if (g_seg)
                        PULSEG_FREE(g_seg);
                    if (g_repr)
                        PULSEG_FREE(g_repr);
                    if (g_final)
                        PULSEG_FREE(g_final);
                    result = PULSEG_ERR_ALLOC_FAILED;
                    goto done;
                }
                memcpy(g_vec, var_vec, (size_t)cap * (size_t)maxnb * sizeof(int));
                memcpy(g_seg, var_seg, (size_t)cap * sizeof(int));
                memcpy(g_repr, var_repr, (size_t)cap * sizeof(int));
                memcpy(g_final, var_final, (size_t)cap * sizeof(int));
                PULSEG_FREE(var_vec);
                PULSEG_FREE(var_seg);
                PULSEG_FREE(var_repr);
                PULSEG_FREE(var_final);
                var_vec = g_vec;
                var_seg = g_seg;
                var_repr = g_repr;
                var_final = g_final;
                cap = newcap;
            }
            var_seg[nvar] = s;
            var_repr[nvar] = n;
            var_final[nvar] = num_final++;
            for (b = 0; b < nb; ++b)
                var_vec[nvar * maxnb + b] = vec[b];
            ++nvar;
        }
        n += nb;
    }

    if (num_final == num_seg)
        goto done;

    /* Materialise the extra definitions, each prepared from a repetition that
     * plays its pulses. */
    grown =
        (pulseg_virtual_segment *)PULSEG_ALLOC((size_t)num_final * sizeof(pulseg_virtual_segment));
    if (!grown)
    {
        result = PULSEG_ERR_ALLOC_FAILED;
        goto done;
    }
    for (i = 0; i < num_seg; ++i)
        grown[i] = desc->segment_definitions[i];
    for (i = num_seg; i < num_final; ++i)
    {
        pulseg_virtual_segment blank = PULSEG_VIRTUAL_SEGMENT_INIT;
        grown[i] = blank;
    }
    PULSEG_FREE(desc->segment_definitions);
    desc->segment_definitions = grown;
    desc->num_unique_segments = num_final;
    grown = NULL;

    for (v = num_seg; v < nvar; ++v)
    {
        pulseg_virtual_segment *made = &desc->segment_definitions[var_final[v]];
        const pulseg_virtual_segment *base = &desc->segment_definitions[var_seg[v]];
        nb = base->num_blocks;
        made->start_block = desc->exec_stream_block_idx[var_repr[v]];
        made->num_blocks = nb;
        made->is_nav = base->is_nav;
        made->trigger_id = -1;
        made->max_energy_start_block = -1;
        made->unique_block_indices = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->has_digitalout = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->has_rotation = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->norot_flag = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->nopos_flag = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->has_adc = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->is_dynamic_delay = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
        made->initial_states = (pulseg_block_initial_state *)PULSEG_ALLOC(
            (size_t)nb * sizeof(pulseg_block_initial_state));
        if (!made->unique_block_indices || !made->has_digitalout || !made->has_rotation ||
            !made->norot_flag || !made->nopos_flag || !made->has_adc ||
            !made->is_dynamic_delay || !made->initial_states)
        {
            result = PULSEG_ERR_ALLOC_FAILED;
            goto done;
        }
        for (b = 0; b < nb; ++b)
        {
            pulseg_block_initial_state init = PULSEG_BLOCK_INITIAL_STATE_INIT;
            made->unique_block_indices[b] =
                desc->block_table[desc->exec_stream_block_idx[var_repr[v] + b]].id;
            made->has_digitalout[b] = 0;
            made->has_rotation[b] = 0;
            made->norot_flag[b] = 0;
            made->nopos_flag[b] = 0;
            made->has_adc[b] = 0;
            made->is_dynamic_delay[b] = 0;
            made->initial_states[b] = init;
        }
    }

    /* Pass 2: point every repetition at the definition it actually plays. */
    for (n = 0; n < scan_len; /* advance inside */)
    {
        s = desc->exec_stream_seg_id[n];
        if (s < 0 || s >= num_seg)
        {
            ++n;
            continue;
        }
        nb = desc->segment_definitions[s].num_blocks;
        if (nb <= 0 || n + nb > scan_len)
        {
            ++n;
            continue;
        }
        for (b = 1; b < nb; ++b)
            if (desc->exec_stream_seg_id[n + b] != s)
                break;
        if (b < nb)
        {
            ++n;
            continue;
        }

        for (b = 0; b < nb; ++b)
            vec[b] = pulses[desc->block_table[desc->exec_stream_block_idx[n + b]].id];
        v = pulse_variant(var_vec, var_seg, nvar, num_seg, maxnb, s, vec, nb);
        if (v >= 0 && var_final[v] != s)
            for (b = 0; b < nb; ++b)
                desc->exec_stream_seg_id[n + b] = var_final[v];
        n += nb;
    }

done:
    if (var_final)
        PULSEG_FREE(var_final);
    if (var_repr)
        PULSEG_FREE(var_repr);
    if (var_seg)
        PULSEG_FREE(var_seg);
    if (var_vec)
        PULSEG_FREE(var_vec);
    if (vec)
        PULSEG_FREE(vec);
    if (pulses)
        PULSEG_FREE(pulses);
    if (first)
        PULSEG_FREE(first);
    if (rows)
        PULSEG_FREE(rows);
    return result;
}

/* Ceiling on the distinct readout patterns one segment definition may carry.
 * Each one becomes a prepared segment on the scanner, so a sequence that
 * digitises differently on every repetition is refused rather than turned
 * into a segment table the size of the scan. */
#define SEG_MAX_ADC_VARIANTS 64

/* Split each segment definition by the readouts its repetitions play.
 *
 * A prepared segment binds one receive filter to each of its block positions,
 * so repetitions of one definition that digitise with different ADC
 * definitions would all be acquired through the first one's filter chain.
 * Segmentation recognises a block by WHETHER it acquires, not by which
 * readout it acquires with -- that is what keeps a dummy shot on the
 * definition it stands in for -- and this pass refines that result by the
 * readouts each repetition actually carries.
 *
 * It runs on the tiled exec_stream_seg_id, because which readout a repetition
 * plays is a property of that repetition and the canonical-TR assignment the
 * stream is tiled from cannot express it.
 *
 * A repetition that leaves a readout out joins any variant agreeing on the
 * readouts it does play: it acquires nothing there, so none of that variant's
 * filters is used for it.
 *
 * Leaves the descriptor untouched when every definition carries one pattern,
 * which is every sequence with one ADC structure per block position. */
static int split_segments_by_adc(pulseg_sequence_descriptor *desc, pulseg_diagnostic *diag)
{
    int num_seg, scan_len, maxnb, n, b, nb, s, v, i, w;
    int nvar, cap, num_final;
    int *vec = NULL;
    int *var_vec = NULL;
    int *var_seg = NULL;
    int *var_repr = NULL;
    int *var_final = NULL;
    int *seg_first = NULL;
    int *seg_split = NULL;
    int *any_acq = NULL;
    pulseg_virtual_segment *grown = NULL;
    int result = PULSEG_SUCCESS;

    num_seg = desc->num_unique_segments;
    scan_len = desc->exec_stream_len;
    if (num_seg <= 0 || scan_len <= 0 || !desc->exec_stream_seg_id ||
        !desc->exec_stream_block_idx || desc->num_unique_adcs <= 1)
        return PULSEG_SUCCESS;

    maxnb = 0;
    for (s = 0; s < num_seg; ++s)
        if (desc->segment_definitions[s].num_blocks > maxnb)
            maxnb = desc->segment_definitions[s].num_blocks;
    if (maxnb <= 0)
        return PULSEG_SUCCESS;

    cap = 2 * num_seg;
    vec = (int *)PULSEG_ALLOC((size_t)maxnb * sizeof(int));
    var_vec = (int *)PULSEG_ALLOC((size_t)cap * (size_t)maxnb * sizeof(int));
    var_seg = (int *)PULSEG_ALLOC((size_t)cap * sizeof(int));
    var_repr = (int *)PULSEG_ALLOC((size_t)cap * sizeof(int));
    var_final = (int *)PULSEG_ALLOC((size_t)cap * sizeof(int));
    seg_first = (int *)PULSEG_ALLOC((size_t)num_seg * sizeof(int));
    seg_split = (int *)PULSEG_ALLOC((size_t)num_seg * sizeof(int));
    any_acq = (int *)PULSEG_ALLOC((size_t)num_seg * (size_t)maxnb * sizeof(int));
    if (!vec || !var_vec || !var_seg || !var_repr || !var_final || !seg_first || !seg_split ||
        !any_acq)
    {
        result = PULSEG_ERR_ALLOC_FAILED;
        goto done;
    }
    for (i = 0; i < num_seg * maxnb; ++i)
        any_acq[i] = 0;
    nvar = 0;

    /* Pass 1: the distinct readout patterns each definition is played with. */
    for (n = 0; n < scan_len; /* advance inside */)
    {
        s = desc->exec_stream_seg_id[n];
        if (s < 0 || s >= num_seg)
        {
            ++n;
            continue;
        }
        nb = desc->segment_definitions[s].num_blocks;
        if (nb <= 0 || n + nb > scan_len)
        {
            ++n;
            continue;
        }
        for (b = 1; b < nb; ++b)
            if (desc->exec_stream_seg_id[n + b] != s)
                break;
        if (b < nb)
        {
            ++n;
            continue;
        }

        for (b = 0; b < nb; ++b)
        {
            const pulseg_block_table_element *bte =
                &desc->block_table[desc->exec_stream_block_idx[n + b]];
            vec[b] = (bte->adc_id >= 0) ? desc->base_blocks[bte->id].adc_id : -1;
            if (vec[b] >= 0)
                any_acq[s * maxnb + b] = 1;
        }

        for (v = 0; v < nvar; ++v)
        {
            if (var_seg[v] != s)
                continue;
            for (b = 0; b < nb; ++b)
                if (var_vec[v * maxnb + b] != vec[b])
                    break;
            if (b == nb)
                break;
        }
        if (v == nvar)
        {
            int count = 0;
            for (i = 0; i < nvar; ++i)
                if (var_seg[i] == s)
                    ++count;
            if (count >= SEG_MAX_ADC_VARIANTS)
            {
                pulseg__diag_printf(
                    diag,
                    " segment %d is played with more than %d distinct readout patterns",
                    s,
                    SEG_MAX_ADC_VARIANTS);
                result = PULSEG_ERR_SEG_TOO_MANY_ADC_VARIANTS;
                goto done;
            }
            if (nvar == cap)
            {
                int newcap = cap * 2;
                int *g_vec = (int *)PULSEG_ALLOC((size_t)newcap * (size_t)maxnb * sizeof(int));
                int *g_seg = (int *)PULSEG_ALLOC((size_t)newcap * sizeof(int));
                int *g_repr = (int *)PULSEG_ALLOC((size_t)newcap * sizeof(int));
                int *g_final = (int *)PULSEG_ALLOC((size_t)newcap * sizeof(int));
                if (!g_vec || !g_seg || !g_repr || !g_final)
                {
                    if (g_vec)
                        PULSEG_FREE(g_vec);
                    if (g_seg)
                        PULSEG_FREE(g_seg);
                    if (g_repr)
                        PULSEG_FREE(g_repr);
                    if (g_final)
                        PULSEG_FREE(g_final);
                    result = PULSEG_ERR_ALLOC_FAILED;
                    goto done;
                }
                memcpy(g_vec, var_vec, (size_t)cap * (size_t)maxnb * sizeof(int));
                memcpy(g_seg, var_seg, (size_t)cap * sizeof(int));
                memcpy(g_repr, var_repr, (size_t)cap * sizeof(int));
                PULSEG_FREE(var_vec);
                PULSEG_FREE(var_seg);
                PULSEG_FREE(var_repr);
                PULSEG_FREE(var_final);
                var_vec = g_vec;
                var_seg = g_seg;
                var_repr = g_repr;
                var_final = g_final;
                cap = newcap;
            }
            var_seg[nvar] = s;
            var_repr[nvar] = n;
            for (b = 0; b < nb; ++b)
                var_vec[nvar * maxnb + b] = vec[b];
            ++nvar;
        }
        n += nb;
    }

    /* Assign final ids.  A pattern that acquires wherever its definition ever
     * acquires stands on its own; one that leaves a readout out joins the
     * first such pattern it agrees with. */
    for (s = 0; s < num_seg; ++s)
        seg_first[s] = -1;
    num_final = num_seg;
    for (v = 0; v < nvar; ++v)
        var_final[v] = -1;

    for (v = 0; v < nvar; ++v)
    {
        int complete = 1;
        s = var_seg[v];
        nb = desc->segment_definitions[s].num_blocks;
        for (b = 0; b < nb; ++b)
        {
            if (any_acq[s * maxnb + b] && var_vec[v * maxnb + b] < 0)
            {
                complete = 0;
                break;
            }
        }
        if (!complete)
            continue;
        if (seg_first[s] < 0)
        {
            seg_first[s] = v;
            var_final[v] = s;
        }
        else
            var_final[v] = num_final++;
    }

    for (v = 0; v < nvar; ++v)
    {
        if (var_final[v] >= 0)
            continue;
        s = var_seg[v];
        nb = desc->segment_definitions[s].num_blocks;
        for (w = 0; w < nvar; ++w)
        {
            if (var_seg[w] != s || var_final[w] < 0)
                continue;
            for (b = 0; b < nb; ++b)
                if (var_vec[v * maxnb + b] >= 0 && var_vec[v * maxnb + b] != var_vec[w * maxnb + b])
                    break;
            if (b == nb)
                break;
        }
        if (w < nvar)
            var_final[v] = var_final[w];
        else if (seg_first[s] < 0)
        {
            seg_first[s] = v;
            var_final[v] = s;
        }
        else
            var_final[v] = num_final++;
    }

    if (num_final == num_seg)
        goto done;

    /* Which definitions gained variants: the rest keep the block indices
     * segmentation gave them. */
    for (s = 0; s < num_seg; ++s)
        seg_split[s] = 0;
    for (v = 0; v < nvar; ++v)
        if (var_final[v] != var_seg[v])
            seg_split[var_seg[v]] = 1;

    /* Materialise the extra definitions, each a copy of the one it refines
     * with its own readouts at the positions that acquire. */
    grown =
        (pulseg_virtual_segment *)PULSEG_ALLOC((size_t)num_final * sizeof(pulseg_virtual_segment));
    if (!grown)
    {
        result = PULSEG_ERR_ALLOC_FAILED;
        goto done;
    }
    for (i = 0; i < num_seg; ++i)
        grown[i] = desc->segment_definitions[i];
    for (i = num_seg; i < num_final; ++i)
    {
        pulseg_virtual_segment blank = PULSEG_VIRTUAL_SEGMENT_INIT;
        grown[i] = blank;
    }

    for (v = 0; v < nvar; ++v)
    {
        int f = var_final[v];
        s = var_seg[v];
        nb = desc->segment_definitions[s].num_blocks;
        if (f >= num_seg)
        {
            grown[f] = grown[s];
            /* Owned by the definition this one refines until replaced below;
             * NULL first so a failed allocation cannot leave an alias to free
             * twice. */
            grown[f].unique_block_indices = NULL;
            grown[f].has_digitalout = NULL;
            grown[f].has_rotation = NULL;
            grown[f].norot_flag = NULL;
            grown[f].nopos_flag = NULL;
            grown[f].has_adc = NULL;
            grown[f].is_dynamic_delay = NULL;
            grown[f].initial_states = NULL;
            grown[f].unique_block_indices = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].has_digitalout = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].has_rotation = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].norot_flag = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].nopos_flag = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].has_adc = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].is_dynamic_delay = (int *)PULSEG_ALLOC((size_t)nb * sizeof(int));
            grown[f].initial_states = (pulseg_block_initial_state *)PULSEG_ALLOC(
                (size_t)nb * sizeof(pulseg_block_initial_state));
            grown[f].timing.num_rf_anchors = 0;
            grown[f].timing.rf_anchors = NULL;
            grown[f].timing.num_adc_anchors = 0;
            grown[f].timing.adc_anchors = NULL;
            if (!grown[f].unique_block_indices || !grown[f].has_digitalout ||
                !grown[f].has_rotation || !grown[f].norot_flag || !grown[f].nopos_flag ||
                !grown[f].has_adc || !grown[f].is_dynamic_delay || !grown[f].initial_states)
            {
                desc->segment_definitions = grown;
                desc->num_unique_segments = num_final;
                result = PULSEG_ERR_ALLOC_FAILED;
                goto done;
            }
            for (b = 0; b < nb; ++b)
            {
                pulseg_block_initial_state init = PULSEG_BLOCK_INITIAL_STATE_INIT;
                grown[f].unique_block_indices[b] = grown[s].unique_block_indices[b];
                grown[f].has_digitalout[b] = 0;
                grown[f].has_rotation[b] = 0;
                grown[f].norot_flag[b] = 0;
                grown[f].nopos_flag[b] = 0;
                grown[f].has_adc[b] = 0;
                grown[f].is_dynamic_delay[b] = 0;
                grown[f].initial_states[b] = init;
            }
            grown[f].trigger_id = -1;
            grown[f].max_energy_start_block = -1;
        }
        /* The block definition a position resolves through is what carries the
         * readout to pulseg_get_block_info, so take it from a repetition that
         * plays this pattern. */
        if (!seg_split[s])
            continue;
        for (b = 0; b < nb; ++b)
        {
            if (var_vec[v * maxnb + b] < 0)
                continue;
            grown[f].unique_block_indices[b] =
                desc->block_table[desc->exec_stream_block_idx[var_repr[v] + b]].id;
        }
    }

    PULSEG_FREE(desc->segment_definitions);
    desc->segment_definitions = grown;
    grown = NULL;
    desc->num_unique_segments = num_final;

    /* Pass 2: point every repetition at the definition it actually plays. */
    for (n = 0; n < scan_len; /* advance inside */)
    {
        s = desc->exec_stream_seg_id[n];
        if (s < 0 || s >= num_seg)
        {
            ++n;
            continue;
        }
        nb = desc->segment_definitions[s].num_blocks;
        if (nb <= 0 || n + nb > scan_len)
        {
            ++n;
            continue;
        }
        for (b = 1; b < nb; ++b)
            if (desc->exec_stream_seg_id[n + b] != s)
                break;
        if (b < nb)
        {
            ++n;
            continue;
        }

        for (b = 0; b < nb; ++b)
        {
            const pulseg_block_table_element *bte =
                &desc->block_table[desc->exec_stream_block_idx[n + b]];
            vec[b] = (bte->adc_id >= 0) ? desc->base_blocks[bte->id].adc_id : -1;
        }
        for (v = 0; v < nvar; ++v)
        {
            if (var_seg[v] != s)
                continue;
            for (b = 0; b < nb; ++b)
                if (var_vec[v * maxnb + b] != vec[b])
                    break;
            if (b == nb)
                break;
        }
        if (v < nvar && var_final[v] != s)
            for (b = 0; b < nb; ++b)
                desc->exec_stream_seg_id[n + b] = var_final[v];
        n += nb;
    }

done:
    if (grown)
        PULSEG_FREE(grown);
    if (any_acq)
        PULSEG_FREE(any_acq);
    if (seg_split)
        PULSEG_FREE(seg_split);
    if (seg_first)
        PULSEG_FREE(seg_first);
    if (var_final)
        PULSEG_FREE(var_final);
    if (var_repr)
        PULSEG_FREE(var_repr);
    if (var_seg)
        PULSEG_FREE(var_seg);
    if (var_vec)
        PULSEG_FREE(var_vec);
    if (vec)
        PULSEG_FREE(vec);
    return result;
}

/* ================================================================== */
/*  build_exec_stream                                                  */
/* ================================================================== */

/*
 * Build the scan table: the block table in table order, as a flat array.
 *
 * Each entry stores the block_table index.
 * seg_id column is initialised to -1 (filled later by segment detection).
 */

static int build_exec_runs(pulseg_sequence_descriptor *desc);

int pulseg__build_exec_stream(pulseg_sequence_descriptor *desc, pulseg_diagnostic *diag)
{
    pulseg_diagnostic local_diag;
    int blk, count;

    if (!diag)
    {
        pulseg_diagnostic_init(&local_diag);
        diag = &local_diag;
    }
    else
        pulseg_diagnostic_init(diag);

    if (!desc)
    {
        diag->code = PULSEG_ERR_NULL_POINTER;
        return diag->code;
    }
    count = desc->num_blocks;

    desc->exec_stream_len = count;
    desc->exec_stream_block_idx = (int *)PULSEG_ALLOC((size_t)count * sizeof(int));
    desc->exec_stream_seg_id = (int *)PULSEG_ALLOC((size_t)count * sizeof(int));
    if (!desc->exec_stream_block_idx || !desc->exec_stream_seg_id)
    {
        if (desc->exec_stream_block_idx)
        {
            PULSEG_FREE(desc->exec_stream_block_idx);
            desc->exec_stream_block_idx = NULL;
        }
        if (desc->exec_stream_seg_id)
        {
            PULSEG_FREE(desc->exec_stream_seg_id);
            desc->exec_stream_seg_id = NULL;
        }
        desc->exec_stream_len = 0;
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        return diag->code;
    }

    for (blk = 0; blk < count; ++blk)
    {
        desc->exec_stream_block_idx[blk] = blk;
        desc->exec_stream_seg_id[blk] = -1;
    }

    /* Compact mirror of the arrays just filled. */
    {
        int rc = build_exec_runs(desc);
        if (PULSEG_FAILED(rc))
        {
            diag->code = rc;
            return rc;
        }
    }

    diag->code = PULSEG_SUCCESS;
    return PULSEG_SUCCESS;
}

/* Build exec_runs[] from the same loop structure build_exec_stream uses,
 * plus the seg_id run-length encoding.  Returns PULSEG_SUCCESS or an
 * allocation error; the caller keeps the expanded arrays alive so
 * pulseg__verify_exec_runs can cross-check the two. */
static int build_exec_runs(pulseg_sequence_descriptor *desc)
{
    int n, cap, count;
    pulseg_exec_run *runs;

    if (!desc || desc->exec_stream_len <= 0)
        return PULSEG_SUCCESS;

    /* A new run starts whenever the block index is not contiguous with the
     * previous position. */
    cap = 8;
    runs = (pulseg_exec_run *)PULSEG_ALLOC((size_t)cap * sizeof(pulseg_exec_run));
    if (!runs)
        return PULSEG_ERR_ALLOC_FAILED;
    count = 0;

    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        int b = desc->exec_stream_block_idx[n];
        int extend = 0;

        if (count > 0)
        {
            pulseg_exec_run *last = &runs[count - 1];
            extend = (last->block_start + last->length == b);
        }
        if (extend)
        {
            ++runs[count - 1].length;
            continue;
        }
        if (count == cap)
        {
            pulseg_exec_run *grown;
            int newcap = cap * 2;
            grown = (pulseg_exec_run *)PULSEG_ALLOC((size_t)newcap * sizeof(pulseg_exec_run));
            if (!grown)
            {
                PULSEG_FREE(runs);
                return PULSEG_ERR_ALLOC_FAILED;
            }
            memcpy(grown, runs, (size_t)cap * sizeof(pulseg_exec_run));
            PULSEG_FREE(runs);
            runs = grown;
            cap = newcap;
        }
        runs[count].emit_start = n;
        runs[count].block_start = b;
        runs[count].length = 1;
        ++count;
    }

    if (desc->exec_runs)
        PULSEG_FREE(desc->exec_runs);
    desc->exec_runs = runs;
    desc->exec_run_hint = 0;
    desc->num_exec_runs = count;
    return PULSEG_SUCCESS;
}

/* Run-length encode exec_stream_seg_id. Separate from build_exec_runs
 * because seg_id is only assigned later, by
 * pulseg__get_exec_stream_segments. */
/* Is seg_id[n] == seg_id[n % period] for every position? Verified against
 * the real data -- nothing about TR topology is taken on faith. */
static int seg_period_holds(const pulseg_sequence_descriptor *desc, int period)
{
    int n, len = desc->exec_stream_len;
    const int *v = desc->exec_stream_seg_id;

    if (period <= 0 || period >= len)
        return 0;
    for (n = period; n < len; ++n)
        if (v[n] != v[n - period])
            return 0;
    return 1;
}

/* ================================================================== */
/*  Per-position variable-gradient flags                              */
/* ================================================================== */

/**
 * For each (position, axis) within the canonical TR, whether the gradient
 * amplitude varies across TR instances -- what pulseg_get_block_info()
 * reports as gx_variable, gy_variable and gz_variable.
 *
 * The amplitude of the first TR instance holding a gradient at (pos, axis)
 * is the reference; any later instance that differs raises the flag.
 */
int pulseg__compute_variable_grad_flags(pulseg_sequence_descriptor *desc)
{
    int tr_size, n, pos, si, raw_id, tr_pos;
    const pulseg_block_table_element *bte;
    const pulseg_grad_table_element *gte;

    if (!desc)
        return PULSEG_ERR_NULL_POINTER;

    tr_size = desc->tr_descriptor.tr_size;

    /* free any prior allocation */
    if (desc->variable_grad_flags)
    {
        PULSEG_FREE(desc->variable_grad_flags);
        desc->variable_grad_flags = NULL;
    }

    if (tr_size <= 0 || desc->exec_stream_len <= 0)
        return PULSEG_SUCCESS;

    n = tr_size * 3;
    desc->variable_grad_flags = (int *)PULSEG_ALLOC((size_t)n * sizeof(int));
    if (!desc->variable_grad_flags)
        return PULSEG_ERR_ALLOC_FAILED;
    for (pos = 0; pos < n; ++pos)
        desc->variable_grad_flags[pos] = 0;

    {
        /* Per-position tracking arrays (stack-allocated for tr_size <= 64,
         * heap otherwise).  For typical sequences tr_size is small (< 32). */
        float fa[3 * 64]; /* first_amp[pos*3 + axis] */
        int sv[3 * 64];   /* seen[pos*3 + axis]      */
        float *pfa = fa;
        int *psv = sv;
        int heap = 0;

        if (tr_size > 64)
        {
            pfa = (float *)PULSEG_ALLOC((size_t)(tr_size * 3) * sizeof(float));
            psv = (int *)PULSEG_ALLOC((size_t)(tr_size * 3) * sizeof(int));
            if (!pfa || !psv)
            {
                PULSEG_FREE(pfa);
                PULSEG_FREE(psv);
                PULSEG_FREE(desc->variable_grad_flags);
                desc->variable_grad_flags = NULL;
                return PULSEG_ERR_ALLOC_FAILED;
            }
            heap = 1;
        }

        for (pos = 0; pos < tr_size * 3; ++pos)
        {
            pfa[pos] = 0.0f;
            psv[pos] = 0;
        }

        /* Walk the scan pulseg__exec_tr_start(table, si) == 1 marks the first
         * block of a new TR; we use this to reset the within-TR position.
         * This uses the full expanded scan table rather than the deduplicated
         * block table, so that per-TR gradient amplitude variation (e.g. phase
         * encoding steps) is correctly detected even after deduplication. */
        tr_pos = 0;
        for (si = 0; si < desc->exec_stream_len; ++si)
        {
            /* Reset position counter at the start of each new TR */
            if (pulseg__exec_tr_start(desc, si))
                tr_pos = 0;

            {
                int bt_idx = pulseg__exec_block_idx(desc, si);
                if (tr_pos < tr_size && bt_idx >= 0 && bt_idx < desc->num_blocks)
                {
                    int axis;
                    int raw_ids[3];
                    bte = &desc->block_table[bt_idx];
                    raw_ids[0] = bte->gx_id;
                    raw_ids[1] = bte->gy_id;
                    raw_ids[2] = bte->gz_id;

                    for (axis = 0; axis < 3; ++axis)
                    {
                        raw_id = raw_ids[axis];
                        if (raw_id >= 0 && raw_id < desc->grad_table_size)
                        {
                            int idx = tr_pos * 3 + axis;
                            gte = &desc->grad_table[raw_id];
                            if (!psv[idx])
                            {
                                pfa[idx] = gte->amplitude;
                                psv[idx] = 1;
                            }
                            else if (gte->amplitude != pfa[idx])
                            {
                                desc->variable_grad_flags[tr_pos * 3 + axis] = 1;
                            }
                        }
                    }
                }
            }

            tr_pos++;
            if (tr_pos >= tr_size)
                tr_pos = 0;
        }

        if (heap)
        {
            PULSEG_FREE(pfa);
            PULSEG_FREE(psv);
        }
    }

    return PULSEG_SUCCESS;
}

/* The frequency offsets one TR position plays: their count, sum and range. */
struct RfFreqSpread
{
    long count = 0;
    double sum = 0.0;
    float lo = 0.0f;
    float hi = 0.0f;

    void add(float f)
    {
        if (count == 0 || f < lo)
            lo = f;
        if (count == 0 || f > hi)
            hi = f;
        sum += (double)f;
        ++count;
    }
};

/* The RF frequency offset execution-stream entry @p si plays, in *freq_hz;
 * 0 where it plays no RF or plays it at zero amplitude. */
static int played_rf_freq(const pulseg_sequence_descriptor *desc, int si, float *freq_hz)
{
    const int bt = pulseg__exec_block_idx(desc, si);
    const pulseg_rf_table_element *rf;

    if (bt < 0 || bt >= desc->num_blocks)
        return 0;
    if (desc->block_table[bt].rf_id < 0 || desc->block_table[bt].rf_id >= desc->rf_table_size)
        return 0;
    rf = &desc->rf_table[desc->block_table[bt].rf_id];
    if (rf->amplitude == 0.0f)
        return 0;
    *freq_hz = rf->freq_offset;
    return 1;
}

static void free_rf_freq_flags(pulseg_sequence_descriptor *desc)
{
    PULSEG_FREE(desc->rf_freq_variable);
    PULSEG_FREE(desc->rf_freq_mean_hz);
    desc->rf_freq_variable = NULL;
    desc->rf_freq_mean_hz = NULL;
}

/**
 * For each position within the canonical TR, whether the RF frequency offset
 * varies across TR instances, and its mean -- what the block instance reports
 * as rf_freq_variable and rf_freq_mean_hz.
 *
 * Positions follow pulseg__compute_variable_grad_flags: the TR is anchored at
 * the first block, so every block of the execution stream has a position, a
 * last TR cut short included, and a sequence with no repetition is one TR,
 * each of whose positions has one instance.  Only instances that play RF at
 * a nonzero amplitude count.  The offsets are the converted ones, the
 * field-of-view offset included, so the mean of a slice stack is the centre
 * of the positioned stack.
 */
int pulseg__compute_rf_freq_flags(pulseg_sequence_descriptor *desc)
{
    int tr_size, si, pos, tr_pos;
    float f;

    if (!desc)
        return PULSEG_ERR_NULL_POINTER;

    free_rf_freq_flags(desc);
    tr_size = desc->tr_descriptor.tr_size;
    if (tr_size <= 0 || desc->exec_stream_len <= 0)
        return PULSEG_SUCCESS;

    desc->rf_freq_variable = (int *)PULSEG_ALLOC((size_t)tr_size * sizeof(int));
    desc->rf_freq_mean_hz = (float *)PULSEG_ALLOC((size_t)tr_size * sizeof(float));
    if (!desc->rf_freq_variable || !desc->rf_freq_mean_hz)
    {
        free_rf_freq_flags(desc);
        return PULSEG_ERR_ALLOC_FAILED;
    }

    std::vector<RfFreqSpread> spread((size_t)tr_size);
    tr_pos = 0;
    for (si = 0; si < desc->exec_stream_len; ++si)
    {
        if (pulseg__exec_tr_start(desc, si))
            tr_pos = 0;
        if (played_rf_freq(desc, si, &f))
            spread[(size_t)tr_pos].add(f);
        tr_pos = (tr_pos + 1) % tr_size;
    }

    for (pos = 0; pos < tr_size; ++pos)
    {
        const RfFreqSpread &p = spread[(size_t)pos];
        desc->rf_freq_variable[pos] = (p.count > 0 && p.hi - p.lo > PULSEG_RF_FREQ_TOL_HZ) ? 1 : 0;
        desc->rf_freq_mean_hz[pos] = p.count > 0 ? (float)(p.sum / (double)p.count) : 0.0f;
    }
    return PULSEG_SUCCESS;
}

int pulseg__build_seg_runs(pulseg_sequence_descriptor *desc)
{
    int n, count, w, period, cand[2], ci;
    int *starts, *ids;

    if (!desc || desc->exec_stream_len <= 0 || !desc->exec_stream_seg_id)
        return PULSEG_SUCCESS;

    /* Pick the smallest candidate period that actually verifies. The
     * candidates are the two structural repeats the converter already
     * knows about (one TR); each is CHECKED, and if
     * neither holds the encoding stays flat. */
    cand[0] = desc->tr_descriptor.tr_size;
    cand[1] = desc->num_blocks;
    if (cand[1] < cand[0])
    {
        int t = cand[0];
        cand[0] = cand[1];
        cand[1] = t;
    }
    period = desc->exec_stream_len;
    for (ci = 0; ci < 2; ++ci)
    {
        if (cand[ci] > 0 && cand[ci] < period && (desc->exec_stream_len % cand[ci]) == 0 &&
            seg_period_holds(desc, cand[ci]))
        {
            period = cand[ci];
            break;
        }
    }
    desc->seg_period = period;

    count = 0;
    for (n = 0; n < period; ++n)
        if (n == 0 || desc->exec_stream_seg_id[n] != desc->exec_stream_seg_id[n - 1])
            ++count;

    /* One extra start entry so run r spans [start[r], start[r+1]). */
    starts = (int *)PULSEG_ALLOC((size_t)(count + 1) * sizeof(int));
    ids = (int *)PULSEG_ALLOC((size_t)count * sizeof(int));
    if (!starts || !ids)
    {
        if (starts)
            PULSEG_FREE(starts);
        if (ids)
            PULSEG_FREE(ids);
        return PULSEG_ERR_ALLOC_FAILED;
    }

    w = 0;
    for (n = 0; n < period; ++n)
    {
        if (n == 0 || desc->exec_stream_seg_id[n] != desc->exec_stream_seg_id[n - 1])
        {
            starts[w] = n;
            ids[w] = desc->exec_stream_seg_id[n];
            ++w;
        }
    }
    starts[count] = period;
    desc->seg_run_hint = 0;

    if (desc->seg_run_start)
        PULSEG_FREE(desc->seg_run_start);
    if (desc->seg_run_id)
        PULSEG_FREE(desc->seg_run_id);
    desc->seg_run_start = starts;
    desc->seg_run_id = ids;
    desc->num_seg_runs = count;
    return PULSEG_SUCCESS;
}

/* Release the per-position scratch arrays once the compact form is built.
 * They exist only so the builders (and pulseg__verify_exec_runs) can work
 * position-by-position during conversion; every consumer goes through the
 * accessors, and a cache load never materialises them at all. */
void pulseg__free_exec_stream_scratch(pulseg_sequence_descriptor *desc)
{
    if (!desc)
        return;
    if (desc->exec_stream_block_idx)
    {
        PULSEG_FREE(desc->exec_stream_block_idx);
        desc->exec_stream_block_idx = NULL;
    }
    if (desc->exec_stream_seg_id)
    {
        PULSEG_FREE(desc->exec_stream_seg_id);
        desc->exec_stream_seg_id = NULL;
    }
    if (desc->exec_stream_tr_start)
    {
        PULSEG_FREE(desc->exec_stream_tr_start);
        desc->exec_stream_tr_start = NULL;
    }
}

/* Cross-check the compact form against the expanded arrays at every
 * position. Returns 0 on full agreement, or the number of mismatches. */
long pulseg__verify_exec_runs(const pulseg_sequence_descriptor *desc)
{
    long bad = 0;
    int n;

    if (!desc)
        return 0;
    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        if (desc->exec_stream_block_idx &&
            pulseg__exec_block_idx(desc, n) != desc->exec_stream_block_idx[n])
            ++bad;
        if (desc->exec_stream_seg_id && pulseg__exec_seg_id(desc, n) != desc->exec_stream_seg_id[n])
            ++bad;
        if (desc->exec_stream_tr_start &&
            pulseg__exec_tr_start(desc, n) != desc->exec_stream_tr_start[n])
            ++bad;
    }
    return bad;
}

/* ================================================================== */
/*  Compute exec_stream_tr_start flags                                 */
/* ================================================================== */

/**
 * @brief Set exec_stream_tr_start[i] = 1 at the first block of each TR.
 *
 * Anchors at stream position 0 and marks every tr_size-th position.
 * Safe to call multiple times (re-allocates and re-computes).
 */
void pulseg__compute_exec_stream_tr_start(pulseg_sequence_descriptor *desc)
{
    int i, tr_size;

    if (!desc || desc->exec_stream_len == 0)
        return;

    /* (Re)allocate */
    if (desc->exec_stream_tr_start)
        PULSEG_FREE(desc->exec_stream_tr_start);
    desc->exec_stream_tr_start = (int *)PULSEG_ALLOC((size_t)desc->exec_stream_len * sizeof(int));
    if (!desc->exec_stream_tr_start)
        return;
    memset(desc->exec_stream_tr_start, 0, (size_t)desc->exec_stream_len * sizeof(int));

    desc->tr_start_first = -1;

    tr_size = desc->tr_descriptor.tr_size;
    if (tr_size <= 0)
        return;

    desc->tr_start_first = 0;
    for (i = 0; i < desc->exec_stream_len; ++i)
        if (i % tr_size == 0)
            desc->exec_stream_tr_start[i] = 1;
}

/* ================================================================== */
/*  The repetition                                                    */
/* ================================================================== */

/*
 * The repetition is the one pypulseqpp's Sequence.repetition finds, handed
 * over in the file's reserved definitions and anchored at the first block;
 * a last copy cut short is part of it.  A sequence that does not repeat is
 * one repetition, however long it plays: what reads a repetition walks its
 * blocks and RF plays, and gradient heating is costed over stretches of at
 * most PULSEG_STRETCH_US, so nothing holds a repetition's samples.
 */
int pulseg__get_tr_in_sequence(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    pulseg_diagnostic *diag)
{
    pulseg_tr_descriptor *tr = &desc->tr_descriptor;
    pulseg_diagnostic local_diag;
    double span_us; /* one pass, delays included; can exceed an int */
    int n, nblocks, size;

    if (!diag)
    {
        pulseg_diagnostic_init(&local_diag);
        diag = &local_diag;
    }
    else
        pulseg_diagnostic_init(diag);

    if (desc->num_blocks <= 0 || !desc->block_table || !desc->base_blocks)
    {
        diag->code = (desc->num_blocks <= 0) ? PULSEG_ERR_TR_NO_BLOCKS : PULSEG_ERR_NULL_POINTER;
        return diag->code;
    }
    tr->tr_size = 0;
    tr->num_trs = 0;
    tr->tr_duration_us = 0.0f;

    nblocks = desc->num_blocks;
    size = seq->reserved_definitions_library.repetition_size;
    pulseg__diag_printf(diag, "block count=%d repetition=%d", nblocks, size);
    if (size <= 0 || size > nblocks)
    {
        diag->code = PULSEG_ERR_INVALID_ARGUMENT;
        return diag->code;
    }

    span_us = 0.0;
    for (n = 0; n < size; ++n)
        span_us += (double)pulseg__played_duration_us(desc, n);
    tr->tr_size = size;
    tr->tr_duration_us = (float)span_us;
    tr->num_trs = nblocks / size;

    diag->code = PULSEG_SUCCESS;
    return PULSEG_SUCCESS;
}

/* ================================================================== */
/*  NAV-aware split / merge                                           */
/* ================================================================== */

/**
 * @brief Split segments at NAV / non-NAV boundaries, merge adjacent NAV.
 *
 * After strip_pure_delays, every expanded segment covers a contiguous
 * run of blocks.  This function:
 *   1. Splits any segment whose blocks have mixed nav_flag values into
 *      contiguous runs of identical NAV state.
 *   2. Merges adjacent segments that are both NAV and contiguous in
 *      block order.
 *
 * Ownership of in[].unique_block_indices is transferred: they are freed
 * inside this function (set to NULL on the input side).
 *
 * @param[in]  in       Input expanded segments for one section
 * @param[in]  num_in   Count of input segments
 * @param[out] out      Pre-allocated output array
 * @param[in]  max_out  Capacity of output array
 * @param[in]  bt       Block table (for nav_flag lookup)
 * @param[in]  scan_bi  If non-NULL, resolve through exec_stream_block_idx
 * @return Number of output segments, or -1 on allocation failure.
 */
static int nav_split_merge(
    pulseg_virtual_segment *in,
    int num_in,
    pulseg_virtual_segment *out,
    int max_out,
    const pulseg_block_table_element *bt,
    const int *scan_bi)
{
    pulseg_virtual_segment *split_buf = NULL;
    int *new_ubi;
    int split_max, num_split, num_out;
    int n, b, k;
    int sb, nb, run_start, run_len, cur_nav, blk_nav;
    int bt_idx, this_nav, prev_nav;

    if (num_in == 0)
        return 0;

    /* worst case: every block becomes its own segment */
    split_max = 0;
    for (n = 0; n < num_in; ++n)
        split_max += in[n].num_blocks;
    if (split_max == 0)
        return 0;

    split_buf =
        (pulseg_virtual_segment *)PULSEG_ALLOC((size_t)split_max * sizeof(pulseg_virtual_segment));
    if (!split_buf)
        return -1;

    /* ---- Pass 1: split at NAV transitions ---- */
    num_split = 0;
    for (n = 0; n < num_in; ++n)
    {
        sb = in[n].start_block;
        nb = in[n].num_blocks;
        if (nb <= 0)
        {
            PULSEG_FREE(in[n].unique_block_indices);
            in[n].unique_block_indices = NULL;
            continue;
        }

        bt_idx = scan_bi ? scan_bi[sb] : sb;
        cur_nav = bt[bt_idx].nav_flag ? 1 : 0;
        run_start = 0;

        for (b = 1; b <= nb; ++b)
        {
            if (b < nb)
            {
                bt_idx = scan_bi ? scan_bi[sb + b] : (sb + b);
                blk_nav = bt[bt_idx].nav_flag ? 1 : 0;
            }
            else
            {
                blk_nav = -1; /* sentinel — force flush of last run */
            }

            if (blk_nav != cur_nav)
            {
                run_len = b - run_start;
                split_buf[num_split].start_block = sb + run_start;
                split_buf[num_split].num_blocks = run_len;
                split_buf[num_split].unique_block_indices =
                    (int *)PULSEG_ALLOC((size_t)run_len * sizeof(int));
                if (!split_buf[num_split].unique_block_indices)
                {
                    for (k = 0; k < num_split; ++k)
                        PULSEG_FREE(split_buf[k].unique_block_indices);
                    PULSEG_FREE(split_buf);
                    return -1;
                }
                for (k = 0; k < run_len; ++k)
                    split_buf[num_split].unique_block_indices[k] =
                        in[n].unique_block_indices[run_start + k];
                num_split++;
                run_start = b;
                cur_nav = blk_nav;
            }
        }

        PULSEG_FREE(in[n].unique_block_indices);
        in[n].unique_block_indices = NULL;
    }

    /* ---- Pass 2: merge adjacent NAV segments ---- */
    num_out = 0;
    for (n = 0; n < num_split; ++n)
    {
        bt_idx = scan_bi ? scan_bi[split_buf[n].start_block] : split_buf[n].start_block;
        this_nav = bt[bt_idx].nav_flag ? 1 : 0;

        if (this_nav && num_out > 0)
        {
            pulseg_virtual_segment *prev = &out[num_out - 1];
            bt_idx = scan_bi ? scan_bi[prev->start_block] : prev->start_block;
            prev_nav = bt[bt_idx].nav_flag ? 1 : 0;

            if (prev_nav && prev->start_block + prev->num_blocks == split_buf[n].start_block)
            {
                /* merge into previous segment */
                int old_nb = prev->num_blocks;
                int add_nb = split_buf[n].num_blocks;
                int new_nb = old_nb + add_nb;
                new_ubi = (int *)PULSEG_ALLOC((size_t)new_nb * sizeof(int));
                if (!new_ubi)
                {
                    for (k = n; k < num_split; ++k)
                        PULSEG_FREE(split_buf[k].unique_block_indices);
                    PULSEG_FREE(split_buf);
                    return -1;
                }
                for (k = 0; k < old_nb; ++k)
                    new_ubi[k] = prev->unique_block_indices[k];
                for (k = 0; k < add_nb; ++k)
                    new_ubi[old_nb + k] = split_buf[n].unique_block_indices[k];
                PULSEG_FREE(prev->unique_block_indices);
                PULSEG_FREE(split_buf[n].unique_block_indices);
                split_buf[n].unique_block_indices = NULL;
                prev->unique_block_indices = new_ubi;
                prev->num_blocks = new_nb;
                continue;
            }
        }

        if (num_out >= max_out)
        {
            for (k = n; k < num_split; ++k)
                PULSEG_FREE(split_buf[k].unique_block_indices);
            PULSEG_FREE(split_buf);
            return -1;
        }
        out[num_out] = split_buf[n];
        split_buf[n].unique_block_indices = NULL; /* ownership transferred */
        num_out++;
    }

    PULSEG_FREE(split_buf);
    return num_out;
}

/* ================================================================== */
/*  Label table                                                       */
/* ================================================================== */

/*
 * record_adc_label --
 *   Record the current label state into one row of the label table
 *   and update label_limits min/max tracking.
 *
 *   The 3 output columns are driven by label_column_map: each entry
 *   is a state-array index (0=SLC,1=PHS,2=REP,3=AVG,4=SEG,5=SET,6=ECO,
 *   7=PAR,8=LIN,9=ACQ), for example {8,0,6} = [LIN, SLC, ECO].
 *   Named limits (lin/slc/eco/...) always track every label by its fixed
 *   state index, independent of which 3 are chosen as table columns.
 */
static void record_adc_label(
    int *table_row,
    int num_columns,
    pulseg_label_limits *limits,
    const int *state,
    const int *label_column_map,
    int is_first)
{
    int col;

    (void)num_columns; /* always 3 */

    for (col = 0; col < 3; ++col)
        table_row[col] = state[label_column_map[col]];

    if (is_first)
    {
        limits->lin.min = state[8];
        limits->lin.max = state[8];
        limits->slc.min = state[0];
        limits->slc.max = state[0];
        limits->eco.min = state[6];
        limits->eco.max = state[6];
        /* Also init the other label limits from state */
        limits->phs.min = state[1];
        limits->phs.max = state[1];
        limits->rep.min = state[2];
        limits->rep.max = state[2];
        limits->avg.min = state[3];
        limits->avg.max = state[3];
        limits->seg.min = state[4];
        limits->seg.max = state[4];
        limits->set.min = state[5];
        limits->set.max = state[5];
        limits->par.min = state[7];
        limits->par.max = state[7];
        limits->acq.min = state[9];
        limits->acq.max = state[9];
    }
    else
    {
        if (state[8] < limits->lin.min)
            limits->lin.min = state[8];
        if (state[8] > limits->lin.max)
            limits->lin.max = state[8];
        if (state[0] < limits->slc.min)
            limits->slc.min = state[0];
        if (state[0] > limits->slc.max)
            limits->slc.max = state[0];
        if (state[6] < limits->eco.min)
            limits->eco.min = state[6];
        if (state[6] > limits->eco.max)
            limits->eco.max = state[6];
        if (state[1] < limits->phs.min)
            limits->phs.min = state[1];
        if (state[1] > limits->phs.max)
            limits->phs.max = state[1];
        if (state[2] < limits->rep.min)
            limits->rep.min = state[2];
        if (state[2] > limits->rep.max)
            limits->rep.max = state[2];
        if (state[3] < limits->avg.min)
            limits->avg.min = state[3];
        if (state[3] > limits->avg.max)
            limits->avg.max = state[3];
        if (state[4] < limits->seg.min)
            limits->seg.min = state[4];
        if (state[4] > limits->seg.max)
            limits->seg.max = state[4];
        if (state[5] < limits->set.min)
            limits->set.min = state[5];
        if (state[5] > limits->set.max)
            limits->set.max = state[5];
        if (state[7] < limits->par.min)
            limits->par.min = state[7];
        if (state[7] > limits->par.max)
            limits->par.max = state[7];
        if (state[9] < limits->acq.min)
            limits->acq.min = state[9];
        if (state[9] > limits->acq.max)
            limits->acq.max = state[9];
    }
}

int pulseg__build_label_table(pulseg_sequence_descriptor *desc, const pulseq_file *seq)
{
    int num_columns, total_adcs;
    int n, b, l, entry_idx;
    int *table;
    int *off_table = NULL;
    int state[PULSEQ_ADC_LABEL_WIDTH];

    if (!desc || !seq)
        return PULSEG_ERR_NULL_POINTER;

    /* The label table is always 3 columns wide; WHICH labels occupy them is
     * the vendor's choice, injected via desc->label_column_map. */
    num_columns = 3;

    /* One row per ADC occurrence, indexed by the ordinal of that ADC along
     * the execution stream -- the same index space pulseg__compute_trajectory
     * uses for traj_table_entry[], gated on the identical per-instance
     * block_table[b].adc_id >= 0 test (dummy ADC placeholders carry -1).
     *
     * The stream is the only correct domain to walk here: block_table is
     * already fully expanded over every TR, and the stream additionally
     * covers all passes and average replays.  Counting per region and
     * scaling by num_trs (as this did before) double-counted the main
     * region by num_trs, while a pass_len-bounded walk missed every pass
     * after the first. */
    total_adcs = 0;
    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        b = pulseg__exec_block_idx(desc, n);
        if (b >= 0 && b < desc->num_blocks && desc->block_table[b].adc_id >= 0)
            ++total_adcs;
    }

    if (total_adcs == 0)
    {
        desc->label_num_columns = num_columns;
        desc->label_num_entries = 0;
        desc->label_table = NULL;
        desc->off_table = NULL;
        memset(&desc->label_limits, 0, sizeof(desc->label_limits));
        return PULSEG_SUCCESS;
    }

    /* Allocate table */
    table = (int *)PULSEG_ALLOC((size_t)total_adcs * (size_t)num_columns * sizeof(int));
    if (!table)
        return PULSEG_ERR_ALLOC_FAILED;
    memset(table, 0, (size_t)total_adcs * (size_t)num_columns * sizeof(int));

    /* Parallel OFF flag table (one int per ADC). */
    off_table = (int *)PULSEG_ALLOC((size_t)total_adcs * sizeof(int));
    if (!off_table)
    {
        PULSEG_FREE(table);
        return PULSEG_ERR_ALLOC_FAILED;
    }
    memset(off_table, 0, (size_t)total_adcs * sizeof(int));

    /* The labels in force at each block come from pypulseqpp, one column
     * per label indexed by raw block, which is the block_table index. */
    for (l = 0; l < PULSEQ_ADC_LABEL_WIDTH; ++l)
        if (!seq->adc_labels[l].data)
        {
            PULSEG_FREE(table);
            PULSEG_FREE(off_table);
            return PULSEG_ERR_INVALID_ARGUMENT;
        }

    memset(&desc->label_limits, 0, sizeof(desc->label_limits));
    entry_idx = 0;

    /* One row per acquiring position of the execution stream, in playback
     * order. */
    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        b = pulseg__exec_block_idx(desc, n);
        if (b < 0 || b >= desc->num_blocks || desc->block_table[b].adc_id < 0)
            continue;
        for (l = 0; l < PULSEQ_ADC_LABEL_WIDTH; ++l)
            state[l] = PULSEQ_COLUMN(seq->adc_labels[l], b);
        state[PULSEQ_ADC_LABEL_WIDTH - 1] = state[PULSEQ_ADC_LABEL_WIDTH - 1] != 0;
        record_adc_label(
            &table[entry_idx * num_columns],
            num_columns,
            &desc->label_limits,
            state,
            desc->label_column_map,
            entry_idx == 0);
        off_table[entry_idx] = state[10];
        ++entry_idx;
    }

    desc->label_num_columns = num_columns;
    desc->label_num_entries = entry_idx;
    desc->label_table = table;
    desc->off_table = off_table;

    return PULSEG_SUCCESS;
}

/* ================================================================== */
/*  Scan-table-aware segment state machine                            */
/* ================================================================== */

/* See pulseg_internal.h. */
static float grad_boundary_value(const pulseg_sequence_descriptor *desc, int raw_id, int want_last)
{
    const pulseg_grad_table_element *gte;
    const pulseg_grad_definition *gdef;
    float normalised;

    if (!desc || raw_id < 0 || raw_id >= desc->grad_table_size)
        return 0.0f;
    gte = &desc->grad_table[raw_id];
    if (gte->shape_id <= 0 || gte->shape_id > desc->num_grad_shape_stats)
        return 0.0f; /* trapezoid, or a shape with no recorded endpoints */
    if (!desc->grad_shape_first || !desc->grad_shape_last)
        return 0.0f;

    normalised = want_last ? pulseg__grad_shape_last(desc, gte->shape_id)
                           : pulseg__grad_shape_first(desc, gte->shape_id);
    gdef = &desc->grad_definitions[gte->id];
    return normalised * gdef->any.max_amplitude;
}

float pulseg__grad_boundary_first(const pulseg_sequence_descriptor *desc, int raw_id)
{
    return grad_boundary_value(desc, raw_id, 0);
}

float pulseg__grad_boundary_last(const pulseg_sequence_descriptor *desc, int raw_id)
{
    return grad_boundary_value(desc, raw_id, 1);
}

/* Two instances play one level when their normalised levels, which are in
 * [-1, 1], agree to this: the float32 rounding of a gradient over the
 * amplitude of the event playing it. */
#define PULSEG_GRAD_LEVEL_TOL 1e-5f

/*
 * Can the excitation in block-table row @p bt_idx be moved by a carrier
 * offset alone?  See pulseg_block_initial_state::rf_grad_constant.
 *
 * Whether the gradient under the pulse is steady, and what it is there, are
 * pypulseqpp's (pulseq_file::block_rf_steady); the level on each axis is that
 * gradient over the amplitude of the event playing it.  Answers for ONE
 * instance; the caller AND-reduces over the instances of the position,
 * because a position that is steady in some instances and not in others has
 * no single gradient to offset against.
 */
static int rf_grad_constant_at(
    const pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    int bt_idx,
    float level_out[3])
{
    const pulseg_block_table_element *bte;
    int ax_raw[3];
    int ax;

    level_out[0] = 0.0f;
    level_out[1] = 0.0f;
    level_out[2] = 0.0f;

    if (!desc || !seq || bt_idx < 0 || bt_idx >= desc->num_blocks ||
        bt_idx >= seq->num_blocks || !seq->block_rf_steady || !seq->block_rf_gradient)
        return 0;
    bte = &desc->block_table[bt_idx];

    /* A rotation extension rotates the trajectory inside the logical frame,
     * so the gradient this block actually plays is R times the one recorded
     * here.  Still steady -- R of a constant vector is constant -- but no
     * longer this vector, and an excitation moved with the wrong G lands in
     * the wrong place silently.  Refuse rather than guess. */
    if (bte->rotation_id != -1 && bte->rotation_id < desc->num_rotations &&
        !pulseg__is_identity3(desc->rotation_matrices[bte->rotation_id]))
        return 0;

    if (bte->rf_id < 0 || bte->rf_id >= desc->rf_table_size || !seq->block_rf_steady[bt_idx])
        return 0;

    ax_raw[0] = bte->gx_id;
    ax_raw[1] = bte->gy_id;
    ax_raw[2] = bte->gz_id;
    for (ax = 0; ax < 3; ++ax)
    {
        float amplitude;
        if (ax_raw[ax] < 0 || ax_raw[ax] >= desc->grad_table_size)
            continue; /* no gradient on this axis: steady at zero */
        amplitude = desc->grad_table[ax_raw[ax]].amplitude;
        if (amplitude != 0.0f)
            level_out[ax] = (float)seq->block_rf_gradient[bt_idx][ax] / amplitude;
    }

    /* A pulse with no accompanying gradient at all excites everything, so
     * there is nothing to move it relative to.  The zero level says so, and
     * the caller's offset comes out zero -- which is the answer, not a
     * refusal. */
    return 1;
}

/*
 * Does the matrix the interpreter has to program differ between two blocks?
 *
 * The interpreter's rotation is the *prescription* -- the FOV rotation, times
 * whatever prospective motion correction contributes.  Two per-block flags
 * change it:
 *
 *   - norot_flag    the block opts out of the prescribed FOV rotation
 *   - pmc_flag      the block opts out of motion correction
 *
 * `rotation_id` is deliberately NOT here.  A ROTATIONS extension rotates the
 * trajectory *within* the logical frame, so it is a property of the waveform
 * and not of the prescription.  It stays an event all the way through: the
 * `.seq` carries it, this collection carries it, and the IR cache carries
 * it.  Each consumer materialises what it needs when it loads that cache --
 * the playout the rotated gradient waveform, the recon the rotated
 * trajectory and phase modulation -- so a spoke that points elsewhere costs a
 * wave pointer, not a segment.  Splitting on it would put every radial spoke
 * in a segment of its own for nothing.
 *
 * PMC is here even though it looks static in the file, because its matrix
 * arrives from the tracking system during the scan: a segment mixing PMC-on
 * and PMC-off blocks has no single matrix it could be programmed with.
 */
static int rotation_state_differs(
    const pulseg_block_table_element *a,
    const pulseg_block_table_element *b)
{
    return a->norot_flag != b->norot_flag || a->pmc_flag != b->pmc_flag;
}

/*
 * Cut one repetition (pattern) into raw segments, resolving blocks through
 * scan table indirection: scan_block_idx[pat_start + i] is the block_table
 * index of position i.
 *
 * A chain runs from the repetition's start, or from the first RF pulse after
 * a readout, to the next readout: the preparation, excitation and refocusing
 * pulses it plays belong to the readout they lead to, and no cut falls inside
 * it.  Between a readout and the chain that follows, the cut falls at the
 * last resting join, so whatever the readout's segment plays after it
 * (spoiler, delay) stays in that segment.  A readout followed by an RF pulse
 * with no resting join between them joins the two chains.  A change of
 * prescription rotation (NOROT, PMC) cuts wherever it falls, and is refused
 * under a gradient.
 *
 * A packed section (@p pack, per block-table row: 1 plus its section, 0
 * outside every section; NULL for none) is cut at its start and its end, both
 * refused under a gradient, and nowhere inside; a rotation change inside one
 * is refused.  What follows a section starts a chain.
 *
 * start_block in returned segs is a SCAN TABLE position.
 */
static int find_segments_on_exec_stream(
    const pulseg_sequence_descriptor *desc,
    pulseg_virtual_segment *segs,
    int offset,
    pulseg_diagnostic *diag,
    const pulseg_opts *opts,
    const int *scan_block_idx,
    int pat_start,
    int pat_size,
    const int *pack)
{
    float max_allowed;
    int grad_ids[3];
    float phys_first, phys_last;
    float grad_last_cur[3], grad_first_next[3];
    int bt_idx, prev_bt;
    int *seg_starts = NULL;
    int *seg_sizes = NULL;
    int num_seg, seg_start;
    int after_readout, last_join;
    int has_rf, has_adc, is_cand;
    int section, prev_section;
    int nb, n, i;

    max_allowed = boundary_tolerance(opts);
    nb = pat_size;

    seg_starts = (int *)PULSEG_ALLOC(nb * sizeof(int));
    seg_sizes = (int *)PULSEG_ALLOC(nb * sizeof(int));
    if (!seg_starts || !seg_sizes)
    {
        if (seg_starts)
            PULSEG_FREE(seg_starts);
        if (seg_sizes)
            PULSEG_FREE(seg_sizes);
        if (diag)
            diag->code = PULSEG_ERR_ALLOC_FAILED;
        return 0;
    }

    /* first block gradient check */
    bt_idx = scan_block_idx[pat_start];
    grad_ids[0] = desc->block_table[bt_idx].gx_id;
    grad_ids[1] = desc->block_table[bt_idx].gy_id;
    grad_ids[2] = desc->block_table[bt_idx].gz_id;
    for (i = 0; i < 3; ++i)
    {
        if (grad_ids[i] < 0)
            continue;
        phys_first = pulseg__grad_boundary_first(desc, grad_ids[i]);
        if ((float)fabs(phys_first) > max_allowed)
        {
            if (diag)
            {
                diag->code = PULSEG_ERR_SEG_NONZERO_START_GRAD;
                pulseg__diag_printf(diag, " scan_pos=%d block=%d", pat_start, bt_idx);
                pulseg__diag_printf(diag, " channel=%d", i);
            }
            PULSEG_FREE(seg_starts);
            PULSEG_FREE(seg_sizes);
            return 0;
        }
    }

    /* last block gradient check */
    bt_idx = scan_block_idx[pat_start + nb - 1];
    grad_ids[0] = desc->block_table[bt_idx].gx_id;
    grad_ids[1] = desc->block_table[bt_idx].gy_id;
    grad_ids[2] = desc->block_table[bt_idx].gz_id;
    for (i = 0; i < 3; ++i)
    {
        if (grad_ids[i] < 0)
            continue;
        phys_last = pulseg__grad_boundary_last(desc, grad_ids[i]);
        if ((float)fabs(phys_last) > max_allowed)
        {
            if (diag)
            {
                diag->code = PULSEG_ERR_SEG_NONZERO_END_GRAD;
                pulseg__diag_printf(diag, " scan_pos=%d block=%d", pat_start + nb - 1, bt_idx);
                pulseg__diag_printf(diag, " channel=%d", i);
            }
            PULSEG_FREE(seg_starts);
            PULSEG_FREE(seg_sizes);
            return 0;
        }
    }

    num_seg = 0;
    seg_start = pat_start;
    after_readout = 0;
    last_join = -1;

    for (n = pat_start; n < pat_start + nb; ++n)
    {
        bt_idx = scan_block_idx[n];
        is_cand = 0;
        section = pack ? pack[bt_idx] : 0;
        prev_section = section;
        if (n > pat_start)
        {
            prev_bt = scan_block_idx[n - 1];
            prev_section = pack ? pack[prev_bt] : 0;
            is_cand = 1;

            grad_ids[0] = desc->block_table[prev_bt].gx_id;
            grad_ids[1] = desc->block_table[prev_bt].gy_id;
            grad_ids[2] = desc->block_table[prev_bt].gz_id;
            for (i = 0; i < 3; ++i)
            {
                grad_last_cur[i] = 0.0f;
                if (grad_ids[i] >= 0)
                    grad_last_cur[i] = pulseg__grad_boundary_last(desc, grad_ids[i]);
            }

            grad_ids[0] = desc->block_table[bt_idx].gx_id;
            grad_ids[1] = desc->block_table[bt_idx].gy_id;
            grad_ids[2] = desc->block_table[bt_idx].gz_id;
            for (i = 0; i < 3; ++i)
            {
                grad_first_next[i] = 0.0f;
                if (grad_ids[i] >= 0)
                    grad_first_next[i] = pulseg__grad_boundary_first(desc, grad_ids[i]);
            }

            for (i = 0; i < 3; ++i)
            {
                if ((float)fabs(grad_last_cur[i]) > max_allowed ||
                    (float)fabs(grad_first_next[i]) > max_allowed)
                {
                    is_cand = 0;
                    break;
                }
            }
        }

        /* A rotation change forces a boundary.
         *
         * The interpreter programs one rotation matrix per segment, at its
         * start, so the segment is the granularity at which rotation can
         * change at all.  Splitting here is what makes that true, and is why
         * no mid-segment rotation update is needed: everything that used to
         * be committed block by block now falls on a segment start.
         *
         * The join still has to be at zero gradient -- a rotation remaps the
         * axes and cannot take effect under a live waveform.  A change that
         * lands anywhere else is a design error, and is reported rather than
         * absorbed by letting the block play in its predecessor's frame,
         * which is silently the wrong image.
         */
        if (n > pat_start &&
            rotation_state_differs(
                &desc->block_table[scan_block_idx[n - 1]],
                &desc->block_table[bt_idx]))
        {
            if (section != 0 && section == prev_section)
            {
                if (diag)
                {
                    diag->code = PULSEG_ERR_SEG_PACK_ROTATION;
                    pulseg__diag_printf(diag, " at block %d", bt_idx + 1);
                }
                PULSEG_FREE(seg_starts);
                PULSEG_FREE(seg_sizes);
                return 0;
            }
            if (!is_cand)
            {
                if (diag)
                {
                    diag->code = PULSEG_ERR_SEG_ROTATION_MID_GRADIENT;
                    pulseg__diag_printf(diag, " scan_pos=%d block=%d", n, bt_idx);
                    pulseg__diag_printf(diag, " prev_block=%d", scan_block_idx[n - 1]);
                }
                PULSEG_FREE(seg_starts);
                PULSEG_FREE(seg_sizes);
                return 0;
            }
            if (n > seg_start)
            {
                seg_starts[num_seg] = seg_start;
                seg_sizes[num_seg] = n - seg_start;
                num_seg++;
                seg_start = n;
            }
            /* The segment it opens starts a chain. */
            after_readout = 0;
            last_join = -1;
        }

        if (section != prev_section)
        {
            if (!is_cand)
            {
                if (diag)
                {
                    diag->code = PULSEG_ERR_SEG_PACK_GRADIENT;
                    if (section != 0)
                        pulseg__diag_printf(diag, " the section starting at block %d", bt_idx + 1);
                    else
                        pulseg__diag_printf(diag, " the section ending at block %d", prev_bt + 1);
                }
                PULSEG_FREE(seg_starts);
                PULSEG_FREE(seg_sizes);
                return 0;
            }
            if (n > seg_start)
            {
                seg_starts[num_seg] = seg_start;
                seg_sizes[num_seg] = n - seg_start;
                num_seg++;
                seg_start = n;
            }
            after_readout = 0;
            last_join = -1;
        }
        else if (section != 0 && n > pat_start)
            continue;

        has_rf = (desc->base_blocks[desc->block_table[bt_idx].id].rf_id >= 0);
        has_adc = (desc->base_blocks[desc->block_table[bt_idx].id].adc_id >= 0);

        if (after_readout && is_cand)
            last_join = n;
        if (has_rf && after_readout)
        {
            if (last_join > seg_start)
            {
                seg_starts[num_seg] = seg_start;
                seg_sizes[num_seg] = last_join - seg_start;
                num_seg++;
                seg_start = last_join;
            }
            after_readout = 0;
            last_join = -1;
        }
        if (has_adc)
        {
            after_readout = 1;
            last_join = -1;
        }
    }

    seg_starts[num_seg] = seg_start;
    seg_sizes[num_seg] = pat_start + nb - seg_start;
    num_seg++;

    for (i = 0; i < num_seg; ++i)
    {
        segs[offset + i].start_block = seg_starts[i];
        segs[offset + i].num_blocks = seg_sizes[i];
        segs[offset + i].unique_block_indices = NULL;
    }

    PULSEG_FREE(seg_starts);
    PULSEG_FREE(seg_sizes);
    return num_seg;
}

/* ================================================================== */
/*  Pure delays                                                       */
/* ================================================================== */

/* Every wait at the edge of a raw segment, whatever its length, becomes a
 * one-block segment of its own: the grouping of a machine that states no
 * shortest wait segment. */
static int strip_pure_delays_scan(
    const pulseg_virtual_segment *raw_segs,
    int num_raw,
    pulseg_virtual_segment *out,
    int max_out,
    const pulseg_block_table_element *bt,
    const int *scan_block_idx)
{
    int num_out = 0;
    int s, i, n_blk, bt_idx;
    int leading, trailing, core_start, core_end, core_size;
    const int *idx;

    for (s = 0; s < num_raw; ++s)
    {
        n_blk = raw_segs[s].num_blocks;
        idx = raw_segs[s].unique_block_indices;
        if (n_blk == 0 || !idx)
            continue;

        leading = 0;
        for (i = 0; i < n_blk; ++i)
        {
            bt_idx = scan_block_idx[raw_segs[s].start_block + i];
            if (bt[bt_idx].duration_us >= 0)
                leading++;
            else
                break;
        }
        trailing = 0;
        for (i = n_blk - 1; i >= leading; --i)
        {
            bt_idx = scan_block_idx[raw_segs[s].start_block + i];
            if (bt[bt_idx].duration_us >= 0)
                trailing++;
            else
                break;
        }
        core_start = leading;
        core_end = n_blk - trailing;

        for (i = 0; i < leading; ++i)
        {
            if (num_out >= max_out)
                return -1;
            out[num_out].start_block = raw_segs[s].start_block + i;
            out[num_out].num_blocks = 1;
            out[num_out].unique_block_indices = (int *)PULSEG_ALLOC(sizeof(int));
            if (!out[num_out].unique_block_indices)
                return -1;
            out[num_out].unique_block_indices[0] = idx[i];
            num_out++;
        }
        if (core_end > core_start)
        {
            core_size = core_end - core_start;
            if (num_out >= max_out)
                return -1;
            out[num_out].start_block = raw_segs[s].start_block + core_start;
            out[num_out].num_blocks = core_size;
            out[num_out].unique_block_indices = (int *)PULSEG_ALLOC(core_size * sizeof(int));
            if (!out[num_out].unique_block_indices)
                return -1;
            for (i = 0; i < core_size; ++i)
                out[num_out].unique_block_indices[i] = idx[core_start + i];
            num_out++;
        }
        for (i = 0; i < trailing; ++i)
        {
            if (num_out >= max_out)
                return -1;
            out[num_out].start_block = raw_segs[s].start_block + core_end + i;
            out[num_out].num_blocks = 1;
            out[num_out].unique_block_indices = (int *)PULSEG_ALLOC(sizeof(int));
            if (!out[num_out].unique_block_indices)
                return -1;
            out[num_out].unique_block_indices[0] = idx[core_end + i];
            num_out++;
        }
    }
    return num_out;
}

/* Copy segments through unchanged, for a machine that keeps a unit whole
 * rather than peeling the waits at its edges into units of their own. The
 * caller frees the sources' index arrays, so each is copied. */
static int keep_segments_whole(
    const pulseg_virtual_segment *raw_segs,
    int num_raw,
    pulseg_virtual_segment *out,
    int max_out)
{
    int num_out = 0;
    int s, i;

    for (s = 0; s < num_raw; ++s)
    {
        if (raw_segs[s].num_blocks == 0 || !raw_segs[s].unique_block_indices)
            continue;
        if (num_out >= max_out)
            return -1;
        out[num_out] = raw_segs[s];
        out[num_out].unique_block_indices =
            (int *)PULSEG_ALLOC((size_t)raw_segs[s].num_blocks * sizeof(int));
        if (!out[num_out].unique_block_indices)
            return -1;
        for (i = 0; i < raw_segs[s].num_blocks; ++i)
            out[num_out].unique_block_indices[i] = raw_segs[s].unique_block_indices[i];
        num_out++;
    }
    return num_out;
}

/* Whether block-table row @p bt_idx is a wait of its own: a pure delay that
 * waits for an input trigger, or one of at least @p wait_us.  A pure delay
 * that drives an output trigger is an ordinary block. */
static int is_wait_block(const pulseg_sequence_descriptor *desc, int bt_idx, int wait_us)
{
    const pulseg_block_table_element *bte = &desc->block_table[bt_idx];

    if (bte->duration_us < 0)
        return 0;
    if (bte->digitalout_id >= 0)
        return bte->digitalout_id < desc->num_triggers &&
            desc->trigger_events[bte->digitalout_id].trigger_type == PULSEQ_TRIGGER_TYPE_INPUT;
    return bte->duration_us >= wait_us;
}

/* Append blocks [first, first + count) of @p raw as one segment. */
static int append_piece(
    const pulseg_virtual_segment *raw,
    int first,
    int count,
    pulseg_virtual_segment *out,
    int *num_out,
    int max_out)
{
    int i;

    if (count <= 0)
        return 0;
    if (*num_out >= max_out)
        return -1;
    out[*num_out].start_block = raw->start_block + first;
    out[*num_out].num_blocks = count;
    out[*num_out].unique_block_indices = (int *)PULSEG_ALLOC((size_t)count * sizeof(int));
    if (!out[*num_out].unique_block_indices)
        return -1;
    for (i = 0; i < count; ++i)
        out[*num_out].unique_block_indices[i] = raw->unique_block_indices[first + i];
    *num_out += 1;
    return 0;
}

/* Every wait of its own (is_wait_block) becomes a one-block segment wherever
 * it falls in a raw segment; every other block stays where the cut put it,
 * so a shorter pure delay ends the segment before it as part of its quiet
 * tail, leads the segment after it, or plays between active blocks. */
static int split_waits_scan(
    const pulseg_sequence_descriptor *desc,
    const pulseg_virtual_segment *raw_segs,
    int num_raw,
    pulseg_virtual_segment *out,
    int max_out,
    int wait_us)
{
    int num_out = 0;
    int s, i, first, n_blk;

    for (s = 0; s < num_raw; ++s)
    {
        n_blk = raw_segs[s].num_blocks;
        if (n_blk == 0 || !raw_segs[s].unique_block_indices)
            continue;
        first = 0;
        for (i = 0; i < n_blk; ++i)
        {
            if (!is_wait_block(
                    desc, desc->exec_stream_block_idx[raw_segs[s].start_block + i], wait_us))
                continue;
            if (append_piece(&raw_segs[s], first, i - first, out, &num_out, max_out) < 0 ||
                append_piece(&raw_segs[s], i, 1, out, &num_out, max_out) < 0)
                return -1;
            first = i + 1;
        }
        if (append_piece(&raw_segs[s], first, n_blk - first, out, &num_out, max_out) < 0)
            return -1;
    }
    return num_out;
}

/* Where the boundaries the grouping leaves to a preference fall, in raw
 * segments outside packed sections. */
static int grouped_unpacked(
    const pulseg_sequence_descriptor *desc,
    const pulseg_opts *opts,
    const pulseg_virtual_segment *raw_segs,
    int num_raw,
    pulseg_virtual_segment *out,
    int max_out)
{
    if (opts && !opts->grouping.split_edge_delays)
        return keep_segments_whole(raw_segs, num_raw, out, max_out);
    if (opts && opts->grouping.wait_segment_us > 0)
        return split_waits_scan(
            desc, raw_segs, num_raw, out, max_out, opts->grouping.wait_segment_us);
    return strip_pure_delays_scan(
        raw_segs, num_raw, out, max_out, desc->block_table, desc->exec_stream_block_idx);
}

/* Where the boundaries the grouping leaves to a preference fall.  A raw
 * segment in a packed section (@p pack, as find_segments_on_exec_stream takes
 * it) is the whole section and stays whole, its pure delays included. */
static int grouped_segments(
    const pulseg_sequence_descriptor *desc,
    const pulseg_opts *opts,
    const pulseg_virtual_segment *raw_segs,
    int num_raw,
    pulseg_virtual_segment *out,
    int max_out,
    const int *pack)
{
    int s, num_out = 0, added;

    if (!pack)
        return grouped_unpacked(desc, opts, raw_segs, num_raw, out, max_out);
    for (s = 0; s < num_raw; ++s)
    {
        if (raw_segs[s].num_blocks > 0 &&
            pack[desc->exec_stream_block_idx[raw_segs[s].start_block]] != 0)
            added = keep_segments_whole(&raw_segs[s], 1, out + num_out, max_out - num_out);
        else
            added = grouped_unpacked(desc, opts, &raw_segs[s], 1, out + num_out, max_out - num_out);
        if (added < 0)
            return -1;
        num_out += added;
    }
    return num_out;
}

/* ================================================================== */
/*  Scan-table boundary pre-check for segmentation retry              */
/* ================================================================== */

/*
 * Check whether the first scan-table position's start-gradients and
 * the last scan-table position's end-gradients are within max_allowed,
 * using each block's *actual* shot (resolved through scan_block_idx).
 *
 * Returns 1 if OK, 0 if any axis violates.
 * Arguments are scan-table positions.
 */
static int scan_boundary_gradients_ok(
    const pulseg_sequence_descriptor *desc,
    const int *scan_block_idx,
    int first_scan_pos,
    int last_scan_pos,
    float max_allowed)
{
    int ch, gid, bt;
    float pv;

    bt = scan_block_idx[first_scan_pos];
    for (ch = 0; ch < 3; ++ch)
    {
        gid = (ch == 0) ? desc->block_table[bt].gx_id
            : (ch == 1) ? desc->block_table[bt].gy_id
                        : desc->block_table[bt].gz_id;
        if (gid < 0)
            continue;
        pv = pulseg__grad_boundary_first(desc, gid);
        if ((float)fabs(pv) > max_allowed)
            return 0;
    }

    bt = scan_block_idx[last_scan_pos];
    for (ch = 0; ch < 3; ++ch)
    {
        gid = (ch == 0) ? desc->block_table[bt].gx_id
            : (ch == 1) ? desc->block_table[bt].gy_id
                        : desc->block_table[bt].gz_id;
        if (gid < 0)
            continue;
        pv = pulseg__grad_boundary_last(desc, gid);
        if ((float)fabs(pv) > max_allowed)
            return 0;
    }

    return 1;
}

/* ================================================================== */
/*  Packed sections                                                   */
/* ================================================================== */

/* The packed sections over the execution stream, first and last position of
 * each, in stream order. */
typedef struct packed_sections
{
    int count;
    int *first;
    int *last;
} packed_sections;

/* Collect the sections @p pack marks, one id per block-table row.  Returns 0,
 * or -1 when out of memory. */
static int collect_packed_sections(
    const pulseg_sequence_descriptor *desc, const int *pack, packed_sections *out)
{
    int n, id, count = 0;

    out->count = 0;
    out->first = NULL;
    out->last = NULL;
    if (!pack)
        return 0;
    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        id = pack[desc->exec_stream_block_idx[n]];
        if (id != 0 && (n == 0 || pack[desc->exec_stream_block_idx[n - 1]] != id))
            ++count;
    }
    if (count == 0)
        return 0;
    out->first = (int *)PULSEG_ALLOC((size_t)count * sizeof(int));
    out->last = (int *)PULSEG_ALLOC((size_t)count * sizeof(int));
    if (!out->first || !out->last)
        return -1;
    for (n = 0; n < desc->exec_stream_len; ++n)
    {
        id = pack[desc->exec_stream_block_idx[n]];
        if (id == 0)
            continue;
        if (n == 0 || pack[desc->exec_stream_block_idx[n - 1]] != id)
            out->first[out->count++] = n;
        out->last[out->count - 1] = n;
    }
    return 0;
}

static void free_packed_sections(packed_sections *sections)
{
    if (sections->first)
        PULSEG_FREE(sections->first);
    if (sections->last)
        PULSEG_FREE(sections->last);
    sections->first = NULL;
    sections->last = NULL;
    sections->count = 0;
}

/* Whether the segments of the stream's first @p period positions, tiled over
 * a stream of @p len positions, keep every packed section whole: the sections
 * past the first period are the first period's moved by whole periods, up to
 * the stream's end, and none straddles a multiple of the period. */
static int packed_sections_tile(const packed_sections *sections, int period, int len)
{
    const int count = sections->count;
    int m = 0, i;

    if (count == 0)
        return 1;
    while (m < count && sections->last[m] < period)
        ++m;
    if (m == 0)
        return 0;
    for (i = m; i < count; ++i)
        if (sections->first[i] != sections->first[i - m] + period ||
            sections->last[i] != sections->last[i - m] + period)
            return 0;
    if (sections->first[count - m] + period < len)
        return 0;
    for (i = 0; i < count; ++i)
        if (sections->first[i] / period != sections->last[i] / period)
            return 0;
    return 1;
}

/* Refuse a segmentation where a segment instance starts inside a packed
 * section, or runs across a section's start or end. */
static int check_packed_cuts(
    const pulseg_sequence_descriptor *desc, const int *pack, pulseg_diagnostic *diag)
{
    const int len = desc->exec_stream_len;
    int n = 0, b, nb, seg_id, here, before;

    while (n < len)
    {
        seg_id = pulseg__exec_seg_id(desc, n);
        nb = (seg_id >= 0 && seg_id < desc->num_unique_segments)
            ? desc->segment_definitions[seg_id].num_blocks
            : 1;
        if (nb < 1)
            nb = 1;
        for (b = n; b < n + nb && b < len; ++b)
        {
            here = pack[desc->exec_stream_block_idx[b]];
            before = (b > 0) ? pack[desc->exec_stream_block_idx[b - 1]] : 0;
            if (b == n ? (b > 0 && here != 0 && here == before) : (here != before))
            {
                diag->code = PULSEG_ERR_SEG_PACK_CUT;
                pulseg__diag_printf(diag, " at block %d", desc->exec_stream_block_idx[b] + 1);
                return diag->code;
            }
        }
        n += nb;
    }
    return PULSEG_SUCCESS;
}

/* Point every pure-delay position of a multi-block segment definition at a
 * pure-delay base block of the length its first instance waits there.  Every
 * pure delay of a file shares one base block, of the length of the first, and
 * a playout times a definition's blocks from their base blocks: a position
 * whose instances all wait alike plays its base block's length, and the quiet
 * tail a segment ends on counts its trailing delays from it.  An existing
 * pure-delay base block of that length is reused, else one is appended.
 * @p first holds, per segment definition of n blocks, the first instance's
 * duration at each position (-2 where it is not a pure delay) followed by that
 * instance's block-table row. */
static int define_pure_delay_lengths(
    pulseg_sequence_descriptor *desc, int *const *first, int num_unique)
{
    pulseg_base_block *grown;
    pulseg_virtual_segment *sd;
    int i, b, k, nb, want, cur, match;

    for (i = 0; i < num_unique; ++i)
    {
        sd = &desc->segment_definitions[i];
        nb = sd->num_blocks;
        if (nb <= 1 || !first[i])
            continue;
        for (b = 0; b < nb; ++b)
        {
            want = first[i][b];
            cur = sd->unique_block_indices[b];
            if (want < 0 || cur < 0 || cur >= desc->num_unique_blocks ||
                !pulseg__block_def_is_pure_delay(&desc->base_blocks[cur]) ||
                desc->base_blocks[cur].duration_us == want)
                continue;
            match = -1;
            for (k = 0; k < desc->num_unique_blocks && match < 0; ++k)
                if (pulseg__block_def_is_pure_delay(&desc->base_blocks[k]) &&
                    desc->base_blocks[k].duration_us == want)
                    match = k;
            if (match < 0)
            {
                grown = (pulseg_base_block *)PULSEG_ALLOC(
                    (size_t)(desc->num_unique_blocks + 1) * sizeof(pulseg_base_block));
                if (!grown)
                    return PULSEG_ERR_ALLOC_FAILED;
                memcpy(grown, desc->base_blocks,
                       (size_t)desc->num_unique_blocks * sizeof(pulseg_base_block));
                match = desc->num_unique_blocks;
                grown[match] = desc->base_blocks[cur];
                grown[match].id = first[i][nb + b];
                grown[match].duration_us = want;
                PULSEG_FREE(desc->base_blocks);
                desc->base_blocks = grown;
                desc->num_unique_blocks += 1;
            }
            sd->unique_block_indices[b] = match;
        }
    }
    return PULSEG_SUCCESS;
}

/* ================================================================== */
/*  Scan-table-based segment detection                                */
/* ================================================================== */

/* The packed section of each block-table row, @p pack's, with each section
 * extended over the plain pure delays right after it that are no waits of
 * their own under the grouping's wait_segment_us: such a delay stays in the
 * segment it follows as its quiet tail, outside a section or after one.  A
 * delay with a trigger, or another rotation or navigator state, ends the
 * extension.  Returns a copy the caller frees, NULL for no sections or when
 * out of memory (@p failed set). */
static int *sections_with_quiet_tails(
    const pulseg_sequence_descriptor *desc,
    const int *pack,
    const pulseg_opts *opts,
    int *failed)
{
    const pulseg_block_table_element *bt = desc->block_table;
    int *out;
    int b, wait_us;

    *failed = 0;
    if (!pack || desc->num_blocks <= 0)
        return NULL;
    out = (int *)PULSEG_ALLOC((size_t)desc->num_blocks * sizeof(int));
    if (!out)
    {
        *failed = 1;
        return NULL;
    }
    for (b = 0; b < desc->num_blocks; ++b)
        out[b] = pack[b];
    wait_us = opts ? opts->grouping.wait_segment_us : 0;
    if (!opts || !opts->grouping.split_edge_delays || wait_us <= 0)
        return out;
    for (b = 1; b < desc->num_blocks; ++b)
        if (out[b] == 0 && out[b - 1] != 0 && bt[b].duration_us >= 0 &&
            bt[b].duration_us < wait_us && bt[b].digitalout_id < 0 &&
            bt[b].nav_flag == bt[b - 1].nav_flag && !rotation_state_differs(&bt[b - 1], &bt[b]))
            out[b] = out[b - 1];
    return out;
}

static int exec_stream_segments(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    pulseg_diagnostic *diag,
    const pulseg_opts *opts,
    const int *pack);

int pulseg__get_exec_stream_segments(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    pulseg_diagnostic *diag,
    const pulseg_opts *opts)
{
    int failed;
    int *pack = sections_with_quiet_tails(
        desc, seq ? seq->block_pack_section : NULL, opts, &failed);
    int result;

    if (failed)
    {
        if (diag)
        {
            pulseg_diagnostic_init(diag);
            diag->code = PULSEG_ERR_ALLOC_FAILED;
        }
        return 0;
    }
    result = exec_stream_segments(desc, seq, diag, opts, pack);
    if (pack)
        PULSEG_FREE(pack);
    return result;
}

static int exec_stream_segments(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    pulseg_diagnostic *diag,
    const pulseg_opts *opts,
    const int *pack)
{
    pulseg_diagnostic local_diag;
    int *scan_pat = NULL;
    int *pattern_seg_id = NULL;
    float *max_energy = NULL;
    int **delay_baseline = NULL;
    pulseg_virtual_segment *raw_segs = NULL;
    pulseg_virtual_segment *exp_segs = NULL;
    pulseg_virtual_segment *uniq_segs = NULL;
    int scan_len, pass_size;
    int num_raw, num_total, num_unique;
    int n_prep_raw, n_main_raw, n_cool_raw;
    int n_prep, n_main, n_cool;
    int n, b, i, found, offset;
    int num_raw_alloc, num_exp_alloc;
    int seg_result, max_expanded;
    int nb, unique_idx, blk_tab_idx, blk_def_id;
    int ax_grad_ids[3], ax_def_ids[3], ax;
    float inst_energy, e, amp;
    const pulseg_block_table_element *bte;
    const pulseg_base_block *bdef;
    int mult, max_mult;
    int tr_size, region_start, region_size;
    int main_region_start, main_region_size;
    float max_allowed;

    if (!diag)
    {
        pulseg_diagnostic_init(&local_diag);
        diag = &local_diag;
    }
    else
        pulseg_diagnostic_init(diag);

    if (!desc || !opts)
    {
        diag->code = PULSEG_ERR_NULL_POINTER;
        return 0;
    }
    if (desc->exec_stream_len <= 0 || !desc->exec_stream_block_idx)
    {
        diag->code = PULSEG_ERR_INVALID_ARGUMENT;
        return 0;
    }

    scan_len = desc->exec_stream_len;
    pass_size = scan_len;

    tr_size = desc->tr_descriptor.tr_size;
    max_allowed = boundary_tolerance(opts);

    /* max_mult: maximum number of TRs a segmentation retry can absorb.
     * The entire stream is the upper bound. */
    max_mult = (tr_size > 0) ? (pass_size / tr_size) : 1;
    if (max_mult < 1)
        max_mult = 1;

    num_raw = 0;
    num_total = 0;
    num_unique = 0;
    n_prep_raw = 0;
    n_main_raw = 0;
    n_cool_raw = 0;
    n_prep = 0;
    n_main = 0;
    n_cool = 0;
    num_raw_alloc = 0;
    num_exp_alloc = 0;
    main_region_start = 0;
    main_region_size = 0;

    /* ---- 1. Map the scan table to a block-def-ID pattern ---- */
    scan_pat = (int *)PULSEG_ALLOC((size_t)pass_size * sizeof(int));
    if (!scan_pat)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        return 0;
    }
    for (n = 0; n < pass_size; ++n)
        scan_pat[n] = desc->block_table[pulseg__exec_block_idx(desc, n)].id;

    raw_segs =
        (pulseg_virtual_segment *)PULSEG_ALLOC((size_t)pass_size * sizeof(pulseg_virtual_segment));
    if (!raw_segs)
    {
        PULSEG_FREE(scan_pat);
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        return 0;
    }

    /*
     * Segmentation over the whole stream, in TR multiples.
     * Each retry starts with a fast boundary gradient pre-check.
     */

    /* ---- 2. TR-window segmentation ---- */
    {
        packed_sections sections;

        if (collect_packed_sections(desc, pack, &sections) < 0)
        {
            free_packed_sections(&sections);
            PULSEG_FREE(scan_pat);
            PULSEG_FREE(raw_segs);
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            return 0;
        }
        region_start = 0;
        seg_result = 0;
        for (mult = 1; mult <= max_mult; ++mult)
        {
            region_size = mult * tr_size;
            if (region_start + region_size > pass_size)
                break;
            if (!scan_boundary_gradients_ok(
                    desc,
                    desc->exec_stream_block_idx,
                    region_start,
                    region_start + region_size - 1,
                    max_allowed) ||
                !packed_sections_tile(&sections, region_size, pass_size))
                continue;
            pulseg_diagnostic_init(diag);
            seg_result = find_segments_on_exec_stream(
                desc,
                raw_segs,
                num_raw,
                diag,
                opts,
                desc->exec_stream_block_idx,
                region_start,
                region_size,
                pack);
            if (seg_result > 0)
                break;
            if (diag->code != PULSEG_ERR_SEG_NONZERO_START_GRAD &&
                diag->code != PULSEG_ERR_SEG_NONZERO_END_GRAD)
                break;
        }
        free_packed_sections(&sections);
        if (seg_result == 0 && PULSEG_FAILED(diag->code))
        {
            PULSEG_FREE(scan_pat);
            PULSEG_FREE(raw_segs);
            return 0;
        }
        n_main_raw = seg_result;
        num_raw += n_main_raw;

        /* Record main region geometry for tiling in step 11 */
        main_region_start = region_start;
        main_region_size = region_size;
    }

    /* ---- 2d. If all sections produced nothing, run a single
     *          find_segments over [0, pass_size) WITHOUT boundary
     *          pre-check so the real error code propagates.  This also
     *          serves as the ultimate fallback when cooldown has 0
     *          blocks and thus its branch was skipped entirely. ---- */
    if (num_raw == 0)
    {
        pulseg_diagnostic_init(diag);
        seg_result = find_segments_on_exec_stream(
            desc,
            raw_segs,
            0,
            diag,
            opts,
            desc->exec_stream_block_idx,
            0,
            pass_size,
            pack);
        if (seg_result > 0)
        {
            n_prep_raw = 0;
            n_main_raw = seg_result;
            n_cool_raw = 0;
            num_raw = seg_result;
        }
        else
        {
            /* Propagate the actual error from find_segments */
            if (!PULSEG_FAILED(diag->code))
                diag->code = PULSEG_ERR_SEG_NO_SEGMENTS_FOUND;
            PULSEG_FREE(scan_pat);
            PULSEG_FREE(raw_segs);
            return 0;
        }
    }

    /* ---- 3. Populate unique_block_indices ---- */
    for (n = 0; n < num_raw; ++n)
    {
        raw_segs[n].unique_block_indices =
            (int *)PULSEG_ALLOC(raw_segs[n].num_blocks * sizeof(int));
        if (!raw_segs[n].unique_block_indices)
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            num_raw_alloc = n;
            goto scan_seg_fail;
        }
        for (i = 0; i < raw_segs[n].num_blocks; ++i)
            raw_segs[n].unique_block_indices[i] = scan_pat[raw_segs[n].start_block + i];
    }
    num_raw_alloc = num_raw;

    /* ---- 4. Strip pure delays (per section) ---- */
    max_expanded = pass_size;
    exp_segs = (pulseg_virtual_segment *)PULSEG_ALLOC(
        (size_t)max_expanded * sizeof(pulseg_virtual_segment));
    if (!exp_segs)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }

    offset = 0;
    if (n_prep_raw > 0)
    {
        n_prep = grouped_segments(
            desc,
            opts,
            raw_segs,
            n_prep_raw,
            exp_segs + offset,
            max_expanded - offset,
            pack);
        if (n_prep < 0)
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }
        offset += n_prep;
    }

    if (n_main_raw > 0)
    {
        n_main = grouped_segments(
            desc,
            opts,
            raw_segs + n_prep_raw,
            n_main_raw,
            exp_segs + offset,
            max_expanded - offset,
            pack);
        if (n_main < 0)
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }
        offset += n_main;
    }

    if (n_cool_raw > 0)
    {
        n_cool = grouped_segments(
            desc,
            opts,
            raw_segs + n_prep_raw + n_main_raw,
            n_cool_raw,
            exp_segs + offset,
            max_expanded - offset,
            pack);
        if (n_cool < 0)
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }
        offset += n_cool;
    }

    num_total = n_prep + n_main + n_cool;
    num_exp_alloc = num_total;

    /* Free raw segments */
    for (n = 0; n < num_raw_alloc; ++n)
        PULSEG_FREE(raw_segs[n].unique_block_indices);
    PULSEG_FREE(raw_segs);
    raw_segs = NULL;
    num_raw_alloc = 0;

    if (num_total == 0)
    {
        diag->code = PULSEG_ERR_SEG_NO_SEGMENTS_FOUND;
        goto scan_seg_fail;
    }

    /* ---- 5. NAV-aware split and merge (per section, PMC only) ---- */
    if (desc->enable_pmc && opts->grouping.split_navigators)
    {
        pulseg_virtual_segment *nav_segs;
        int nav_total = 0, r;

        nav_segs = (pulseg_virtual_segment *)PULSEG_ALLOC(
            (size_t)max_expanded * sizeof(pulseg_virtual_segment));
        if (!nav_segs)
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }

        if (n_prep > 0)
        {
            r = nav_split_merge(
                exp_segs,
                n_prep,
                nav_segs + nav_total,
                max_expanded - nav_total,
                desc->block_table,
                desc->exec_stream_block_idx);
            if (r < 0)
            {
                for (n = 0; n < nav_total; ++n)
                    if (nav_segs[n].unique_block_indices)
                        PULSEG_FREE(nav_segs[n].unique_block_indices);
                PULSEG_FREE(nav_segs);
                diag->code = PULSEG_ERR_ALLOC_FAILED;
                goto scan_seg_fail;
            }
            n_prep = r;
            nav_total += r;
        }

        r = nav_split_merge(
            exp_segs + (num_total - n_cool - n_main),
            n_main,
            nav_segs + nav_total,
            max_expanded - nav_total,
            desc->block_table,
            desc->exec_stream_block_idx);
        if (r < 0)
        {
            for (n = 0; n < nav_total; ++n)
                if (nav_segs[n].unique_block_indices)
                    PULSEG_FREE(nav_segs[n].unique_block_indices);
            PULSEG_FREE(nav_segs);
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }
        n_main = r;
        nav_total += r;

        if (n_cool > 0)
        {
            r = nav_split_merge(
                exp_segs + (num_total - n_cool),
                n_cool,
                nav_segs + nav_total,
                max_expanded - nav_total,
                desc->block_table,
                desc->exec_stream_block_idx);
            if (r < 0)
            {
                for (n = 0; n < nav_total; ++n)
                    if (nav_segs[n].unique_block_indices)
                        PULSEG_FREE(nav_segs[n].unique_block_indices);
                PULSEG_FREE(nav_segs);
                diag->code = PULSEG_ERR_ALLOC_FAILED;
                goto scan_seg_fail;
            }
            n_cool = r;
            nav_total += r;
        }

        /* Replace exp_segs with nav_segs */
        PULSEG_FREE(exp_segs);
        exp_segs = nav_segs;
        num_total = nav_total;
        num_exp_alloc = nav_total;
    }

    /* ---- 6. Segment table ---- */
    desc->segment_table.num_main_segments = num_total;
    desc->segment_table.main_segment_table =
        (num_total > 0) ? (int *)PULSEG_ALLOC(num_total * sizeof(int)) : NULL;

    uniq_segs =
        (pulseg_virtual_segment *)PULSEG_ALLOC((size_t)num_total * sizeof(pulseg_virtual_segment));
    if (!uniq_segs)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }

    /* ---- 7. Deduplicate segments across all sections ---- */
    num_unique = 0;

    for (n = 0; n < num_total; ++n)
    {
        int n_is_pure_delay = is_single_pure_delay_segment_scan(
            &exp_segs[n],
            desc->block_table,
            desc->exec_stream_block_idx);

        /* Find existing match by UBI, except one-block pure delays:
         * those are definition-equivalent regardless of delay duration. */
        found = -1;
        for (i = 0; i < num_unique; ++i)
        {
            int i_is_pure_delay = is_single_pure_delay_segment_scan(
                &uniq_segs[i],
                desc->block_table,
                desc->exec_stream_block_idx);

            if (n_is_pure_delay && i_is_pure_delay)
            {
                found = i;
                break;
            }

            if (!n_is_pure_delay && !i_is_pure_delay &&
                exp_segs[n].num_blocks == uniq_segs[i].num_blocks)
            {
                if (segs_delay_flex_equal(
                        desc,
                        desc->exec_stream_block_idx,
                        &exp_segs[n],
                        &uniq_segs[i]))
                {
                    found = i;
                    break;
                }

                if (segments_play_same_pulses(desc, &exp_segs[n], &uniq_segs[i]))
                {
                    found = i;
                    break;
                }
            }
        }
        if (found == -1)
        {
            uniq_segs[num_unique].num_blocks = exp_segs[n].num_blocks;
            uniq_segs[num_unique].start_block = exp_segs[n].start_block;
            uniq_segs[num_unique].unique_block_indices =
                (int *)PULSEG_ALLOC(exp_segs[n].num_blocks * sizeof(int));
            if (!uniq_segs[num_unique].unique_block_indices)
            {
                diag->code = PULSEG_ERR_ALLOC_FAILED;
                goto scan_seg_fail;
            }
            for (i = 0; i < exp_segs[n].num_blocks; ++i)
                uniq_segs[num_unique].unique_block_indices[i] = exp_segs[n].unique_block_indices[i];
            found = num_unique;
            num_unique++;
        }

        desc->segment_table.main_segment_table[n] = found;
    }

    desc->segment_table.num_unique_segments = num_unique;
    desc->num_unique_segments = num_unique;

    /* ---- 8. Transfer segment definitions ---- */
    desc->segment_definitions =
        (pulseg_virtual_segment *)PULSEG_ALLOC((size_t)num_unique * sizeof(pulseg_virtual_segment));
    if (!desc->segment_definitions)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }
    for (i = 0; i < num_unique; ++i)
    {
        desc->segment_definitions[i] = uniq_segs[i];
        /* Convert start_block from scan table pos to block_table index */
        desc->segment_definitions[i].start_block =
            pulseg__exec_block_idx(desc, uniq_segs[i].start_block);
    }
    PULSEG_FREE(uniq_segs);
    uniq_segs = NULL;

    /* ---- 9. Per-block flags ---- */
    for (i = 0; i < num_unique; ++i)
    {
        nb = desc->segment_definitions[i].num_blocks;
        desc->segment_definitions[i].has_digitalout = (int *)PULSEG_ALLOC(nb * sizeof(int));
        desc->segment_definitions[i].has_rotation = (int *)PULSEG_ALLOC(nb * sizeof(int));
        desc->segment_definitions[i].norot_flag = (int *)PULSEG_ALLOC(nb * sizeof(int));
        desc->segment_definitions[i].nopos_flag = (int *)PULSEG_ALLOC(nb * sizeof(int));
        desc->segment_definitions[i].has_adc = (int *)PULSEG_ALLOC(nb * sizeof(int));
        desc->segment_definitions[i].is_dynamic_delay = (int *)PULSEG_ALLOC(nb * sizeof(int));
        desc->segment_definitions[i].initial_states = (pulseg_block_initial_state *)PULSEG_ALLOC(
            (size_t)nb * sizeof(pulseg_block_initial_state));
        if (!desc->segment_definitions[i].has_digitalout ||
            !desc->segment_definitions[i].has_rotation ||
            !desc->segment_definitions[i].norot_flag || !desc->segment_definitions[i].nopos_flag ||
            !desc->segment_definitions[i].has_adc ||
            !desc->segment_definitions[i].is_dynamic_delay ||
            !desc->segment_definitions[i].initial_states)
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }
        for (n = 0; n < nb; ++n)
        {
            desc->segment_definitions[i].has_digitalout[n] = 0;
            desc->segment_definitions[i].has_rotation[n] = 0;
            desc->segment_definitions[i].norot_flag[n] = 0;
            desc->segment_definitions[i].nopos_flag[n] = 0;
            desc->segment_definitions[i].has_adc[n] = 0;
            desc->segment_definitions[i].is_dynamic_delay[n] = 0;
            {
                pulseg_block_initial_state init = PULSEG_BLOCK_INITIAL_STATE_INIT;
                desc->segment_definitions[i].initial_states[n] = init;
            }
        }
        desc->segment_definitions[i].trigger_id = -1;
        /* is_nav is only assigned in the enable_pmc tagging block below; give
         * it a definite value here so non-PMC sequences don't carry
         * uninitialised heap data (which breaks cross-subsequence segment
         * dedup and any other consumer that reads it). */
        desc->segment_definitions[i].is_nav = 0;
    }

    /* ---- 10. Walk expanded segments, populate flags + max energy ---- */
    max_energy = (float *)PULSEG_ALLOC((size_t)num_unique * sizeof(float));
    if (!max_energy)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }
    for (i = 0; i < num_unique; ++i)
    {
        max_energy[i] = -1.0f;
        desc->segment_definitions[i].max_energy_start_block = -1;
    }

    for (n = 0; n < num_total; ++n)
    {
        unique_idx = desc->segment_table.main_segment_table[n];

        inst_energy = 0.0f;

        for (b = 0; b < exp_segs[n].num_blocks; ++b)
        {
            blk_tab_idx = pulseg__exec_block_idx(desc, exp_segs[n].start_block + b);
            bte = &desc->block_table[blk_tab_idx];
            blk_def_id = bte->id;
            bdef = &desc->base_blocks[blk_def_id];

            /* Classify trigger: OUTPUT → block-level digitalout,
             *                    INPUT  → segment-level trigger */
            if (bte->digitalout_id != -1 && bte->digitalout_id < desc->num_triggers)
            {
                const pulseq_trigger_event *te = &desc->trigger_events[bte->digitalout_id];
                if (te->trigger_type == PULSEQ_TRIGGER_TYPE_OUTPUT)
                {
                    desc->segment_definitions[unique_idx].has_digitalout[b] = 1;
                }
                else if (te->trigger_type == PULSEQ_TRIGGER_TYPE_INPUT)
                {
                    int prev = desc->segment_definitions[unique_idx].trigger_id;
                    if (prev >= 0 && prev != bte->digitalout_id)
                    {
                        diag->code = PULSEG_ERR_SEG_MULTIPLE_PHYSIO_TRIGGERS;
                        goto scan_seg_fail;
                    }
                    desc->segment_definitions[unique_idx].trigger_id = bte->digitalout_id;
                }
            }
            if (bte->rotation_id != -1 && bte->rotation_id < desc->num_rotations &&
                !pulseg__is_identity3(desc->rotation_matrices[bte->rotation_id]))
                desc->segment_definitions[unique_idx].has_rotation[b] = 1;
            if (bte->norot_flag)
                desc->segment_definitions[unique_idx].norot_flag[b] = 1;
            if (bte->nopos_flag)
                desc->segment_definitions[unique_idx].nopos_flag[b] = 1;

            ax_grad_ids[0] = bte->gx_id;
            ax_grad_ids[1] = bte->gy_id;
            ax_grad_ids[2] = bte->gz_id;
            ax_def_ids[0] = bdef->gx_id;
            ax_def_ids[1] = bdef->gy_id;
            ax_def_ids[2] = bdef->gz_id;

            for (ax = 0; ax < 3; ++ax)
            {
                if (ax_grad_ids[ax] >= 0 && ax_grad_ids[ax] < desc->grad_table_size &&
                    ax_def_ids[ax] >= 0 && ax_def_ids[ax] < desc->num_unique_grads)
                {
                    amp = desc->grad_table[ax_grad_ids[ax]].amplitude;
                    e = pulseg__grad_instance_energy(
                        desc,
                        &desc->grad_definitions[ax_def_ids[ax]],
                        desc->grad_table[ax_grad_ids[ax]].shape_id);
                    inst_energy += e * amp * amp;
                }
            }
        }

        if (inst_energy > max_energy[unique_idx])
        {
            max_energy[unique_idx] = inst_energy;
            /* Store scan-table start index of the representative instance.
             * In average-expanded passes, consecutive local block positions do
             * not map to consecutive block_table indices, so getters must
             * resolve through exec_stream_block_idx[start + local_blk]. */
            desc->segment_definitions[unique_idx].max_energy_start_block = exp_segs[n].start_block;
        }
    }

    /* max_energy freed after step 11b rescan */

    /* ---- tag segments as NAV; verify at most 1 unique NAV ---- */
    if (desc->enable_pmc)
    {
        int nav_count = 0;
        for (i = 0; i < num_unique; ++i)
        {
            /* start_block already resolved to block_table index in step 8 */
            int bt0 = desc->segment_definitions[i].start_block;
            desc->segment_definitions[i].is_nav = (desc->block_table[bt0].nav_flag) ? 1 : 0;
            if (desc->segment_definitions[i].is_nav)
                nav_count++;
        }
        if (nav_count > 1)
        {
            diag->code = PULSEG_ERR_SEG_MULTIPLE_NAV_SEGMENTS;
            goto scan_seg_fail;
        }
    }

    /* ---- 11. Build pattern_seg_id and fill exec_stream_seg_id ---- */
    pattern_seg_id = (int *)PULSEG_ALLOC((size_t)pass_size * sizeof(int));
    if (!pattern_seg_id)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }
    for (n = 0; n < pass_size; ++n)
        pattern_seg_id[n] = -1;

    /* Walk the expanded segments and assign each position */
    for (n = 0; n < num_total; ++n)
    {
        unique_idx = desc->segment_table.main_segment_table[n];

        for (b = 0; b < exp_segs[n].num_blocks; ++b)
        {
            i = exp_segs[n].start_block + b;
            if (i >= 0 && i < pass_size)
                pattern_seg_id[i] = unique_idx;
        }
    }

    /* ---- 11b. Tile main-section seg_id across all main TRs ---------
     *
     * Step 2 segments one region of whole repetitions (main_region_size
     * blocks from main_region_start); there is no separate prep or
     * cooldown pass. That pattern repeats with the same period over the
     * rest of the stream: fill the remaining -1 gaps by tiling it. */
    if (main_region_size > 0)
    {
        int src_start = main_region_start;
        int src_len = main_region_size;

        for (i = src_start + src_len; i < pass_size; ++i)
        {
            if (pattern_seg_id[i] == -1)
            {
                int src = src_start + ((i - src_start) % src_len);
                if (pattern_seg_id[src] >= 0)
                    pattern_seg_id[i] = pattern_seg_id[src];
            }
        }
    }

    /* Tile first-pass pattern across full scan table (all passes) */
    for (n = 0; n < scan_len; ++n)
        desc->exec_stream_seg_id[n] = pattern_seg_id[n % pass_size];

    PULSEG_FREE(pattern_seg_id);
    pattern_seg_id = NULL;

    /* Refine by the pulses, then by the readouts, each repetition plays. */
    {
        int rc = opts->grouping.split_by_pulses
            ? split_segments_by_pulses(desc, diag)
            : PULSEG_SUCCESS;
        if (PULSEG_SUCCEEDED(rc) && opts->grouping.split_by_readouts)
            rc = split_segments_by_adc(desc, diag);
        if (PULSEG_FAILED(rc))
        {
            diag->code = rc;
            goto scan_seg_fail;
        }
        if (desc->num_unique_segments != num_unique)
        {
            float *energies =
                (float *)PULSEG_ALLOC((size_t)desc->num_unique_segments * sizeof(float));
            if (!energies)
            {
                diag->code = PULSEG_ERR_ALLOC_FAILED;
                goto scan_seg_fail;
            }
            PULSEG_FREE(max_energy);
            max_energy = energies;
            num_unique = desc->num_unique_segments;
            desc->segment_table.num_unique_segments = num_unique;
            for (n = 0; n < num_total; ++n)
            {
                int sb = exp_segs[n].start_block;
                if (sb >= 0 && sb < scan_len)
                    desc->segment_table.main_segment_table[n] = desc->exec_stream_seg_id[sb];
            }
        }
    }

    /* seg_id is final here -- run-length encode it for pulseg__exec_seg_id. */
    {
        int rc = pulseg__build_seg_runs(desc);
        if (PULSEG_FAILED(rc))
        {
            diag->code = rc;
            goto scan_seg_fail;
        }
        if (pack && PULSEG_FAILED(check_packed_cuts(desc, pack, diag)))
            goto scan_seg_fail;
    }

    /* ---- 11c. Rescan full scan table for max-energy per segment ----
     *
     * Step 10 only saw one instance per segment (the first one).
     * Now that exec_stream_seg_id covers all tiled repetitions we
     * can walk the entire scan table, group consecutive blocks into
     * segment instances, compute their energy, and update
     * max_energy_start_block when a higher-energy repetition is found. */
    for (i = 0; i < num_unique; ++i)
        max_energy[i] = -1.0f;

    for (n = 0; n < scan_len; /* advance inside */)
    {
        int seg_id = pulseg__exec_seg_id(desc, n);
        if (seg_id < 0 || seg_id >= num_unique)
        {
            ++n;
            continue;
        }

        nb = desc->segment_definitions[seg_id].num_blocks;
        if (n + nb > scan_len)
        {
            ++n;
            continue;
        }

        /* Verify all nb positions belong to the same segment */
        {
            int ok = 1;
            for (b = 1; b < nb; ++b)
            {
                if (pulseg__exec_seg_id(desc, n + b) != seg_id)
                {
                    ok = 0;
                    break;
                }
            }
            if (!ok)
            {
                ++n;
                continue;
            }
        }

        /* Compute energy for this instance */
        inst_energy = 0.0f;
        for (b = 0; b < nb; ++b)
        {
            blk_tab_idx = pulseg__exec_block_idx(desc, n + b);
            bte = &desc->block_table[blk_tab_idx];
            bdef = &desc->base_blocks[bte->id];

            ax_grad_ids[0] = bte->gx_id;
            ax_grad_ids[1] = bte->gy_id;
            ax_grad_ids[2] = bte->gz_id;
            ax_def_ids[0] = bdef->gx_id;
            ax_def_ids[1] = bdef->gy_id;
            ax_def_ids[2] = bdef->gz_id;

            for (ax = 0; ax < 3; ++ax)
            {
                if (ax_grad_ids[ax] >= 0 && ax_grad_ids[ax] < desc->grad_table_size &&
                    ax_def_ids[ax] >= 0 && ax_def_ids[ax] < desc->num_unique_grads)
                {
                    amp = desc->grad_table[ax_grad_ids[ax]].amplitude;
                    e = pulseg__grad_instance_energy(
                        desc,
                        &desc->grad_definitions[ax_def_ids[ax]],
                        desc->grad_table[ax_grad_ids[ax]].shape_id);
                    inst_energy += e * amp * amp;
                }
            }
        }

        if (inst_energy > max_energy[seg_id])
        {
            max_energy[seg_id] = inst_energy;
            /* Same semantics as step 10: scan-table start index. */
            desc->segment_definitions[seg_id].max_energy_start_block = n;
        }

        n += nb;
    }

    PULSEG_FREE(max_energy);
    max_energy = NULL;

    /* ---- 11d. OR-reduce per-block flags across ALL segment instances ----
     *
     * Step 10 only populated flags from the first expanded instance of
     * each segment.  Flags like has_digitalout, has_rotation, norot,
     * and nopos must reflect ANY instance, not just the first one
     * that happened to be expanded.                                  */
    for (i = 0; i < num_unique; ++i)
    {
        nb = desc->segment_definitions[i].num_blocks;
        for (n = 0; n < nb; ++n)
        {
            desc->segment_definitions[i].has_digitalout[n] = 0;
            desc->segment_definitions[i].has_rotation[n] = 0;
            desc->segment_definitions[i].norot_flag[n] = 0;
            desc->segment_definitions[i].nopos_flag[n] = 0;
            desc->segment_definitions[i].has_adc[n] = 0;
            desc->segment_definitions[i].is_dynamic_delay[n] = 0;
            /* -1 = no instance seen yet; the walk below AND-reduces onto it. */
            desc->segment_definitions[i].initial_states[n].rf_grad_constant = -1;
        }
        desc->segment_definitions[i].trigger_id = -1;
    }

    /* Per segment definition of nb blocks: what the first pure-delay instance
     * at each position waits (-2 until one is seen), followed by that
     * instance's block-table row (define_pure_delay_lengths).  An adjustable
     * position whose instances wait other lengths is dynamic. */
    delay_baseline = (int **)PULSEG_ALLOC((size_t)num_unique * sizeof(int *));
    if (!delay_baseline)
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }
    for (i = 0; i < num_unique; ++i)
        delay_baseline[i] = NULL;
    for (i = 0; i < num_unique; ++i)
    {
        nb = desc->segment_definitions[i].num_blocks;
        delay_baseline[i] = (int *)PULSEG_ALLOC((size_t)(2 * nb) * sizeof(int));
        if (!delay_baseline[i])
        {
            diag->code = PULSEG_ERR_ALLOC_FAILED;
            goto scan_seg_fail;
        }
        for (n = 0; n < nb; ++n)
            delay_baseline[i][n] = -2;
    }

    for (n = 0; n < pass_size; /* advance inside */)
    {
        int seg_id = pulseg__exec_seg_id(desc, n);
        if (seg_id < 0 || seg_id >= num_unique)
        {
            ++n;
            continue;
        }

        nb = desc->segment_definitions[seg_id].num_blocks;
        if (n + nb > pass_size)
        {
            ++n;
            continue;
        }

        /* Verify contiguous segment instance */
        {
            int ok = 1;
            for (b = 1; b < nb; ++b)
            {
                if (pulseg__exec_seg_id(desc, n + b) != seg_id)
                {
                    ok = 0;
                    break;
                }
            }
            if (!ok)
            {
                ++n;
                continue;
            }
        }

        for (b = 0; b < nb; ++b)
        {
            bte = &desc->block_table[pulseg__exec_block_idx(desc, n + b)];
            bdef = &desc->base_blocks[bte->id];

            /* digitalout / trigger */
            if (bte->digitalout_id != -1 && bte->digitalout_id < desc->num_triggers)
            {
                const pulseq_trigger_event *te = &desc->trigger_events[bte->digitalout_id];
                if (te->trigger_type == PULSEQ_TRIGGER_TYPE_OUTPUT)
                {
                    desc->segment_definitions[seg_id].has_digitalout[b] = 1;
                }
                else if (te->trigger_type == PULSEQ_TRIGGER_TYPE_INPUT)
                {
                    int prev = desc->segment_definitions[seg_id].trigger_id;
                    if (prev < 0)
                        desc->segment_definitions[seg_id].trigger_id = bte->digitalout_id;
                }
            }
            if (bte->rotation_id != -1 && bte->rotation_id < desc->num_rotations &&
                !pulseg__is_identity3(desc->rotation_matrices[bte->rotation_id]))
                desc->segment_definitions[seg_id].has_rotation[b] = 1;
            if (bte->norot_flag)
                desc->segment_definitions[seg_id].norot_flag[b] = 1;
            if (bte->nopos_flag)
                desc->segment_definitions[seg_id].nopos_flag[b] = 1;

            /* has_adc: OR-reduce — true if any instance at this position has ADC */
            if (bte->adc_id >= 0)
                desc->segment_definitions[seg_id].has_adc[b] = 1;

            /* is_dynamic_delay: OR-reduce — true iff this position is an
             * adjustable pure delay AND its duration differs from the first
             * instance observed at this position.  A position whose duration
             * never varies stays "static": no per-instance period, no
             * instruction inside the segment -- represented purely by block
             * position. */
            if (pulseg__block_def_is_pure_delay(bdef) && bte->duration_us >= 0)
            {
                if (delay_baseline[seg_id][b] == -2)
                {
                    delay_baseline[seg_id][b] = bte->duration_us;
                    delay_baseline[seg_id][nb + b] = pulseg__exec_block_idx(desc, n + b);
                }
                else if (delay_baseline[seg_id][b] != bte->duration_us &&
                         is_adjustable_delay_at(desc, desc->exec_stream_block_idx, n + b))
                    desc->segment_definitions[seg_id].is_dynamic_delay[b] = 1;
            }

            /* rf_grad_constant: AND-reduce, and the level has to agree too.
             * A position whose instances disagree -- flat in one, ramping in
             * another, or flat at different levels -- has no single gradient
             * for the interpreter to offset against, so it gets nothing. */
            {
                pulseg_block_initial_state *st =
                    &desc->segment_definitions[seg_id].initial_states[b];
                float lvl[3];
                int ok =
                    rf_grad_constant_at(desc, seq, pulseg__exec_block_idx(desc, n + b), lvl);

                if (st->rf_grad_constant == -1)
                {
                    st->rf_grad_constant = ok;
                    st->rf_grad_level[0] = lvl[0];
                    st->rf_grad_level[1] = lvl[1];
                    st->rf_grad_level[2] = lvl[2];
                }
                else if (!ok)
                {
                    st->rf_grad_constant = 0;
                }
                else if (st->rf_grad_constant)
                {
                    int ax;
                    for (ax = 0; ax < 3; ++ax)
                    {
                        float d = lvl[ax] - st->rf_grad_level[ax];
                        if (d < -PULSEG_GRAD_LEVEL_TOL || d > PULSEG_GRAD_LEVEL_TOL)
                        {
                            st->rf_grad_constant = 0;
                            break;
                        }
                    }
                }
            }
        }

        n += nb;
    }

    /* Positions no instance of the walk reached keep the "unseen" sentinel;
     * the field is public from here on, so settle it to 0. */
    for (i = 0; i < num_unique; ++i)
    {
        nb = desc->segment_definitions[i].num_blocks;
        for (n = 0; n < nb; ++n)
            if (desc->segment_definitions[i].initial_states[n].rf_grad_constant < 0)
                desc->segment_definitions[i].initial_states[n].rf_grad_constant = 0;
    }

    if (PULSEG_FAILED(define_pure_delay_lengths(desc, delay_baseline, num_unique)))
    {
        diag->code = PULSEG_ERR_ALLOC_FAILED;
        goto scan_seg_fail;
    }

    for (i = 0; i < num_unique; ++i)
        if (delay_baseline[i])
            PULSEG_FREE(delay_baseline[i]);
    PULSEG_FREE(delay_baseline);
    delay_baseline = NULL;

    /* ---- 11e. Freeze per-(segment, block-position) initial event state ----
     *
     * Resolve, once, the representative (max-energy) scan instance of every
     * segment position into a flat record on the segment definition.  After
     * this, every consumer that materialises segment memory reads the record
     * instead of walking exec_stream/block_table/rf_table/grad_table, so the
     * pulse-generation cache load can drop those O(scan-length) sections
     * entirely.
     * Must run AFTER 11c (max_energy_start_block final). */
    for (i = 0; i < num_unique; ++i)
    {
        pulseg_virtual_segment *sd = &desc->segment_definitions[i];

        nb = sd->num_blocks;
        for (b = 0; b < nb; ++b)
        {
            pulseg_block_initial_state *st = &sd->initial_states[b];
            const pulseg_block_table_element *rep = NULL;
            const pulseg_base_block *pos_def = NULL;
            int scan_idx, bt_idx;

            if (sd->max_energy_start_block >= 0)
            {
                scan_idx = sd->max_energy_start_block + b;
                if (scan_idx >= 0 && scan_idx < desc->exec_stream_len)
                {
                    bt_idx = pulseg__exec_block_idx(desc, scan_idx);
                    if (bt_idx >= 0 && bt_idx < desc->num_blocks)
                        rep = &desc->block_table[bt_idx];
                }
            }
            if (rep)
                st->base_block_id = rep->id;

            /* digital-output event: the segment's own first block_table row
             * (NOT the max-energy instance) -- trigger events are structural. */
            bt_idx = sd->start_block + b;
            if (bt_idx >= 0 && bt_idx < desc->num_blocks)
                st->digitalout_id = desc->block_table[bt_idx].digitalout_id;

            /* RF: representative instance amplitude, else the definition's
             * base amplitude, else 0 for a position with no RF at all. */
            if (sd->unique_block_indices)
            {
                int pos_id = sd->unique_block_indices[b];
                if (pos_id >= 0 && pos_id < desc->num_unique_blocks)
                    pos_def = &desc->base_blocks[pos_id];
            }
            if (pos_def && pos_def->rf_id >= 0 && pos_def->rf_id < desc->num_unique_rfs)
            {
                st->rf_amplitude_hz = desc->rf_definitions[pos_def->rf_id].stats.base_amplitude_hz;
                if (rep && rep->rf_id >= 0 && rep->rf_id < desc->rf_table_size)
                    st->rf_amplitude_hz = desc->rf_table[rep->rf_id].amplitude;
            }

            /* Gradients: definition, shot and amplitude of the representative
             * instance -- the instance decides which grad_definition applies
             * (instances at one position may differ in time_shape_id). */
            if (rep)
            {
                ax_grad_ids[0] = rep->gx_id;
                ax_grad_ids[1] = rep->gy_id;
                ax_grad_ids[2] = rep->gz_id;
                for (ax = 0; ax < 3; ++ax)
                {
                    int raw = ax_grad_ids[ax];
                    int def_id;
                    if (raw < 0 || raw >= desc->grad_table_size)
                        continue;
                    def_id = desc->grad_table[raw].id;
                    if (def_id < 0 || def_id >= desc->num_unique_grads)
                        continue;
                    st->grad_def_id[ax] = def_id;
                    st->grad_shape_id[ax] = desc->grad_table[raw].shape_id;
                    st->grad_amplitude_hz_per_m[ax] = desc->grad_table[raw].amplitude;
                }
            }
        }
    }

    /* ---- Cleanup ---- */
    for (n = 0; n < num_exp_alloc; ++n)
        PULSEG_FREE(exp_segs[n].unique_block_indices);
    PULSEG_FREE(exp_segs);
    exp_segs = NULL;
    PULSEG_FREE(scan_pat);
    scan_pat = NULL;

    diag->code = PULSEG_SUCCESS;
    return num_unique;

scan_seg_fail:
    if (pattern_seg_id)
        PULSEG_FREE(pattern_seg_id);
    if (max_energy)
        PULSEG_FREE(max_energy);
    if (delay_baseline)
    {
        for (i = 0; i < num_unique; ++i)
            if (delay_baseline[i])
                PULSEG_FREE(delay_baseline[i]);
        PULSEG_FREE(delay_baseline);
    }
    if (uniq_segs)
    {
        for (i = 0; i < num_unique; ++i)
            if (uniq_segs[i].unique_block_indices)
                PULSEG_FREE(uniq_segs[i].unique_block_indices);
        PULSEG_FREE(uniq_segs);
    }
    if (exp_segs)
    {
        for (n = 0; n < num_exp_alloc; ++n)
            if (exp_segs[n].unique_block_indices)
                PULSEG_FREE(exp_segs[n].unique_block_indices);
        PULSEG_FREE(exp_segs);
    }
    if (raw_segs)
    {
        for (n = 0; n < num_raw_alloc; ++n)
            if (raw_segs[n].unique_block_indices)
                PULSEG_FREE(raw_segs[n].unique_block_indices);
        PULSEG_FREE(raw_segs);
    }
    if (scan_pat)
        PULSEG_FREE(scan_pat);
    return 0;
}

/* ================================================================== */
/*  Compute segment timing anchors                                    */
/* ================================================================== */

int pulseg__calc_segment_timing(pulseg_sequence_descriptor *desc, pulseg_diagnostic *diag)
{
    pulseg_diagnostic local_diag;
    int seg_idx, blk, block_idx;
    const pulseg_virtual_segment *seg;
    const pulseg_block_table_element *bte;
    const pulseg_base_block *bdef;
    int rf_count, adc_count;
    float t_accum, block_dur_us;
    int rf_raw;
    const pulseg_rf_definition *rdef;
    const pulseg_adc_definition *adef;
    const pulseg_rf_table_element *rte;
    pulseg_segment_rf_anchor *rf_arr;
    pulseg_segment_adc_anchor *adc_arr;
    int rf_def_id, adc_def_id;
    float adc_dur_us;

    if (!diag)
    {
        pulseg_diagnostic_init(&local_diag);
        diag = &local_diag;
    }

    if (!desc || desc->num_unique_segments <= 0)
        return PULSEG_SUCCESS;

    /* ---- Step B: for each segment, collect RF and ADC anchors ---- */
    for (seg_idx = 0; seg_idx < desc->num_unique_segments; ++seg_idx)
    {
        seg = &desc->segment_definitions[seg_idx];

        /* count RF and ADC events (use base_blocks, not
           block_table, because start_block may point to a dummy TR
           instance where ADC/RF events are inactive)                */
        rf_count = 0;
        adc_count = 0;
        for (blk = 0; blk < seg->num_blocks; ++blk)
        {
            int scan_idx = seg->max_energy_start_block + blk;
            if (scan_idx >= 0 && scan_idx < desc->exec_stream_len)
                block_idx = pulseg__exec_block_idx(desc, scan_idx);
            else
                block_idx = seg->start_block + blk;

            if (block_idx < 0 || block_idx >= desc->num_blocks)
                continue;
            bte = &desc->block_table[block_idx];
            bdef = &desc->base_blocks[bte->id];
            if (bdef->rf_id >= 0)
                rf_count++;
            if (bdef->adc_id >= 0)
                adc_count++;
        }

        /* allocate anchor arrays */
        rf_arr = NULL;
        adc_arr = NULL;
        if (rf_count > 0)
        {
            rf_arr = (pulseg_segment_rf_anchor *)PULSEG_ALLOC(
                (size_t)rf_count * sizeof(pulseg_segment_rf_anchor));
            if (!rf_arr)
                goto timing_fail;
        }
        if (adc_count > 0)
        {
            adc_arr = (pulseg_segment_adc_anchor *)PULSEG_ALLOC(
                (size_t)adc_count * sizeof(pulseg_segment_adc_anchor));
            if (!adc_arr)
            {
                if (rf_arr)
                    PULSEG_FREE(rf_arr);
                goto timing_fail;
            }
        }

        /* fill anchors */
        rf_count = 0;
        adc_count = 0;
        t_accum = 0.0f;

        for (blk = 0; blk < seg->num_blocks; ++blk)
        {
            int scan_idx = seg->max_energy_start_block + blk;
            if (scan_idx >= 0 && scan_idx < desc->exec_stream_len)
                block_idx = pulseg__exec_block_idx(desc, scan_idx);
            else
                block_idx = seg->start_block + blk;

            if (block_idx < 0 || block_idx >= desc->num_blocks)
                continue;
            bte = &desc->block_table[block_idx];
            bdef = &desc->base_blocks[bte->id];
            block_dur_us =
                (bte->duration_us >= 0) ? (float)bte->duration_us : (float)bdef->duration_us;

            /* RF anchor */
            rf_raw = bte->rf_id;
            if (rf_raw >= 0 && rf_raw < desc->rf_table_size)
            {
                rte = &desc->rf_table[rf_raw];
                rf_def_id = rte->id;
                if (rf_def_id >= 0 && rf_def_id < desc->num_unique_rfs)
                {
                    rdef = &desc->rf_definitions[rf_def_id];
                    rf_arr[rf_count].block_offset = blk;
                    rf_arr[rf_count].start_us = t_accum + (float)rdef->delay;
                    rf_arr[rf_count].end_us =
                        t_accum + (float)rdef->delay + rdef->stats.duration_us;
                    rf_arr[rf_count].isocenter_us = t_accum + (float)rdef->delay +
                                                    rdef->stats.duration_us -
                                                    (float)rdef->stats.isodelay_us;
                    rf_arr[rf_count].base_amplitude_hz = rte->amplitude;
                    rf_arr[rf_count].rf_use = pulseg__rf_event_use(rdef, rte);
                    rf_count++;
                }
            }

            /* ADC anchor */
            adc_def_id = bdef->adc_id;
            if (adc_def_id >= 0 && adc_def_id < desc->num_unique_adcs)
            {
                adef = &desc->adc_definitions[adc_def_id];
                adc_dur_us = (float)adef->num_samples * (float)adef->dwell_time * 1e-3f;

                adc_arr[adc_count].block_offset = blk;
                adc_arr[adc_count].start_us = t_accum + (float)adef->delay;
                adc_arr[adc_count].end_us = t_accum + (float)adef->delay + adc_dur_us;

                adc_count++;
            }

            t_accum += block_dur_us;
        }

        /* store timing */
        ((pulseg_virtual_segment *)seg)->timing.num_rf_anchors = rf_count;
        ((pulseg_virtual_segment *)seg)->timing.rf_anchors = rf_arr;
        ((pulseg_virtual_segment *)seg)->timing.num_adc_anchors = adc_count;
        ((pulseg_virtual_segment *)seg)->timing.adc_anchors = adc_arr;
    }

    return PULSEG_SUCCESS;

timing_fail:
    return PULSEG_ERR_ALLOC_FAILED;
}
