/**
 * @file pulseg_collection.h
 * @brief The loaded sequence collection: lifecycle, diagnostics, getters, cursor.
 *
 * A pulseg_collection is one or more chained .seq subsequences after dedup
 * and the segmentation of each one's repetition -- the central object every
 * other module takes as input. This header carries its lifecycle, the error and
 * diagnostic surface, the read-only
 * getters that expose its contents without revealing the internal tables,
 * and the block cursor used to walk the execution stream at scan time.
 */

#ifndef PULSEG_COLLECTION_H
#define PULSEG_COLLECTION_H

#include "pulseg_config.h"
#include "pulseg_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

    /* ================================================================== */
    /*  Diagnostic helpers                                                */
    /* ================================================================== */

    /** @brief Zero-initialize a diagnostic struct. */
    void pulseg_diagnostic_init(pulseg_diagnostic *diag);

    /** @brief Return a human-readable message for an error code. */
    const char *pulseg_get_error_message(int code);

    /** @brief Return a fix-suggestion hint for an error code. */
    const char *pulseg_get_error_hint(int code);

    /**
     * @brief Format error code + diagnostic into a single string.
     *
     * Writes at most @p buf_size bytes (always NUL-terminated).
     *
     * @param[out] buf       Output buffer (>= 512 bytes recommended).
     * @param[in]  buf_size  Size of @p buf.
     * @param[in]  code      Error code.
     * @param[in]  diag      Optional diagnostic (NULL to omit context).
     * @return Characters written (excluding NUL), 0 on error.
     */
    int pulseg_format_error(char *buf, int buf_size, int code, const pulseg_diagnostic *diag);

    /* ================================================================== */
    /*  Consistency check                                                 */
    /* ================================================================== */

    /**
     * @brief Re-run internal consistency checks on a loaded collection.
     *
     * Already called by pulseg_convert_collection(). Exposed for a caller
     * validating a collection it was handed.
     *
     * @param[in]  coll  Loaded collection.
     * @param[out] diag  Diagnostic (may be NULL).
     * @return PULSEG_SUCCESS on success, negative error code on failure.
     */
    int pulseg_check_consistency(const pulseg_collection *coll, pulseg_diagnostic *diag);

    /**
     * @brief Free every subsequence descriptor and the collection itself.
     *
     * @param[in,out] coll  Collection from pulseg_collection_alloc(); NULL is
     *                      a no-op.
     */
    void pulseg_collection_free(pulseg_collection *coll);

    /**
     * @brief Heap-allocate and zero-initialize an empty collection, ready to
     * be populated by pulseg_convert_collection(), whose caller therefore
     * needs nothing of pulseg_collection's (intentionally opaque) layout.
     * @return A freshly allocated collection, or NULL on allocation failure.
     *         Free with pulseg_collection_free().
     */
    pulseg_collection *pulseg_collection_alloc(void);

    /* ================================================================== */
    /*  Subsequence getters                                               */
    /* ================================================================== */

    /**
     * @brief Fill a pulseg_collection_info with collection-level summary.
     *
     * Replaces pulseg_get_num_subsequences, pulseg_get_num_segments,
     * pulseg_get_max_adc_samples, pulseg_get_total_readouts,
     * pulseg_get_total_duration_us.
     */
    int pulseg_get_collection_info(const pulseg_collection *coll, pulseg_collection_info *info);

    /**
     * @brief Fill a pulseg_subseq_info for one subsequence.
     */
    int pulseg_get_subseq_info(
        const pulseg_collection *coll,
        pulseg_subseq_info *info,
        int subseq_idx);

    /**
     * @brief Fill a pulseg_segment_info for one segment.
     *
     * Replaces ~11 individual per-segment getters (duration, blocks,
     * trigger, NAV, timing gaps).
     */
    int pulseg_get_segment_info(
        const pulseg_collection *coll,
        pulseg_segment_info *info,
        int seg_idx);

    /**
     * @brief Return 1 if any block in the segment has X/Y/Z gradient, else 0.
     */
    int pulseg_segment_has_grad(const pulseg_collection *coll, int seg_idx);

    /**
     * @brief Fill a pulseg_block_info for one block within a segment.
     *
     * Replaces all block-level has_xxx / get_xxx accessor pairs.
     * Waveform data is NOT included; use the dedicated waveform getters
     * keyed by metadata from this struct.
     */
    int pulseg_get_block_info(
        const pulseg_collection *coll,
        pulseg_block_info *info,
        int seg_idx,
        int blk_idx);

    /**
     * @brief Fill a pulseg_adc_def for a unique ADC definition.
     *
     * @p adc_idx is a global index across all subsequences (same as
     * block_info.adc_def_id).
     */
    int pulseg_get_adc_def(const pulseg_collection *coll, pulseg_adc_def *def, int adc_idx);

    /**
     * @brief Fill a pulseg_rf_shim_def for one RF shim definition.
     *
     * @p shim_idx is the rf_shim_id from pulseg_block_instance.  It is
     * LOCAL to the given @p subseq_idx (same convention as rf_id, gx_id, etc.);
     * each subsequence stores its own shim table starting at index 0.
     * Returns PULSEG_ERR_INDEX if either index is out of range.
     */
    int pulseg_get_rf_shim_def(
        const pulseg_collection *coll,
        pulseg_rf_shim_def *def,
        int subseq_idx,
        int shim_idx);

    /**
     * @brief Return the number of RF shim definitions in a subsequence.
     */
    int pulseg_get_num_rf_shims(const pulseg_collection *coll, int subseq_idx);

    /**
     * @brief Return the RF isocenter time (us) relative to segment start.
     *
     * The block's start, its RF delay and the centre its design records:
     * duration_us less isodelay_us of the RF definition.
     * Returns -1.0f if the block has no RF event.
     */
    float pulseg_get_rf_isocenter_us(const pulseg_collection *coll, int seg_idx, int blk_idx);

    /**
     * @brief Compute scan-time info from a fully loaded collection.
     *
     * Accounts for every block duration and every segment boundary the
     * scan table holds.
     *
     * @param[in]  coll  Loaded collection.
     * @param[out] info  Receives scan time summary.
     * @return PULSEG_SUCCESS on success, negative error code on failure.
     */
    int pulseg_get_scan_time(const pulseg_collection *coll, pulseg_scan_time_info *info);

    /**
     * @brief Count the segment instances a scan plays.
     *
     * Every instance of a segment in the scan table is one play, consecutive
     * instances of the same segment included. A pure delay no longer than
     * @p short_delay_us that follows an instance which is not a pure delay is
     * counted in @c short_delays too: a vendor whose segments end past their
     * blocks can fold it into the segment before it.
     *
     * @param[in]  coll           Loaded collection.
     * @param[in]  short_delay_us Longest pure delay counted in short_delays (us).
     * @param[out] info           Receives the counts.
     * @return PULSEG_SUCCESS on success, negative error code on failure.
     */
    int pulseg_get_segment_plays(
        const pulseg_collection *coll, int short_delay_us, pulseg_segment_plays *info);

    /**
     * @brief Return the shortest pure delay that is a wait segment of its own under a timing.
     *
     * @c min_wait_us plus twice @c gap_us plus @c tail_us: a wait gives back
     * its own gap and the gap and tail of an active instance before it whose
     * quiet tail covers none of them, and still waits @c min_wait_us. A
     * conversion under the timing makes every pure delay at least this long a
     * segment of its own and keeps every shorter one in the segment around it
     * (pulseg_grouping::wait_segment_us).
     */
    int pulseg_wait_segment_us(const pulseg_sequencer_timing *timing);

    /**
     * @brief Return the wait a pure-delay instance plays.
     *
     * @p lag_us is the part of the previous instance's gap and tail its quiet
     * tail did not cover, 0 after a pure delay. A pure delay that waits for
     * no trigger plays its duration less that lag and its own gap, rounded
     * down to the raster, so that the scan keeps its file's time; it never
     * plays under the least wait, which only a conversion the timing refuses
     * asks of it (pulseg_check_segment_joins()). A delay that waits for an
     * input trigger plays its duration less the tail of an active instance
     * before it and keeps its gap: its time is the trigger's. Nothing is
     * carried past the delay: @p lag_us is 0 on return.
     *
     * @param[in]     timing        The sequencer's segment timing.
     * @param[in]     delay_us      The delay the file states (us).
     * @param[in]     after_active  Whether the instance before is not a pure delay.
     * @param[in]     waits_trigger Whether the delay waits for an input trigger.
     * @param[in,out] lag_us        The lag the delay gives back; 0 on return.
     * @return The wait to play (us).
     */
    int pulseg_delay_wait_us(const pulseg_sequencer_timing *timing, int delay_us, int after_active,
                             int waits_trigger, long *lag_us);

    /**
     * @brief Return a segment's quiet tail: the time from its last event to its end.
     *
     * An event is a gradient until it last returns to zero (one ending away
     * from zero until its last corner, or the end of its last raster interval
     * for samples at raster centres), an RF pulse until it ends plus
     * @c rf_tail_us, a readout until its last sample ends plus
     * @c adc_tail_us, and a digital output until it ends plus
     * @c trigger_tail_us. A trailing block that plays nothing is all quiet
     * tail.
     *
     * @param[in] coll    Loaded collection.
     * @param[in] timing  The sequencer's segment timing.
     * @param[in] seg_idx Global segment index.
     * @return The quiet tail (us); 0 for a pure delay or an invalid index.
     */
    int pulseg_get_segment_quiet_tail_us(const pulseg_collection *coll,
                                         const pulseg_sequencer_timing *timing, int seg_idx);

    /**
     * @brief Return how much earlier than its blocks plus @c tail_us an instance ends.
     *
     * The quiet tail less @c quiet_margin_us, rounded down to @c raster_us, at
     * most @c gap_us plus @c tail_us and at least 0; 0 when
     * @c quiet_margin_us is negative. An instance that ends this early plays
     * its blocks plus @c tail_us plus @c gap_us less this.
     */
    int pulseg_segment_early_end_us(const pulseg_sequencer_timing *timing, int quiet_tail_us);

    /**
     * @brief Check that every segment instance of a scan keeps the time its file states.
     *
     * Walks the scan as it plays, prescan-only subsequences left out. Every
     * active instance (one that is not a pure delay) costs the sequencer's
     * gap and tail, which it gives back by ending early inside its quiet tail
     * (pulseg_segment_early_end_us()), the silence it ends on: covered when
     * that tail is at least @c gap_us plus @c tail_us plus
     * @c quiet_margin_us. Otherwise the pure delay that follows gives back
     * what is left, together with its own gap, and must still wait
     * @c min_wait_us on the raster; a delay that waits for an input trigger
     * keeps its time, whatever the instance before it. An instance whose
     * dynamic pure delays at its end play shorter than its definition's ends
     * on that shorter silence. The last instance of the scan is followed by
     * nothing.
     *
     * Every active instance, a prescan-only subsequence's included, must also
     * end its blocks no earlier than its digital outputs end plus
     * @c trigger_tail_us: the playout cannot finish one past the instance.
     *
     * @param[in]  coll   Loaded collection.
     * @param[in]  timing The sequencer's segment timing; its gap and tail on its raster.
     * @param[out] diag   Optional: names the segment and subsequence, the file block
     *                    it ends on, what its quiet tail counts from and the silence
     *                    missing; the pure delay that cannot give the gap back; or
     *                    the file block of the digital output and how far past the
     *                    segment's end it keeps the playout busy.
     * @return PULSEG_SUCCESS; PULSEG_ERR_SEG_GAP_UNCOVERED at the first instance
     *         that cannot keep its time; PULSEG_ERR_SEG_OUTPUT_PAST_END at the
     *         first whose digital output outlasts it; PULSEG_ERR_INVALID_ARGUMENT
     *         for a gap or tail off the raster.
     */
    int pulseg_check_segment_joins(const pulseg_collection *coll,
                                   const pulseg_sequencer_timing *timing,
                                   pulseg_diagnostic *diag);

    /**
     * @brief Return the time a scan plays under a sequencer's segment timing.
     *
     * Walks the scan table as the scan plays it, prescan-only subsequences
     * left out: every active instance plays its gap and tail less what it
     * ends early by, and every pure delay plays pulseg_delay_wait_us() and
     * its gap. A delay waits when its block waits for an input trigger. A
     * scan pulseg_check_segment_joins() accepts plays its blocks' time, but
     * for the delays that wait for a trigger and the gap after its last
     * instance, which its silence need not cover.
     *
     * @param[in]  coll   Loaded collection.
     * @param[in]  timing The sequencer's segment timing.
     * @param[out] info   Receives the times.
     * @return PULSEG_SUCCESS on success, negative error code on failure.
     */
    int pulseg_get_played_time(const pulseg_collection *coll, const pulseg_sequencer_timing *timing,
                               pulseg_played_time *info);

    /* ================================================================== */
    /*  Segment table getters (copy to caller buffer)                     */
    /* ================================================================== */

    /**
     * @brief Get canonical segment-ID sequence for vendor gradient-heating checks.
     *
     * One entry per segment position of the canonical playback unit (the
     * TR window's segments, in playback order).
     *
     * If @p out_ids is NULL, the function returns the required count only.
     * Otherwise, @p out_ids must point to a buffer of at least that many ints.
     *
     * @param[in]  coll        Loaded collection.
     * @param[out] out_ids     Output buffer, or NULL for count query.
     * @param[in]  subseq_idx  Subsequence index.
     * @return Number of IDs (>= 0), or negative error code.
     */
    int pulseg_get_canonical_segment_sequence(
        const pulseg_collection *coll,
        int *out_ids,
        int subseq_idx);

    /* ================================================================== */
    /*  RF getters                                                        */
    /* ================================================================== */

    /**
     * @brief Get RF statistics for a unique RF definition.
     * @return PULSEG_SUCCESS on success.
     */
    int pulseg_get_rf_stats(
        const pulseg_collection *coll,
        pulseg_rf_stats *stats,
        int subseq_idx,
        int rf_idx);

    /**
     * @brief Get per-block RF definition IDs for one TR.
     *
     * @p out_rf_ids must point to a pre-allocated array of tr_size ints.
     * Blocks without RF get -1.
     * @return tr_size on success, negative error code on failure.
     */
    int pulseg_get_tr_rf_ids(const pulseg_collection *coll, int *out_rf_ids, int subseq_idx);

    /**
     * @brief Build an ordered array of RF stats for the canonical TR.
     *
     * Walks the canonical RF playback unit for the specified subsequence and,
     * for each block that carries an RF event, hard-copies the base rf_stats,
     * then patches event-specific amplitude-dependent fields from the actual
     * amplitude at that block position, and sets num_instances to the
     * repetition count for that canonical unit.
     *
     * Canonical-unit rules: one imaging TR when every unit is a structural
     * TR, one full pass (average expansion included) when a non-TR-shaped
     * section folds the pass into the unit of analysis.
     *
     * The library allocates @p *out_pulses via PULSEG_ALLOC(); the caller
     * must release it with PULSEG_FREE() when done.  On return @p *out_pulses is NULL if the canonical
     * unit contains no RF events.
     *
     * @param[in]  coll          Loaded collection.
     * @param[out] out_pulses    Set to a malloc'd array; caller must free().
     * @param[in]  subseq_idx    Subsequence index.
     * @return Number of RF entries (>= 0), or negative error code.
     */
    int pulseg_get_rf_array(
        const pulseg_collection *coll,
        pulseg_rf_stats **out_pulses,
        int subseq_idx);

    /**
     * @brief Build an ordered array of RF event identities for the canonical TR,
     * index-aligned with pulseg_get_rf_array() (same count, same walk order:
     * events[i] describes the same occurrence as out_pulses[i]).
     *
     * The library allocates @p *out_events via PULSEG_ALLOC(); the caller
     * must release it with PULSEG_FREE() when done.
     *
     * @param[in]  coll        Loaded collection.
     * @param[out] out_events  Set to a malloc'd array; caller must free().
     * @param[in]  subseq_idx  Subsequence index.
     * @return Number of RF entries (>= 0), or negative error code.
     */
    int pulseg_get_rf_event_array(
        const pulseg_collection *coll,
        pulseg_rf_event **out_events,
        int subseq_idx);

    /**
     * @brief How long a subsequence plays, its shortest and longest whole
     * repetition and its hyper-repetition, every block for its own duration.
     *
     * The hyper-repetition is the shortest run of copies whose durations
     * repeat over all of them, exactly in us: one copy where every copy lasts
     * the same, five for a five-slice packet whose last slice carries the
     * pad.  Linear in the execution stream; allocates two words per copy.
     *
     * @param[in]  coll        Loaded collection, with its execution stream.
     * @param[out] out         Overwritten.
     * @param[in]  subseq_idx  Subsequence index.
     * @return PULSEG_SUCCESS, or a negative error code.
     */
    int pulseg_get_tr_timing(
        const pulseg_collection *coll,
        pulseg_tr_timing *out,
        int subseq_idx);

    /**
     * @brief The span of a subsequence's timeline over which its RF plays are
     * averaged against a window, as plays per pulse of the repetition.
     *
     * Each play is placed at the start of its block, every block timed at its
     * own duration, and weighs @p weights[k], k being its pulse in the
     * repetition as pulseg_get_rf_array() orders them. Where the
     * hyper-repetition repeats and is shorter than @p window_us, it is the
     * span: every window averages what it does, and weighed by
     * pulseg_get_rf_array(), every repetition plays at the worst repetition
     * instance's amplitudes. Otherwise a subsequence no
     * longer than the window is the span. Otherwise, of the half-open spans of
     * @p window_us starting at a play, or ending at the subsequence's end, the
     * one of largest total weight is taken, the earliest on a tie: plays are
     * costed by count, so the span needs no whole segment instances. Two
     * passes over the execution stream, no allocation.
     *
     * @param[in]  coll         Loaded collection, with its execution stream.
     * @param[in]  subseq_idx   Subsequence index.
     * @param[in]  timing       Its pulseg_get_tr_timing().
     * @param[in]  window_us    Averaging window, us; > 0.
     * @param[in]  weights      Energy of one play of each pulse of the repetition.
     * @param[in]  num_weights  Pulses in the repetition.
     * @param[out] counts       num_weights entries: plays of each pulse in the span.
     * @param[out] start_us     Where the span starts; may be NULL.
     * @param[out] span_us      Its duration, the one to average over; may be NULL.
     * @return Plays in the span (0 without RF), or a negative error code.
     */
    int pulseg_get_rf_window(
        const pulseg_collection *coll,
        int subseq_idx,
        const pulseg_tr_timing *timing,
        double window_us,
        const double *weights,
        int num_weights,
        int *counts,
        double *start_us,
        double *span_us);

    /**
     * @brief Return decompressed RF magnitude waveform (multi-channel).
     *
     * Returns an array of num_channels pointers, each pointing to
     * num_samples floats.  The waveform is normalised to a peak of about 1.0.
     * Use pulseg_get_rf_initial_amplitude_hz() and
     * pulseg_get_rf_max_amplitude_hz() for the physical scale.
     * Caller must free each result[ch] with PULSEG_FREE, then
     * free the result pointer itself with PULSEG_FREE.
     */
    float **pulseg_get_rf_magnitude(
        const pulseg_collection *coll,
        int *num_channels,
        int *num_samples,
        int seg_idx,
        int blk_idx);

    /**
     * @brief Return decompressed RF phase waveform (cycles, multi-channel).
     *
     * Returns an array of num_channels pointers, each pointing to
     * num_samples floats: the phase in cycles, as Pulseq stores an RF phase
     * shape, so that 2 pi times a sample is its phase in radians.  Caller
     * must free each result[ch] with PULSEG_FREE, then the result pointer
     * with PULSEG_FREE.
     */
    float **pulseg_get_rf_phase(
        const pulseg_collection *coll,
        int *num_channels,
        int *num_samples,
        int seg_idx,
        int blk_idx);

    /**
     * @brief Return RF time-point array (us, per-channel).
     *
     * For multi-channel RF the tiled time shape is truncated to the
     * first channel (all channels share the same time base).
     * Caller must free the returned array with PULSEG_FREE.
     */
    float *pulseg_get_rf_time_us(const pulseg_collection *coll, int seg_idx, int blk_idx);

    /** @brief Return initial RF amplitude (Hz) from the max-energy segment instance. */
    float pulseg_get_rf_initial_amplitude_hz(
        const pulseg_collection *coll,
        int seg_idx,
        int blk_idx);

    /** @brief Return peak RF amplitude (Hz) from the definition (unsigned max). */
    float pulseg_get_rf_max_amplitude_hz(const pulseg_collection *coll, int seg_idx, int blk_idx);

    /**
     * @brief Return decompressed RF magnitude waveform, keyed by RF
     * definition rather than by (seg, blk) -- one lookup per unique
     * definition. Same semantics/ownership as pulseg_get_rf_magnitude().
     * Returns NULL on bad subseq_idx/rf_def_id or absent shape.
     */
    float **pulseg_get_rf_def_magnitude(
        const pulseg_collection *coll,
        int *num_channels,
        int *num_samples,
        int subseq_idx,
        int rf_def_id);

    /**
     * @brief Return decompressed RF phase waveform (cycles), keyed by RF
     * definition. Same semantics/ownership as pulseg_get_rf_phase(). NULL if
     * the definition has no phase shape (a common phase, not encoded as one).
     */
    float **pulseg_get_rf_def_phase(
        const pulseg_collection *coll,
        int *num_channels,
        int *num_samples,
        int subseq_idx,
        int rf_def_id);

    /**
     * @brief Return RF time-point array (us), keyed by RF definition.
     * NULL if the definition has no time shape (uniform raster; caller
     * should fall back to a constant dt = duration_us / num_samples).
     * Caller must free the returned array with PULSEG_FREE.
     */
    float *pulseg_get_rf_def_time(
        const pulseg_collection *coll,
        int *num_samples,
        int subseq_idx,
        int rf_def_id);

    /* ================================================================== */
    /*  Gradient getters (waveform data only)                             */
    /* ================================================================== */

    /**
     * @brief Return decompressed gradient amplitude waveforms (normalised).
     *
     * Waveforms are normalised to a peak of about 1.0.  Use
     * pulseg_get_grad_initial_amplitude_hz_per_m() and
     * pulseg_get_grad_max_amplitude_hz_per_m() for the physical scale.
     * For multi-shot gradients, returns one waveform per shot.
     * All shots share the same number of samples.
     * Caller must free the returned array with PULSEG_FREE.
     */
    float **pulseg_get_grad_amplitude(
        const pulseg_collection *coll,
        int *num_shots,
        int *num_samples,
        int seg_idx,
        int blk_idx,
        int axis);

    /** @brief Return initial amplitude of a gradient event (Hz/m). */
    float pulseg_get_grad_initial_amplitude_hz_per_m(
        const pulseg_collection *coll,
        int seg_idx,
        int blk_idx,
        int axis);

    /** @brief Return initial shot ID for a gradient event. */
    int pulseg_get_grad_initial_shape_id(
        const pulseg_collection *coll,
        int seg_idx,
        int blk_idx,
        int axis);

    /** @brief Return peak gradient amplitude (Hz/m, unsigned) from the definition. */
    float pulseg_get_grad_max_amplitude_hz_per_m(
        const pulseg_collection *coll,
        int seg_idx,
        int blk_idx,
        int axis);

    /**
     * @brief Return gradient time-point array (us).
     *
     * The number of time points matches the amplitude waveform returned
     * by pulseg_get_grad_amplitude (or 3/4 for trapezoids).
     * Caller must free the returned array with PULSEG_FREE.
     */
    float *pulseg_get_grad_time_us(
        const pulseg_collection *coll,
        int seg_idx,
        int blk_idx,
        int axis);

    /**
     * @brief Return the gradient waveform the block at the cursor plays on one axis.
     *
     * pulseg_get_grad_amplitude() and pulseg_get_grad_time_us() answer for a
     * segment position through its representative (max-energy) instance.
     * This answers for the instance at the cursor, whose shape may differ
     * from the representative's: the interleaves of a spiral drawn as
     * distinct shapes occupy one segment position.
     *
     * @param[in]  coll       Loaded collection, cursor on a block.
     * @param[in]  axis       PULSEG_GRAD_AXIS_X, _Y or _Z.
     * @param[out] amplitude  Normalised waveform, to be multiplied by the
     *                        instance's amplitude; a trapezoid is its 3 or 4
     *                        corners.
     * @param[out] time_us    Time of each sample from the gradient's start, as
     *                        pulseg_get_grad_time_us() gives it.
     * @return The sample count, 0 when the block plays no gradient on the
     *         axis, or a negative error code.  The caller frees both arrays
     *         with PULSEG_FREE.
     */
    int pulseg_get_cursor_grad_waveform(
        const pulseg_collection *coll,
        int axis,
        float **amplitude,
        float **time_us);

    /* ================================================================== */
    /*  Waves                                                             */
    /* ================================================================== */

    /**
     * @brief Return how many waves a subsequence plays.
     *
     * A block at a position that plays waves plays, on each axis, the
     * combination of its three gradients its rotation makes, the identity
     * without one.  A position plays waves where its blocks carry a rotation,
     * or play a gradient definition or shape other than the one its events
     * are prepared with; the IR keeps each distinct combination once.  An
     * instance names its wave in pulseg_block_instance::wave_id, and a
     * position the longest wave it plays in pulseg_block_info::wave_points,
     * and the span each of them covers.  Loaded by every cache path.
     *
     * @return The wave count, or a negative error code.
     */
    int pulseg_get_num_waves(const pulseg_collection *coll, int subseq_idx);

    /**
     * @brief Return one wave on one axis, normalised to unit peak.
     *
     * Axis @p out_axis of wave @p wave_idx plays
     * sum_d R[out_axis][d] * ratio[d] * w_d(t), with w_d the block's
     * normalised gradient on logical axis d: this function returns it divided
     * by its largest magnitude, which it stores in @p out_peak.  An instance
     * plays it at pulseg_block_instance::wave_amp_hz_per_m.
     *
     * Where every driven axis is a trapezoid or an arbitrary gradient with a
     * time shape, the wave is piecewise linear through the union of their
     * corner times, which reproduces each exactly.  Where one axis is sampled
     * on the gradient raster, every axis is evaluated at the centres of that
     * raster instead, over the span of all of them, and the wave holds its
     * first and last values over the half intervals at its two ends: those
     * edges are its first and last points.
     *
     * @param[out] out_time_us    Point times, us from the block's start;
     *                            with @p out_amp NULL as well, only
     *                            @p out_num_points is set.
     * @param[out] out_amp        Normalised amplitude at each point.
     * @param[in]  max_points     Room in both arrays.
     * @param[out] out_num_points Points the wave has, the same on every axis.
     * @param[out] out_peak       Largest magnitude of the combination, before
     *                            normalisation, 0 on an axis the rotation
     *                            leaves silent; may be NULL.
     * @return PULSEG_SUCCESS, PULSEG_ERR_INDEX when the arrays are too small
     *         (with @p out_num_points set), or a negative error code.
     */
    int pulseg_materialize_wave(
        const pulseg_collection *coll,
        int subseq_idx,
        int wave_idx,
        int out_axis,
        float *out_time_us,
        float *out_amp,
        int max_points,
        int *out_num_points,
        float *out_peak);

    /**
     * @brief Sample one axis of a wave on a playout's gradient raster.
     *
     * Writes the wave pulseg_materialize_wave() returns, normalised to unit
     * peak, at the centres start_us + (i + 0.5) raster_us of @p num_samples
     * raster intervals: linear between its points, zero outside them.  What
     * a playout loads into the region pulseg_get_wave_plan() assigns, from
     * that region's start_us, once pulseg_wave_samples() converts it.
     *
     * @return PULSEG_SUCCESS or a negative error code.
     */
    int pulseg_sample_wave(
        const pulseg_collection *coll,
        int subseq_idx,
        int wave_idx,
        int out_axis,
        float start_us,
        float raster_us,
        long num_samples,
        float *out);

    /**
     * @brief Copy the layout of a collection's waves in a playout's waveform
     * memory.
     *
     * The conversion lays the waves out for the budget it is given, and the
     * cache carries the layout.  Every wave is held at once
     * (PULSEG_WAVES_RESIDENT) where that fits the budget on every axis, and
     * otherwise each segment position that plays waves holds a ring of
     * budget.slots slots (PULSEG_WAVES_STREAMED): the n-th instance of a
     * segment plays slot n % budget.slots.  With a load rate, a streamed
     * layout is one whose loading keeps up: the waves of each instance are
     * loaded once the loading before them has ended and the instance
     * budget.slots - 1 before it has started, and before it starts, on the
     * playout's timeline scaled by the headroom.  The conversion refuses a
     * layout that does not.
     *
     * @param[in]  coll    Loaded collection; COMMON suffices.
     * @param[in]  budget  The playout's budget, which has to be the one the
     *                     layout was made for unless the collection plays no
     *                     wave; NULL takes the layout whatever its budget.
     * @param[out] plan    Overwritten; release with pulseg_free_wave_plan(),
     *                     whatever the result.
     * @param[out] diag    States both budgets on a mismatch; may be NULL.
     * @return PULSEG_SUCCESS; PULSEG_ERR_WAVE_BUDGET when the layout was made
     *         for another budget; or another negative error code.
     */
    int pulseg_get_wave_plan(
        const pulseg_collection *coll,
        const pulseg_wave_budget *budget,
        pulseg_wave_plan *plan,
        pulseg_diagnostic *diag);

    /** @brief Release what pulseg_get_wave_plan() allocated and reset @p plan. */
    void pulseg_free_wave_plan(pulseg_wave_plan *plan);

    /* ================================================================== */
    /*  Gradients of the heaviest stretches                               */
    /* ================================================================== */

    /**
     * @brief Return the gradients of one of a subsequence's stretches, as
     * corner points.
     *
     * The stretches are what a scanner's gradient-heating model is evaluated
     * on, each as if played without end and against its own duration:
     * PULSEG_STRETCH_HEAVIEST, and PULSEG_STRETCH_HEAVIEST_REPETITION, which
     * holds a short burst the other averages out.  The repetition of most
     * gradient energy is, of the repetitions the execution stream holds from
     * its first block, the one over which the squared gradient summed over
     * the axes integrates to the most, the earliest on a tie.  Energy is the
     * same whatever the rotations, so neither choice depends on them.
     *
     * The blocks play with their own amplitudes, shapes, rotations and
     * durations.  The points run from 0, zero where no gradient plays at the
     * stretch's start, to its duration, zero where none plays up to its end;
     * where one block's gradient meets the next's, the later block's corner
     * stands.  The conversion computes them, and the cache carries them.
     *
     * @param[in]  coll        Loaded collection; COMMON suffices.
     * @param[out] out         Overwritten; release with
     *                         pulseg_corner_point_stream_free().
     * @param[out] diag        Diagnostic on failure; may be NULL.
     * @param[in]  subseq_idx  Subsequence index.
     * @param[in]  stretch     PULSEG_STRETCH_HEAVIEST or
     *                         PULSEG_STRETCH_HEAVIEST_REPETITION.
     * @return PULSEG_SUCCESS, or a negative error code.
     */
    int pulseg_get_gradient_stretch(
        const pulseg_collection *coll,
        pulseg_corner_point_stream *out,
        pulseg_diagnostic *diag,
        int subseq_idx,
        int stretch);

    /** @brief Release what pulseg_get_gradient_stretch() allocated and reset @p s. */
    void pulseg_corner_point_stream_free(pulseg_corner_point_stream *s);

    /**
     * @brief Sample one axis of a corner-point stream on a raster.
     *
     * Writes the gradient at the centres (i + 0.5) raster_us of
     * @p num_samples raster intervals from the stream's start, in Hz/m, zero
     * outside its points: what an acoustic model transforms.
     *
     * @return PULSEG_SUCCESS, or a negative error code.
     */
    int pulseg_sample_corner_points(
        const pulseg_corner_point_stream *s,
        int axis,
        float raster_us,
        long num_samples,
        float *out);

    /**
     * @brief Return the phase modulation of the ADC the block at the cursor plays.
     *
     * The receiver phase of sample i is the ADC phase offset, plus its
     * frequency offset times the time since the ADC's start, plus
     * @p phase_rad[i].  A readout under a gradient that varies carries one
     * when it is moved off the isocentre, so that it is demodulated to the
     * prescribed field-of-view centre; a playout whose receiver cannot vary
     * its phase within a readout applies it to the samples before they are
     * sent.
     *
     * @param[in]  coll       Loaded collection, cursor on a block.
     * @param[out] phase_rad  One phase per ADC sample, in radians; the caller
     *                        frees it with PULSEG_FREE.
     * @return The sample count, 0 when the block acquires nothing or its ADC
     *         carries no modulation, or a negative error code.
     */
    int pulseg_get_cursor_adc_phase_modulation(const pulseg_collection *coll, float **phase_rad);

    /* ================================================================== */
    /*  Label getters                                                     */
    /* ================================================================== */

    /** @brief Return label limits (min/max per label type) for a subsequence. */
    int pulseg_get_label_limits(
        const pulseg_collection *coll,
        pulseg_label_limits *limits,
        int subseq_idx);

    /**
     * @brief Get label values for a specific ADC occurrence.
     *
     * @p out_values must point to a pre-allocated array of at least
     * subseq_info.num_label_columns ints.
     *
     * @return PULSEG_SUCCESS on success, negative error code on failure.
     */
    int pulseg_get_adc_label(
        const pulseg_collection *coll,
        int *out_values,
        int subseq_idx,
        int occurrence_idx);

    /* ================================================================== */
    /*  Block cursor / iterator                                           */
    /* ================================================================== */

    /**
     * @brief Advance the block cursor to the next block.
     * @return PULSEG_CURSOR_BLOCK or PULSEG_CURSOR_DONE.
     */
    int pulseg_cursor_next(pulseg_collection *coll);

    /**
     * @brief Advance the cursor and fetch the new block's info in one call.
     *
     * Convenience wrapper over pulseg_cursor_next() + pulseg_cursor_get_info()
     * for the common iteration pattern:
     * @code
     *   while (pulseg_cursor_advance(coll, &info) == PULSEG_CURSOR_BLOCK) { ... }
     * @endcode
     *
     * @return PULSEG_CURSOR_BLOCK (info filled), PULSEG_CURSOR_DONE (end of
     *         collection), or a negative error code if info retrieval failed.
     */
    int pulseg_cursor_advance(pulseg_collection *coll, pulseg_cursor_info *info);

    /**
     * @brief Reset the cursor to the last marked position.
     *
     * Rewinds the cursor by the number of blocks advanced since the last
     * pulseg_cursor_mark() call (or since the start of the current
     * subsequence if no mark was set).  Typically used for PMC rescan.
     */
    void pulseg_cursor_rewind(pulseg_collection *coll);

    /**
     * @brief Bookmark the current cursor position.
     *
     * Sets the rewind anchor so that a subsequent pulseg_cursor_rewind()
     * returns to this position.  Call at each TR boundary to enable
     * single-TR rescans.
     */
    void pulseg_cursor_mark(pulseg_collection *coll);

    /**
     * @brief Rewind the cursor to the absolute start of the collection.
     *
     * Unlike pulseg_cursor_rewind() (which is a relative rewind-to-mark),
     * this resets sequence_index as well, so a collection whose cursor has
     * already reached PULSEG_CURSOR_DONE can be traversed again from the
     * top.  Use before replaying a loaded collection, e.g. for the scan after
     * a prescan.
     */
    void pulseg_cursor_reset(pulseg_collection *coll);

    /**
     * @brief Place the cursor so that the next pulseg_cursor_next() lands on
     *        one position.
     *
     * Also the rewind anchor, as pulseg_cursor_mark() sets it.  A playout
     * that plays a segment instance out of stream order, as the prescan tour
     * does, seeks to its first block.
     *
     * @return PULSEG_SUCCESS, or PULSEG_ERR_INDEX if either index is out of
     *         range, leaving the cursor where it was.
     */
    int pulseg_cursor_seek(pulseg_collection *coll, int subseq_idx, int exec_stream_position);

    /**
     * @brief Get the resolved block instance at the current cursor position.
     * @return PULSEG_SUCCESS on success, error code if cursor is done.
     */
    int pulseg_get_block_instance(const pulseg_collection *coll, pulseg_block_instance *inst);

    /**
     * @brief Get the resolved block instance at an arbitrary position.
     *
     * The random-access form of pulseg_get_block_instance(): it resolves
     * the same per-instance view (PulSeg SegmentInstance, spec 3.3 --
     * amplitude / phase / frequency / shot index / rotation / duration)
     * without moving, or depending on, the cursor.
     *
     * This is a VIEW over the existing tables: nothing is stored per
     * instance, the values are read from the block/RF/gradient/ADC tables
     * on each call.
     *
     * @param[in]  coll                 Loaded collection.
     * @param[out] inst                 Filled with the resolved instance.
     * @param[in]  subseq_idx           0-based subsequence index.
     * @param[in]  exec_stream_position Position in that subsequence's
     *                                  execution stream.
     * @return PULSEG_SUCCESS, or an error code if either index is out of
     *         range.
     */
    int pulseg_get_block_instance_at(
        const pulseg_collection *coll,
        pulseg_block_instance *inst,
        int subseq_idx,
        int exec_stream_position);

    /**
     * @brief Return the input trigger the segment instance at a position waits for.
     *
     * The Pulseq channel code (1 physio1, 2 physio2) of the trigger of the
     * first of the instance's blocks that waits for an input trigger. The
     * segment's own pulseg_segment_info::trigger_channel says only that one of
     * its instances waits: a delay that waits for a trigger and one that does
     * not share a definition. pulseg_playout_scan() sets
     * pulseg_playout_segment::trigger_channel from it.
     *
     * @param[in] coll                 Loaded collection.
     * @param[in] subseq_idx           0-based subsequence index.
     * @param[in] exec_stream_position Position of the instance's first block in
     *                                 that subsequence's execution stream.
     * @return The channel code; -1 where no block of the instance waits for a
     *         trigger or an index is out of range.
     */
    int pulseg_get_instance_trigger_channel(const pulseg_collection *coll, int subseq_idx,
                                            int exec_stream_position);

    /**
     * @brief Get position and context metadata at the current cursor block.
     *
     * Returns segment boundaries, TR boundaries, trigger/NAV status, and
     * the scan-table position needed for freq-mod library lookup.
     *
     * @param[in]  coll  Loaded collection.
     * @param[out] info  Filled with cursor metadata.
     * @return PULSEG_SUCCESS on success.
     */
    int pulseg_cursor_get_info(const pulseg_collection *coll, pulseg_cursor_info *info);

    /* ================================================================== */
    /*  Unique-block and segment-block getters                            */
    /* ================================================================== */

    /**
     * @brief Return the number of unique block definitions for a subsequence.
     *
     * @param[in]  coll        Loaded collection.
     * @param[in]  subseq_idx  0-based subsequence index.
     * @return Number of unique blocks (>= 0), or negative error code.
     */
    int pulseg_get_num_unique_blocks(const pulseg_collection *coll, int subseq_idx);

    /**
     * @brief Return the number of deduplicated segment definitions for a
     * subsequence (<= the pre-dedup segment position count).
     *
     * @param[in]  coll        Loaded collection.
     * @param[in]  subseq_idx  0-based subsequence index.
     * @return Number of unique segments (>= 0), or negative error code.
     */
    int pulseg_get_num_unique_segments(const pulseg_collection *coll, int subseq_idx);

    /**
     * @brief Return the 1-based .seq block ID for the n-th unique block.
     *
     * This is the key into pypulseq's block_events / Pulseq MATLAB toolbox
     * block_events table.  The ID corresponds to the FIRST occurrence of
     * that unique block pattern in the original .seq file.
     *
     * @param[in]  coll        Loaded collection.
     * @param[in]  subseq_idx  0-based subsequence index.
     * @param[in]  blk_def_idx 0-based index into the unique block list.
     * @return 1-based block ID (> 0), or negative error code.
     */
    int pulseg_get_unique_block_id(const pulseg_collection *coll, int subseq_idx, int blk_def_idx);

    /**
     * @brief Copy unique-block-definition indices for a segment.
     *
     * For segment @p seg_idx, writes @c segment_info.num_blocks indices
     * to @p out_ids.  Each value is a 0-based index into the unique block
     * list (suitable for passing to pulseg_get_unique_block_id).
     *
     * @param[in]  coll      Loaded collection.
     * @param[out] out_ids   Caller buffer (at least num_blocks ints).
     * @param[in]  seg_idx   Global segment index.
     * @return Number of IDs written (>= 0), or negative error code.
     */
    int pulseg_get_segment_block_def_indices(
        const pulseg_collection *coll,
        int *out_ids,
        int seg_idx);

    /* ================================================================== */
    /*  Subsequence-local segment layout                                  */
    /* ================================================================== */

    /**
     * @brief Fill a pulseg_segment_layout for a subsequence-local unique
     * segment, resolving its deduplicated global index and (if a scan
     * table is available) the start block of its max-energy instance.
     *
     * @param[in]  coll           Loaded collection.
     * @param[out] info           Filled with the resolved layout.
     * @param[in]  subseq_idx     0-based subsequence index.
     * @param[in]  local_seg_idx  0-based index into that subsequence's own
     *                            (pre-dedup) segment_definitions array.
     * @return PULSEG_SUCCESS on success, negative error code on failure.
     */
    int pulseg_get_subseq_segment_layout(
        const pulseg_collection *coll,
        pulseg_segment_layout *info,
        int subseq_idx,
        int local_seg_idx);

    /**
     * @brief Copy resolved .seq block indices for a subsequence-local
     * segment into a caller-supplied buffer.
     *
     * Prefers the max-energy scan instance (pulseg_segment_layout.-
     * max_energy_start_block via the execution stream); falls back to the
     * segment definition's own start_block when no scan table is
     * available. If any resolved index would be out of range, nothing is
     * written and the function returns 0 (not a partial result).
     *
     * @param[in]  coll           Loaded collection.
     * @param[out] out_indices    Buffer of at least num_blocks ints (see
     *                            pulseg_get_subseq_segment_layout()).
     * @param[in]  subseq_idx     0-based subsequence index.
     * @param[in]  local_seg_idx  0-based index into that subsequence's own
     *                            (pre-dedup) segment_definitions array.
     * @return Number of indices written (>= 0), or negative error code.
     */
    int pulseg_get_subseq_segment_block_indices(
        const pulseg_collection *coll,
        int *out_indices,
        int subseq_idx,
        int local_seg_idx);

#ifdef __cplusplus
}
#endif

#endif /* PULSEG_COLLECTION_H */
