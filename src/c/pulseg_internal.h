/**
 * @file pulseg_internal.h
 * @brief Private types and cross-translation-unit helpers of the pulseg core.
 *
 * NOT part of the public API: it lives under @c src/c/, outside the public
 * @c src/c/include/ tree, and is reachable only by a target that opts into the
 * private include directory. Everything declared here may change without
 * notice.
 *
 * Naming rule enforced across the library:
 *   - @c pulseg_  ... public, declared in @c src/c/include/pulseg/
 *   - @c pulseg__ ... private but shared across .c files, declared here
 *   - unprefixed  ... file-static, declared and defined in one .c file
 */

#ifndef PULSEG_INTERNAL_H
#define PULSEG_INTERNAL_H

#include <math.h>
#include <stdio.h>

#include "pulseg_config.h"
#include "pulseg_types.h"
#include "pulseg_io.h"

/* Error codes are public (pulseg_errors.h, included via pulseg_types.h). */

/* ================================================================== */
/*  Constants moved from public header (implementation details)       */
/* ================================================================== */
#define PULSEG_MAX_RF_SHIM_CHANNELS 64

/* pulseq_definition and pulseq_trigger_event (used below by pointer in
 * pulseg_sequence_descriptor) are defined in pulseg_io.h, included above. */

/* ================================================================== */
/*  Segment timing anchors (internal)                                 */
/* ================================================================== */
typedef struct pulseg_segment_rf_anchor
{
    int block_offset;        /* block index within segment         */
    float start_us;          /* RF start time within segment (us)  */
    float end_us;            /* RF end time within segment (us)    */
    float isocenter_us;      /* RF centre within segment (us)      */
    float base_amplitude_hz; /* base RF amplitude (Hz)             */
    int rf_use;              /* PULSEG_RF_USE_*                 */
} pulseg_segment_rf_anchor;

typedef struct pulseg_segment_adc_anchor
{
    int block_offset; /* block index within segment         */
    float start_us;   /* ADC start time within segment (us) */
    float end_us;     /* ADC end time within segment (us)   */
} pulseg_segment_adc_anchor;

/* pulseq_shape is defined in pulseg_types.h (public, leaf type).
 * pulseq_trigger_event is defined in pulseg_io.h (embedded by value in
 * pulseq_block); PULSEQ_TRIGGER_EVENT_INIT lives there too. */

/* ================================================================== */
/*  RF definitions and table                                          */
/* ================================================================== */
typedef struct pulseg_rf_definition
{
    int id;
    int mag_shape_id;
    int phase_shape_id;
    int time_shape_id;
    int delay;
    int num_channels;      /* 1 for standard, >1 for dynamic pTx */
    pulseg_rf_stats stats; /* always present (runtime vendor check) */
} pulseg_rf_definition;

typedef struct pulseg_rf_table_element
{
    int id;
    float amplitude;    /* Hz */
    float freq_offset;  /* Hz */
    float phase_offset; /* rad */
    int rf_use; /* PULSEG_RF_USE_* (0 = unknown) */
} pulseg_rf_table_element;

/* ================================================================== */
/*  RF shim definitions (parallel transmit channel weights)           */
/* ================================================================== */
typedef struct pulseg_rf_shim_definition
{
    int id;
    int num_channels;
    float magnitudes[PULSEG_MAX_RF_SHIM_CHANNELS];
    float phases[PULSEG_MAX_RF_SHIM_CHANNELS]; /* rad */
} pulseg_rf_shim_definition;

/* ================================================================== */
/*  Gradient definitions and table                                    */
/* ================================================================== */

/*
 * One representative instance of a gradient definition.
 *
 * A definition is played many times, at different amplitudes and -- for an
 * arbitrary gradient -- with different waveforms.  The per-instance shape id
 * lives in the grad table (and so in the exec stream); what the definition
 * keeps is the instance safety has to look at when it cannot look at the
 * instance that actually plays.
 *
 * `spectral` maximises the second moment of
 *
 *     S(f) = |Gx(f)|^2 + |Gy(f)|^2 + |Gz(f)|^2
 *
 * -- rotation-invariant, because a rotation sends G to RG and R preserves
 * norms, which is what lets it rank instances without the rotation
 * confounding the comparison.  Parseval turns it into a time-domain integral
 * of (dg/dt)^2 that needs no FFT: PNS, mechanical resonance, SPL.
 *
 * Selection is per definition, i.e. per axis, and S is additive over axes, so
 * maximising each axis independently bounds the maximum of the sum.  That is
 * conservative, which is the direction a safety gate has to err in.
 *
 * Two honest limits.  The second moment is broadband and mechanical resonance
 * is not, so a shape with the largest total slew energy is not necessarily the
 * worst inside a narrow resonance band, and the band-resolved check still runs
 * on the materialised waveform.  And a representative pairs the steepest shape
 * with the largest amplitude, which need not be the same instance -- so where
 * the instance that plays is known, ask it directly rather than asking the
 * definition.  Gradient heating does exactly that, via `grad_shape_energy`.
 */
typedef struct pulseg_grad_representative
{
    int shape_id;      /* pulseq shape id; 0 for a trapezoid            */
    float amplitude;   /* |amplitude| of the instance that won, Hz/m    */
    float slew_rate;   /* of the normalised waveform, 1/s               */
    float energy;      /* integral of w^2 over the event, s             */
    float first_value; /* normalised waveform at the event's start      */
    float last_value;  /* ... and at its end                            */
    float score;       /* the moment this instance maximised            */
} pulseg_grad_representative;

/* clang-format off */
#define PULSEG_GRAD_REPRESENTATIVE_INIT {0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f}
/* clang-format on */

/*
 * Bounds over every instance of a definition, for the questions a
 * representative structurally cannot answer.
 *
 * A representative is the *worst* instance by some functional.  Some checks
 * are not of that shape: "is the gradient at zero across this junction" has to
 * hold for all of them, and a peak-slew ceiling has to be an upper bound, not
 * the slew of whichever instance happened to carry the most energy.  Kept as
 * one struct so the cache writes it by sizeof and no repeated field count can
 * drift out of step with it.
 */
typedef struct pulseg_grad_aggregate
{
    float max_amplitude; /* largest |amplitude| any instance reaches  */
    float min_amplitude; /* smallest                                  */
    float max_abs_first; /* largest |first value| over the shapes used */
    float max_abs_last;  /* largest |last value|                       */
    float max_slew_rate; /* largest normalised slew, 1/s              */
} pulseg_grad_aggregate;

/* clang-format off */
#define PULSEG_GRAD_AGGREGATE_INIT {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
/* clang-format on */

typedef struct pulseg_grad_definition
{
    int id;
    int type;
    int rise_time_or_unused;
    int flat_time_or_unused;
    int fall_time_or_num_uncompressed_samples;
    int unused_or_time_shape_id;
    int delay;
    pulseg_grad_aggregate any;
    pulseg_grad_representative spectral;
} pulseg_grad_definition;

typedef struct pulseg_grad_table_element
{
    int id;
    int shape_id; /* pulseq shape id of THIS instance; 0 for a trapezoid */
    float amplitude;
} pulseg_grad_table_element;

/* ================================================================== */
/*  ADC definitions and table                                         */
/* ================================================================== */
typedef struct pulseg_adc_definition
{
    int id;
    int num_samples;
    int dwell_time;
    int delay;
} pulseg_adc_definition;

typedef struct pulseg_adc_table_element
{
    int id;
    float freq_offset;  /* Hz */
    float phase_offset; /* rad */
    int phase_shape_id; /* pulseq shape id of this instance's phase modulation (rad); 0 for none */
} pulseg_adc_table_element;

/* ================================================================== */
/*  Frequency modulation collection (opaque from public API)          */
/* ================================================================== */

/* ================================================================== */
/*  Base blocks and block table                                      */
/* ================================================================== */

/* Compile-time claim that `type` is exactly `nwords` 4-byte members with no
 * padding, so an array of it can be serialized in one call and read back the
 * same way (see write_instances/read_instances). C89, hence a negative array
 * bound rather than a static assertion: a member of another width, or one
 * added without updating the count, fails the build instead of silently
 * changing the cache layout. */
#define PULSEG_ASSERT_PACKED(type, nwords) \
    typedef char pulseg__packed_check_##type[(sizeof(type) == (nwords)*4) ? 1 : -1]

typedef struct pulseg_base_block
{
    int id;
    int duration_us;
    int rf_id;
    int gx_id;
    int gy_id;
    int gz_id;
    int adc_id; /* unique ADC definition index, -1 = no ADC */
} pulseg_base_block;

/* clang-format off */
#define PULSEG_BASE_BLOCK_INIT {0, 0, 0, 0, 0, 0, -1}
/* clang-format on */

typedef struct pulseg_block_table_element
{
    int id;
    int duration_us;
    int rf_id;
    int gx_id;
    int gy_id;
    int gz_id;
    int adc_id;
    int digitalout_id;
    int rotation_id;
    int norot_flag;
    int nopos_flag;
    int pmc_flag;
    int nav_flag;
    int rf_shim_id; /* index into rf_shim_definitions, or -1 */
    int trid;       /* sticky pulseq TRID, 0 = ungrouped (default) */
    int trid_set;   /* 1 where the block carries the TRID label itself */
    int noprescan_flag; /* 1 where the receive-gain prescan does not acquire
                           the block's readout */
} pulseg_block_table_element;

/* NOTE: digitalout_id occupies the former trigger_id position */

/* ================================================================== */
/*  TR descriptor                                                     */
/* ================================================================== */
typedef struct pulseg_tr_descriptor
{
    int tr_size;
    int num_trs;
    float tr_duration_us;
} pulseg_tr_descriptor;

/* clang-format off */
#define PULSEG_TR_DESCRIPTOR_INIT {0, 0, 0.0f}
/* clang-format on */

/* Per-segment timing summary */
typedef struct pulseg_segment_timing
{
    int num_rf_anchors;
    pulseg_segment_rf_anchor *rf_anchors;
    int num_adc_anchors;
    pulseg_segment_adc_anchor *adc_anchors;
} pulseg_segment_timing;

/* clang-format off */
#define PULSEG_SEGMENT_TIMING_INIT {0, NULL, 0, NULL}
/* clang-format on */

/* ================================================================== */
/*  Per-(segment, block-position) initial event state                 */
/* ================================================================== */
/* Resolved ONCE at parse time from the representative (max-energy) scan
 * instance of the segment, so that consumers which materialise segment
 * memory -- the pulse-generation pass and the cross-subsequence dedup key --
 * never need the O(scan-length) per-instance tables (exec_stream,
 * block_table, rf_table, grad_table).  Runtime per-instance values
 * (amplitudes actually played, wave swaps, rotations) still come from the
 * scan cursor.
 *
 * Fallback values match the pre-computation behaviour when no representative
 * instance existed: rf_amplitude_hz = the RF definition's base amplitude,
 * grad_amplitude_hz_per_m = 1.0, grad_shape_id = 0, ids = -1. */
typedef struct pulseg_block_initial_state
{
    int base_block_id;  /* base_blocks index at the representative instance, -1 */
    int digitalout_id;  /* trigger_events index at this position, -1 = none     */
    int grad_def_id[3]; /* grad_definitions index per axis, -1 = no gradient    */
    int grad_shape_id[3];
    float rf_amplitude_hz;
    float grad_amplitude_hz_per_m[3];

    /* Can this excitation be moved by a frequency offset alone?
     *
     * Set when the position has RF and every accompanying gradient holds one
     * value from the pulse's first sample to its last, as pypulseqpp's
     * Sequence.rf_gradients finds it -- so the whole pulse sees one gradient
     * vector G, and translating what it excites by dr is exactly a carrier
     * offset of G.dr.  That is the one case where prospective motion
     * correction can move a *selective* excitation at run time, which the
     * interpreter otherwise cannot do: the RF waveform is fixed at design
     * time.  A pulse with no gradient at all qualifies with G = 0: it excites
     * everything, so the offset is zero and there is nothing to get wrong.
     *
     * AND-reduced over every instance of the position, and 0 when the block
     * carries a rotation extension -- the rotated gradient is still steady, but
     * it is no longer the vector recorded here, and a wrong G moves the slab
     * to the wrong place rather than failing.
     *
     * rf_grad_level is the NORMALISED level across the pulse, per axis; the
     * physical gradient is grad_amplitude_hz_per_m (per instance) times it. */
    int rf_grad_constant;
    float rf_grad_level[3];

    /* The waves (pulseg_wave) the instances of this position play: the
     * points per axis of the longest, the span every one of them covers, in
     * us from the block's start, and a bit per axis (1 << axis) that one of
     * them drives.  All zero where the position plays none. */
    int wave_points;
    float wave_start_us;
    float wave_end_us;
    int wave_axes;
} pulseg_block_initial_state;

/* clang-format off */
#define PULSEG_BLOCK_INITIAL_STATE_INIT \
    {-1, -1, {-1, -1, -1}, {0, 0, 0}, 0.0f, {1.0f, 1.0f, 1.0f}, 0, {0.0f, 0.0f, 0.0f}, 0, \
     0.0f, 0.0f, 0}
/* clang-format on */

/* Number of 4-byte words in pulseg_block_initial_state (cache serialization). */
#define PULSEG_BLOCK_INITIAL_STATE_WORDS 20

/* ================================================================== */
/*  Wave                                                              */
/* ================================================================== */
/* The gradients a block plays as one combination per axis, at a position
 * that plays waves: one whose blocks carry a rotation, or play a gradient
 * definition or shape the position's prepared events do not hold.
 *
 * A rotation extension turns a block's gradients within the logical frame, so
 * output axis o plays sum_d c[o][d] * w_d(t), with c[o][d] = rotation[o][d] *
 * a_d: the block's three normalised waveforms w_d, weighted, with the
 * identity for a block without a rotation.  Each output axis plays on its own
 * gradient board at its own amplitude, so two blocks share an output axis's
 * waveform whenever their weights c[o][.] are proportional, the factor
 * carrying the polarity.  A spoke turned in the plane thus plays one waveform
 * at every angle, cos and sin moving into the amplitudes, and a partition
 * wave scaled per partition plays one waveform on its axis.
 *
 * The record keeps the weights of the first block that plays it, as the
 * rotation and ratio[d] = a_d / m with m the a_d of largest magnitude, sign
 * included.  A playout loads each output axis normalised to unit peak, and a
 * block plays output axis o at its own c[o][k] / (rotation[o][k] * ratio[k])
 * times peak[o], k the axis of largest weight on o in the record
 * (pulseg__wave_board_axis).
 *
 * One record per distinct (definitions, shapes, per-output-axis weight
 * directions), the directions compared to PULSEG_WAVE_RATIO_STEP.  Every field
 * is 4 bytes, so the records serialize as a packed word array. */
typedef struct pulseg_wave
{
    int grad_def[3];   /* per logical axis; -1 = not driven               */
    int shape_id[3];   /* per logical axis; 0 = trapezoid or not driven   */
    int rotation_id;   /* rotation_matrices index; -1 = identity           */
    float rotation[9]; /* row-major, logical to output axis                */
    float ratio[3];    /* a_d over the scale m                             */
    float peak[3];     /* per output axis, the combination's largest |.|   */
    int num_points;    /* materialised points per output axis              */
    float start_us;    /* first point, us from the block's start           */
    float end_us;      /* last point                                       */
} pulseg_wave;

#define PULSEG_WAVE_WORDS 25
/* Weight directions this close are one wave. */
#define PULSEG_WAVE_RATIO_STEP 1.0e-4f

/* ================================================================== */
/*  Virtual segment                                                   */
/* ================================================================== */
typedef struct pulseg_virtual_segment
{
    int start_block;
    int num_blocks;
    int *unique_block_indices;
    int *has_digitalout;
    int *has_rotation;
    int *norot_flag;
    int *nopos_flag;
    int *has_adc;          /* OR-reduced: 1 if at least one segment instance has an ADC
                              event at this block position, 0 otherwise          */
    int *is_dynamic_delay; /* OR-reduced: 1 if this block position is an adjustable
                              pure delay (see is_adjustable_delay_at) AND its duration
                              actually differs across at least two scan-table instances
                              of this segment.  0 for a "static" delay -- same duration
                              in every instance -- which needs no per-instance period
                              and is represented purely by block position/offset.       */
    pulseg_block_initial_state *initial_states; /* [num_blocks], see above */
    int max_energy_start_block;
    int trigger_id; /* segment-level physio trigger (INPUT type),
                                   index into trigger_events[], or -1          */
    int is_nav;     /* 1 if all blocks in segment are NAV          */
    pulseg_segment_timing timing;
} pulseg_virtual_segment;

/* clang-format off */
#define PULSEG_VIRTUAL_SEGMENT_INIT \
    { \
    0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, -1, 0, \
    PULSEG_SEGMENT_TIMING_INIT \
    }
/* clang-format on */

/* ================================================================== */
/*  Segment table result                                              */
/* ================================================================== */
typedef struct pulseg_segment_table_result
{
    int num_unique_segments;
    int num_main_segments;
    int *main_segment_table;
} pulseg_segment_table_result;

/* clang-format off */
#define PULSEG_SEGMENT_TABLE_RESULT_INIT {0, 0, NULL}
/* clang-format on */

/* ================================================================== */
/*  Compact execution stream                                          */
/* ================================================================== */
/* The stream pulseg__build_exec_stream emits walks the block table in
 * table order, so the block_table index advances by exactly 1.  Storing
 * (emit_start, block_start, length) per run reproduces
 * exec_stream_block_idx at a handful of ints instead of one per block.
 *
 * exec_stream_seg_id is piecewise-constant over segment instances and is
 * run-length encoded separately below. */
typedef struct pulseg_exec_run
{
    int emit_start;  /* first execution-stream position in this run     */
    int block_start; /* block_table index at emit_start                 */
    int length;      /* number of stream positions covered              */
} pulseg_exec_run;

/* ================================================================== */
/*  Sequence descriptor                                               */
/* ================================================================== */
typedef struct pulseg_sequence_descriptor
{
    float rf_raster_us;
    float grad_raster_us;
    float adc_raster_us;
    float block_raster_us;
    int enable_pmc;
    int num_gain_cal_readouts; /**< readouts of the receive-gain calibration prescan */
    int enable_sar_burst_mode; /**< the scan asks to be costed under SAR burst limits */
    float vop_sar_ratio;        /**< see pulseg_subseq_info.vop_sar_ratio */
    float vop_global_sar_ratio; /**< see pulseg_subseq_info.vop_global_sar_ratio */
    float spl_peak_db;          /**< see pulseg_subseq_info.spl_peak_db */
    float spl_average_dba;      /**< see pulseg_subseq_info.spl_average_dba */
    int prescan_only;           /**< see pulseg_subseq_info.prescan_only */
    int vendor;                /**< PULSEG_VENDOR_* runtime constant */
    /** what the cache holds its numbers as; copied from pulseg_opts */
    pulseg_vendor_profile profile;
    int label_column_map[3];   /**< copy of pulseg_opts.label_column_map at dedup time */

    float fov[3];        /**< field of view (mm), from [DEFINITIONS] FOV */
    float matrix[3];     /**< matrix size, from [DEFINITIONS] Matrix    */
    float nav_fov[3];    /**< navigator FOV (mm), from [DEFINITIONS] NavFOV */
    float nav_matrix[3]; /**< navigator matrix, from [DEFINITIONS] NavMatrix */

    int num_unique_blocks;
    pulseg_base_block *base_blocks;
    int num_blocks;
    pulseg_block_table_element *block_table;

    int num_unique_rfs;
    pulseg_rf_definition *rf_definitions;
    int rf_table_size;
    pulseg_rf_table_element *rf_table;

    /** 1 when positional RF amplitude differs across canonical TR instances
     *  and pulseg_opts.allow_variable_rf_amplitude accepted it. The RF safety
     *  model is then built from the positional-max envelope
     *  (pulseg__rf_position_max) instead of one canonical instance, so it
     *  dominates every instance in peak and in time-averaged terms alike.
     *  Serialized in the cache COMMON section. */
    int rf_amplitude_variable;

    int num_unique_grads;
    pulseg_grad_definition *grad_definitions;
    int grad_table_size;
    pulseg_grad_table_element *grad_table;

    /* Per-SHAPE statistics of the normalised waveform, indexed by pulseq
     * shape id - 1; `num_grad_shape_stats` is the shape library's size.
     * `grad_shape_slew` is the steepest normalised slew the shape reaches,
     * in 1/s, and `grad_shape_energy` the integral of its square over the
     * event, in s -- both over the shape's own time shape where it has one.
     *
     * These live here rather than on the definition because they are
     * properties of the shape alone, and because the questions they answer
     * are per instance rather than worst case: "is the gradient at zero
     * across this junction", "how steep is what plays here" and "how much
     * energy does this instance carry" all have to be asked of the instance
     * that actually plays there.  Grad definitions are deduplicated without
     * the magnitude shape id, so one definition covers every shape of equal
     * sample count, and its representative pairs the steepest shape with the
     * largest amplitude -- which need not be the same instance.
     *
     * A trapezoid has no shape id and no entry; its endpoints are zero by
     * construction, and its slew and energy both follow from its ramp times
     * (pulseg__trap_energy). */
    int num_grad_shape_stats;
    float *grad_shape_first;
    float *grad_shape_last;
    float *grad_shape_slew;
    float *grad_shape_energy;

    int num_unique_adcs;
    pulseg_adc_definition *adc_definitions;
    int adc_table_size;
    pulseg_adc_table_element *adc_table;

    int num_rf_shims;
    pulseg_rf_shim_definition *rf_shim_definitions;

    int num_rotations;
    float (*rotation_matrices)[9];

    int num_triggers;
    pulseq_trigger_event *trigger_events;

    int num_shapes;
    pulseq_shape *shapes;

    pulseg_tr_descriptor tr_descriptor;

    int num_unique_segments;
    pulseg_virtual_segment *segment_definitions;
    pulseg_segment_table_result segment_table;

    /* Scan table (expanded playback order), stored as parallel arrays of
     * length exec_stream_len. */
    int exec_stream_len;
    int *exec_stream_block_idx; /* [exec_stream_len] index into block_table */
    int *exec_stream_seg_id;    /* [exec_stream_len] segment id             */
    int *exec_stream_tr_start;  /* [exec_stream_len] 1 at the first block of each TR */

    /* Compact form of the arrays above. Built by
     * pulseg__build_exec_stream alongside them; pulseg__verify_exec_runs
     * checks the two agree position by position. */
    int num_exec_runs;
    pulseg_exec_run *exec_runs;

    /* Run-length encoding of exec_stream_seg_id over ONE period. Run r
     * covers reduced positions [seg_run_start[r], seg_run_start[r+1]) with
     * value seg_run_id[r]; seg_run_start[num_seg_runs] == seg_period.
     *
     * seg_period is chosen by MEASUREMENT, never assumed: candidate periods
     * are tested with seg_id[n] == seg_id[n % P] over the whole stream and
     * the smallest that verifies wins, falling back to seg_period ==
     * exec_stream_len (plain RLE, no periodicity claimed) when none does.
     * A sequence whose segmentation genuinely does not repeat therefore
     * still encodes correctly, just without the extra factor. */
    int num_seg_runs;
    int seg_period;
    int *seg_run_start;
    int *seg_run_id;

    /* Sequential-access hints. The scan loop walks the stream in order, so a
     * remembered run index makes the accessors O(1) amortized (check the
     * cached run, then its successor) and keeps the binary search purely as
     * a random-access fallback. Pure caches: they never change the value
     * returned, only the cost of finding it. */
    int exec_run_hint;
    int seg_run_hint;

    /* Cached TR anchor for pulseg__exec_tr_start: the stream position of
     * the first TR block (-1 when no TR was detected). */
    int tr_start_first;

    /* Per-position variable-gradient flags  [tr_size * 3].
     * Layout: flags[pos * 3 + axis] where axis 0=gx, 1=gy, 2=gz.
     * Value 1 means the gradient amplitude varies across TR instances
     * at that (position, axis); 0 means constant (or absent).  Reported by
     * pulseg_get_block_info() as gx_variable, gy_variable and gz_variable. */
    int *variable_grad_flags;

    /* Per-position RF frequency offset across TR instances [tr_size], over
     * the instances that play RF at a nonzero amplitude, by the same
     * position rule as variable_grad_flags: 1 where their least and greatest
     * offset differ by more than PULSEG_RF_FREQ_TOL_HZ, and their mean in Hz.
     * The offsets are the converted ones, the field-of-view offset included.
     * Reported on the block instance as rf_freq_variable and
     * rf_freq_mean_hz.  NULL with no TR. */
    int *rf_freq_variable;
    float *rf_freq_mean_hz;

    /* label table (populated by dry-run if parse_labels is set) */
    int label_num_columns;
    int label_num_entries;
    int *label_table;
    pulseg_label_limits label_limits;
    /* Per-ADC OFF flag (parallel to label_table rows; entries == label_num_entries).
     * Pulseq v1.5.1 LABELSET column "OFF". 1 = acquisition should be discarded
     * downstream, 0 = keep. NULL when no LABELSET OFF is present. */
    int *off_table;

    /* The waves of this subsequence, serialized in COMMON, and the
     * wave each block-table entry plays, -1 where none, serialized in
     * INSTANCES [num_blocks].  See pulseg_wave. */
    int num_waves;
    pulseg_wave *waves;
    int *block_wave;

    /* The gradients of the stretches, computed at conversion and serialized
     * in COMMON.  See pulseg_get_gradient_stretch(). */
    pulseg_corner_point_stream stretches[PULSEG_NUM_STRETCHES];

    /* Copy of pulseg_opts.cache_ext at dedup time. Not part of the
     * cache payload itself (it only names the cache FILE, not its
     * contents) -- deliberately placed after all cache-serialized fields
     * so it needs no swap4_array count bump. */
    char cache_ext[PULSEG_CACHE_EXT_MAX];
    /* Converted for structure alone: gradient shapes may hold no samples
     * and no gradient statistics were computed, so waveform and safety
     * requests are refused. Not part of the cache payload. */
    int structure_only;
    /* The shape samples belong to a buffer the caller keeps alive; freeing
     * the descriptor leaves them alone. Not part of the cache payload. */
    int shapes_borrowed;
} pulseg_sequence_descriptor;

/* clang-format off */
#define PULSEG_SEQUENCE_DESCRIPTOR_INIT \
    { \
    0.0f, 0.0f, 0.0f, 0.0f, 0, 0, /* sar burst */ 0, /* vop ratios */ 0.0f, 0.0f, \
    /* spl levels */ -1.0f, -1.0f, /* prescan_only */ 0, 0, \
    PULSEG_VENDOR_PROFILE_INIT, {0, 1, 2}, {0, 0, 0}, {0, 0, \
    0}, {0, 0, 0}, {0, 0, 0}, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, /* rf_amplitude_variable */ \
    0, NULL, 0, NULL, /* grad shape stats */ 0, NULL, NULL, NULL, NULL, \
    0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, \
    PULSEG_TR_DESCRIPTOR_INIT, 0, NULL, PULSEG_SEGMENT_TABLE_RESULT_INIT, 0, NULL, NULL, \
    NULL, /* exec_runs */ 0, NULL, /* seg runs */ 0, 0, NULL, NULL, \
    /* hints */ 0, 0, /* tr_start anchor */ -1, NULL, /* rf freq */ NULL, NULL, 0, 0, NULL, \
    {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, \
    {0, 0}, {0, 0}, {0, 0}, {0, 0}}, NULL, /* waves */ 0, NULL, NULL, \
    {PULSEG_CORNER_POINT_STREAM_INIT, PULSEG_CORNER_POINT_STREAM_INIT}, \
    PULSEG_CACHE_EXT_DEFAULT, 0, 0 \
    }
/* clang-format on */

/* ================================================================== */
/*  Subsequence info                                                  */
/* ================================================================== */
typedef struct pulseg_subsequence_info
{
    int sequence_index;
    int adc_id_offset;
    int segment_id_offset;
    int block_index_offset;
} pulseg_subsequence_info;

/* ================================================================== */
/*  Block cursor                                                      */
/* ================================================================== */

typedef struct pulseg_block_cursor
{
    int sequence_index;
    int exec_stream_position; /* -1 = before first block */
    int from_last_reset;
} pulseg_block_cursor;

/* clang-format off */
#define PULSEG_BLOCK_CURSOR_INIT {0, -1, 0}
/* clang-format on */

/* ================================================================== */
/*  Sequence descriptor collection                                    */
/* ================================================================== */
struct pulseg_collection
{
    int num_subsequences;
    int num_repetitions;
    pulseg_block_cursor block_cursor;
    pulseg_sequence_descriptor *descriptors;
    pulseg_subsequence_info *subsequence_info;
    int total_unique_segments;
    int total_unique_adcs;
    int total_blocks;
    int total_readouts; /* ADC-bearing exec_stream positions, frozen at
                           assembly (the tables it derives from are not
                           loaded on the pulse-generation cache path) */
    float total_duration_us;

    /* Cross-subsequence segment deduplication remap (DERIVED state; rebuilt
     * by pulseg__build_segment_remap() after assembly and after cache load,
     * never serialized).  Without dedup these are the identity map.
     *
     *   seg_local_to_global[ subsequence_info[s].segment_id_offset + local ]
     *       = global (deduplicated) segment id, in [0, total_unique_segments)
     *   seg_repr_subseq[g] / seg_repr_local[g]
     *       = the (subseq, local) whose descriptor materialises global seg g.
     *
     * total_unique_segments is the DEDUPLICATED count once the remap is built;
     * segment_id_offset keeps its pre-dedup running-sum value (the flat index
     * base into seg_local_to_global).                                        */
    int *seg_local_to_global; /* [seg_l2g_len] local->global               */
    int seg_l2g_len;          /* == pre-dedup sum of num_unique_segments    */
    int *seg_repr_subseq;     /* [total_unique_segments] global->repr subseq */
    int *seg_repr_local;      /* [total_unique_segments] global->repr local  */

    /* The waves' layout in waveform memory, for the budget the conversion
     * was given; serialized in COMMON.  See pulseg_get_wave_plan(). */
    pulseg_wave_plan wave_plan;
};

/* ================================================================== */
/*  Uniform-raster gradient waveforms (internal, post-interpolation)  */
/* ================================================================== */

/*
 * After extracting per-axis raw gradient tuples, the safety / acoustic
 * / PNS code interpolates them onto a common uniform raster.  This
 * struct holds the result.
 */
typedef struct pulseg__uniform_grad_waveforms
{
    int num_samples; /* same for all 3 axes */
    float raster_us; /* uniform sample spacing */
    float *gx;       /* [num_samples] amplitude (Hz / m) */
    float *gy;       /* [num_samples] amplitude (Hz / m) */
    float *gz;       /* [num_samples] amplitude (Hz / m) */
} pulseg__uniform_grad_waveforms;

/* clang-format off */
#define PULSEG__UNIFORM_GRAD_WAVEFORMS_INIT {0, 0.0f, NULL, NULL, NULL}
/* clang-format on */

/* Native gradient corner points, before any resampling.  Each axis keeps
 * its own time base: a trapezoid contributes its ramp and plateau corners,
 * an arbitrary waveform its raster samples. */
typedef struct pulseg__grad_corner_arrays
{
    int num_gx, num_gy, num_gz;
    float *time_gx, *time_gy, *time_gz; /* us, per-axis time base */
    float *wf_gx, *wf_gy, *wf_gz;       /* Hz / m */
} pulseg__grad_corner_arrays;

/* clang-format off */
#define PULSEG__GRAD_CORNER_ARRAYS_INIT {0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL}
/* clang-format on */

/* ================================================================== */
/*  Internal constants                                                */
/* ================================================================== */
#define PULSEG__TWO_PI 6.283185307179586476925286766558
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ================================================================== */
/*  Cross-file internal helper declarations (pulseg__ prefix)      */
/* ================================================================== */

/* --- pulseg_error.c --- */
/* Append to the diagnostic's message, cut at its capacity.  A format carries
 * no %s: one call's text has to fit a fixed scratch line. */
void pulseg__diag_printf(pulseg_diagnostic *diag, const char *fmt, ...);

/* --- pulseg_cache.c: binary-cache IO primitives.
 * All cache words are 4 bytes; swap on an endianness mismatch. --- */
void pulseg__swap4(void *p);
void pulseg__swap4_array(void *p, int count);
int pulseg__write4(FILE *f, const void *p, int count);
int pulseg__read4(FILE *f, void *p, int count);
/* Derive a cache path from a .seq path by swapping the extension (ext
 * includes the dot; NULL/empty -> PULSEG_CACHE_EXT_DEFAULT). Caller frees. */
char *pulseg__make_cache_path(const char *seq_path, const char *ext);

/* --- Shared block-definition predicates (structure/pulseg_descriptor.c) --- */
int pulseg__block_def_is_pure_delay(const pulseg_base_block *b);

/* PULSEG_RF_USE_* of an RF event: its tag, or, untagged, refocusing at a flip
 * angle of 162 to 198 degrees and excitation otherwise. */
int pulseg__rf_event_use(const pulseg_rf_definition *rdef, const pulseg_rf_table_element *rte);

/* Worst-case gradient magnitude at the start / end of the instance held in
 * grad table row @p raw_id, in Hz/m.
 *
 * Exact on the shape -- the row names the shape the instance actually plays --
 * and worst case on the amplitude, since the definition's largest amplitude
 * bounds every instance that shares the shape.  Used by the zero-gradient
 * junction tests, where the question is whether anything can be live across a
 * boundary, so erring high is the safe direction.  A trapezoid has no shape
 * and returns 0: it starts and ends at zero by construction. */
float pulseg__grad_boundary_first(const pulseg_sequence_descriptor *desc, int raw_id);
float pulseg__grad_boundary_last(const pulseg_sequence_descriptor *desc, int raw_id);

/* Signed values of the NORMALISED waveform of pulseq shape @p shape_id at
 * the start and end of the event, as the gradient's library row stores
 * them, or 0 when there is no such shape (a trapezoid, notably, which
 * starts and ends at zero by construction).  Multiply by an instance's own
 * amplitude for the value that instance actually plays. */
float pulseg__grad_shape_first(const pulseg_sequence_descriptor *desc, int shape_id);
float pulseg__grad_shape_last(const pulseg_sequence_descriptor *desc, int shape_id);

/* pulseg_sample_wave() of every axis of a wave whose @p out is not NULL, from
 * one materialisation of the wave. */
int pulseg__sample_wave_axes(
    const pulseg_collection *coll,
    int subseq_idx,
    int wave_idx,
    float start_us,
    float raster_us,
    long num_samples,
    float *const out[3]);

/* pulseg_materialize_wave() of every axis of a wave whose @p out_amp is not
 * NULL, from one materialisation: the axes share their points' times.
 * PULSEG_ERR_INDEX, with the points in @p out_num_points, where they are more
 * than @p max_points. */
int pulseg__wave_materialize_axes(
    const pulseg_collection *coll,
    int subseq_idx,
    int wave_idx,
    float *out_time_us,
    float *const out_amp[3],
    int max_points,
    int *out_num_points);

/* pulseg_materialize_wave() on one descriptor's wave; see there. */
int pulseg__wave_materialize(
    const pulseg_sequence_descriptor *desc,
    const pulseg_wave *wave,
    int out_axis,
    float *out_time_us,
    float *out_amp,
    int max_points,
    int *out_num_points,
    float *out_peak);

/* The peak of each output axis of @p wave, its point count and the times of
 * its first and last points, in us, from one grid; 0 points leave the times
 * at 0. */
int pulseg__wave_measure(
    const pulseg_sequence_descriptor *desc,
    const pulseg_wave *wave,
    float out_peak[3],
    int *out_num_points,
    float *out_start_us,
    float *out_end_us);

/* The combination block-table entry @p bte plays, as a wave without its
 * peaks, point count or span: each axis's definition and shape, its
 * rotation, the identity without one, and the amplitude ratios over the
 * amplitude of largest magnitude, with its sign.  0 when it drives no
 * gradient. */
int pulseg__block_combination(
    const pulseg_sequence_descriptor *desc,
    const pulseg_block_table_element *bte,
    pulseg_wave *wave);

/* The gradients block-table entry @p block_idx plays, combined and turned by
 * its rotation: @p *n points at times from the block's start, in us, and the
 * gradient there along each logical axis, in Hz/m, linear in between, in
 * arrays the caller frees with PULSEG_FREE (NULL when @p *n is 0, as for a
 * block that drives none; on failure some may be allocated). */
int pulseg__block_gradients(
    const pulseg_sequence_descriptor *desc,
    int block_idx,
    float **time_us,
    float *gradient[3],
    int *n);

/* The logical axis that weighs most on output axis @p out_axis of @p wave,
 * and the direction of the weights there scaled to 1 on that axis, in
 * @p direction; -1 and zeros where no driven axis reaches @p out_axis. */
int pulseg__wave_board_axis(const pulseg_wave *wave, int out_axis, float direction[3]);

/* The wave block-table entry @p block_idx plays and the amplitude it plays
 * each output axis at: -1 and zeros where it plays none. */
void pulseg__block_wave(
    const pulseg_sequence_descriptor *desc,
    int block_idx,
    int *wave_id,
    float amp_hz_per_m[3]);

/* Fill @p region with the raster intervals from start_us to end_us: the
 * first starts at start_us rounded up to the raster, as a playout places a
 * gradient that is not a wave (a conversion refuses an event that does not
 * start on it), the last ends at or after end_us.  Its offsets are left as
 * they are. */
void pulseg__wave_cover(float start_us, float end_us, float raster_us, pulseg_wave_region *region);

/* The global segment that local segment @p local of subsequence @p s is. */
int pulseg__global_segment(const pulseg_collection *coll, int s, int local);

/* Steepest slew of the NORMALISED waveform of pulseq shape @p shape_id, in
 * 1/s, or 0 when there is no such shape.  Multiply by an instance's own
 * amplitude for the slew that instance actually plays. */
float pulseg__grad_shape_slew(const pulseg_sequence_descriptor *desc, int shape_id);

/**
 * @brief Integral of w^2 over one gradient instance, in s.
 *
 * @param desc      Descriptor holding the per-shape statistics.
 * @param gd        Definition the instance belongs to (supplies the ramp
 *                  times when @p shape_id is 0).
 * @param shape_id  Pulseq shape id of THIS instance; 0 for a trapezoid.
 * @return The normalised waveform's energy; 0 if it cannot be determined.
 */
float pulseg__grad_instance_energy(
    const pulseg_sequence_descriptor *desc,
    const pulseg_grad_definition *gd,
    int shape_id);

/* How long block-table entry @p block plays, in us: its own duration, which
 * a pure delay carries, or its definition's. */
int pulseg__played_duration_us(const pulseg_sequence_descriptor *desc, int block);

/* The value at @p x of the piecewise-linear curve through the @p n points
 * (t[i], v[i]), t increasing; zero outside them. */
float pulseg__linear_at(const float *t, const float *v, int n, float x);

/**
 * @brief Integral of w^2 over a normalised trapezoid, in s.
 *
 * @param rise_us  Ramp-up duration (us).
 * @param flat_us  Plateau duration (us).
 * @param fall_us  Ramp-down duration (us).
 * @return rise/3 + flat + fall/3, converted to seconds.
 */
float pulseg__trap_energy(float rise_us, float flat_us, float fall_us);
int pulseg__block_defs_play_same_pulses(
    const pulseg_sequence_descriptor *desc,
    int id_a,
    int id_b);

/* --- pulseg_math.c --- */
float pulseg__trapz_real_uniform(const float *s, int n, float dt);
float pulseg__trapz_real_nonuniform(const float *s, const float *t, int n);
float pulseg__max_slew_real_uniform(const float *s, int n, float dt);
float pulseg__max_slew_real_nonuniform(const float *s, const float *t, int n);
float pulseg__get_max_abs_real(const float *samples, int n);
void pulseg__quaternion_to_matrix(float *matrix, const float *quat);
int pulseg__is_identity3(const float *matrix);
void pulseg__interp1_linear(
    float *out,
    const float *x,
    int nx,
    const float *xp,
    const float *fp,
    int nxp);
void pulseg__interp1_linear_complex(
    float *out_re,
    float *out_im,
    const float *x,
    int nx,
    const float *xp,
    const float *fp_re,
    const float *fp_im,
    int nxp);

size_t pulseg__next_pow2(size_t x);

/* pulseg_parse.c's public entry points (pulseq_read family,
 * accessors, pulseq_decompress_shape, etc.) are declared in the
 * public header pulseg_io.h, included above. */

/* --- pulseg_core.c --- */
int pulseg__deduplicate_int_rows(
    int *unique_defs,
    int *event_table,
    const int *int_rows,
    int num_rows,
    int num_cols);
/* @p adopt_shapes, when it is @p seq's own shapes_library, lets the
 * descriptor take the sample buffers instead of copying them; the file's
 * entries are left empty and must not be read afterwards. NULL copies. */
int pulseg__get_unique_blocks(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    const pulseg_opts *opts,
    pulseq_shape *adopt_shapes);

/* --- src/cpp/ir/structure.cpp --- */
int pulseg__get_tr_in_sequence(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    pulseg_diagnostic *diag);
int pulseg__build_exec_stream(pulseg_sequence_descriptor *desc, pulseg_diagnostic *diag);
int pulseg__get_exec_stream_segments(
    pulseg_sequence_descriptor *desc,
    const pulseq_file *seq,
    pulseg_diagnostic *diag,
    const pulseg_opts *opts);
void pulseg__compute_exec_stream_tr_start(pulseg_sequence_descriptor *desc);

/* Compact execution stream: O(log num_exec_runs) equivalents of the
 * exec_stream_* arrays (see pulseg_exec_run). */
int pulseg__exec_block_idx(const pulseg_sequence_descriptor *desc, int n);
int pulseg__exec_seg_id(const pulseg_sequence_descriptor *desc, int n);
int pulseg__exec_seg_run_start(const pulseg_sequence_descriptor *desc, int n);
int pulseg__exec_tr_start(const pulseg_sequence_descriptor *desc, int n);
int pulseg__build_seg_runs(pulseg_sequence_descriptor *desc);
/* The peak of each channel's magnitude waveform of RF definition @p rdef, in
 * the waveform's normalised units, into @p peaks; returns the channels written
 * (at most @p max_channels), 0 when the shape cannot be read. */
int pulseg__rf_channel_peaks(
    const pulseg_sequence_descriptor *desc,
    const pulseg_rf_definition *rdef,
    float *peaks,
    int max_channels);
long pulseg__verify_exec_runs(const pulseg_sequence_descriptor *desc);
void pulseg__free_exec_stream_scratch(pulseg_sequence_descriptor *desc);
int pulseg__build_label_table(pulseg_sequence_descriptor *desc, const pulseq_file *seq);
int pulseg__calc_segment_timing(pulseg_sequence_descriptor *desc, pulseg_diagnostic *diag);

/* The waves (pulseg_wave) of a subsequence whose segments and execution
 * stream are built: the waves, the wave each block-table entry plays and each
 * segment position's record of the waves it plays. */
int pulseg__build_waves(pulseg_sequence_descriptor *desc);


/* Per position and axis within the TR, whether the gradient amplitude varies
 * across TR instances. Allocates desc->variable_grad_flags (tr_size * 3 ints)
 * and runs after pulseg__get_tr_in_sequence. */
int pulseg__compute_variable_grad_flags(pulseg_sequence_descriptor *desc);

/* Per position within the TR, whether the RF frequency offset varies across
 * TR instances, and its mean over them.  Allocates desc->rf_freq_variable and
 * desc->rf_freq_mean_hz (tr_size each), by the position rule of
 * pulseg__compute_variable_grad_flags, and runs where it does. */
int pulseg__compute_rf_freq_flags(pulseg_sequence_descriptor *desc);

/* --- pulseg_core.c (continued) --- */
/* pulseg__get_collection_descriptors was promoted+renamed to the public
 * pulseg_convert_collection() (pulseg_convert.h). */
void pulseg_sequence_descriptor_free(pulseg_sequence_descriptor *desc);

/* --- pulseg_cache.c --- */
int pulseg__try_read_cache(pulseg_collection *coll, const char *seq_path, const char *cache_ext);
int pulseg__write_cache(pulseg_collection *seq_coll, const char *seq_path, const pulseg_opts *opts);
int pulseg__load_geninstructions_cache_ext(
    pulseg_collection **out_coll,
    const char *seq_path,
    const char *cache_ext);
int pulseg__load_scanloop_cache_ext(
    pulseg_collection **out_coll,
    const char *seq_path,
    const char *cache_ext);

/* --- Helper to locate segment/block in collection --- */

/* Build (or rebuild) the cross-subsequence segment deduplication remap:
 * populates coll->seg_local_to_global / seg_repr_subseq / seg_repr_local and
 * collapses coll->total_unique_segments to the deduplicated count.  Idempotent;
 * must be called after all descriptors are assembled (post-convert and
 * post-cache-load).  Returns PULSEG_SUCCESS or an error code (on error the
 * collection is left with the identity map so it stays usable).            */
int pulseg__build_segment_remap(pulseg_collection *coll);

/* The consistency checks every converted collection must satisfy.  With
 * @p allow_variable_rf non-zero a subsequence whose RF amplitude, or
 * single-channel pulse, varies across TRs is accepted and its
 * rf_amplitude_variable flag raised instead of being rejected; a pTx pulse that
 * varies is rejected either way. pulseg_check_consistency() is this with the
 * permissive gate.                                                          */
int pulseg__check_consistency(
    pulseg_collection *coll,
    int allow_variable_rf,
    pulseg_diagnostic *diag);

#endif /* PULSEG_INTERNAL_H */
