/**
 * @file pulseg_types.h
 * @brief Public type definitions, error codes, and initializer macros.
 *
 * All types intended for consumption by calling code are defined here.
 * Internal / opaque types live in pulseg_internal.h.
 *
 * Naming conventions:
 *   - Physical quantities carry unit suffixes: _us, _hz, _hz_per_m, etc.
 *   - All identifiers are snake_case.
 *   - INIT macros are C89 and C++ compatible (positional, no designated init).
 */

#ifndef PULSEG_TYPES_H
#define PULSEG_TYPES_H

#include "pulseq_types.h"

#include "pulseg_config.h"
#include "pulseg_errors.h"

/* ================================================================== */
/*  Gradient axes                                                     */
/* ================================================================== */
#define PULSEG_GRAD_AXIS_X 0
#define PULSEG_GRAD_AXIS_Y 1
#define PULSEG_GRAD_AXIS_Z 2

/* ================================================================== */
/*  RF use codes: the use tag an RF event carries.                    */
/*  Aliases of the raw Pulseq RF library's trailing e/r/i/s/p/o use   */
/*  tag, which the pulseq module owns.  All seven are aliased because */
/*  the parser produces all seven and seqdesc copies the field        */
/*  through verbatim -- a consumer switching on these must be able to */
/*  name the two that nothing here treats specially.                  */
/* ================================================================== */
#define PULSEG_RF_USE_UNKNOWN PULSEQ_RF_USE_UNKNOWN
#define PULSEG_RF_USE_EXCITATION PULSEQ_RF_USE_EXCITATION
#define PULSEG_RF_USE_REFOCUSING PULSEQ_RF_USE_REFOCUSING
#define PULSEG_RF_USE_INVERSION PULSEQ_RF_USE_INVERSION
#define PULSEG_RF_USE_SATURATION PULSEQ_RF_USE_SATURATION
#define PULSEG_RF_USE_PREPARATION PULSEQ_RF_USE_PREPARATION
#define PULSEG_RF_USE_OTHER PULSEQ_RF_USE_OTHER

/* ================================================================== */
/*  Error codes                                                       */
/* ================================================================== */

/** @defgroup errcodes Error codes
 *  Every public function returns a plain int:
 *    positive  = success (PULSEG_OK)
 *    negative  = failure
 *
 *  On failure the caller should read the diagnostic message string
 *  (filled by every function that accepts a pulseg_diagnostic*)
 *  and pass it to the vendor error-reporting routine.  Specific
 *  negative values are library-internal and must NOT be matched by
 *  consumers.
 *  @{ */

#define PULSEG_SUCCESS 1

#define PULSEG_SUCCEEDED(code) ((code) > 0)
#define PULSEG_FAILED(code) ((code) < 0)

/** @} */

/* ================================================================== */
/*  Cursor states                                                     */
/* ================================================================== */
#define PULSEG_CURSOR_BLOCK 0
#define PULSEG_CURSOR_DONE 1

/* ================================================================== */
/*  Max-size constants                                                */
/* ================================================================== */
#define PULSEG_DIAG_MSG_LEN 256

/* ================================================================== */
/*  Diagnostic                                                        */
/* ================================================================== */

/**
 * @brief Diagnostic info returned by library functions on failure.
 *
 * On error, @c code is set to a negative PULSEG_ERR_* value and
 * @c message contains a human-readable description (may include
 * offending block index, axis, amplitude, etc.). Passes append to
 * @c message, which is cut to fit and always terminated; notes a pass
 * leaves on success, such as an RF amplitude that varies, can precede
 * the description.
 */
typedef struct pulseg_diagnostic
{
    int code;
    char message[PULSEG_DIAG_MSG_LEN];
} pulseg_diagnostic;

/* clang-format off */
#define PULSEG_DIAGNOSTIC_INIT {PULSEG_SUCCESS, { '\0' }}
/* clang-format on */

/* ================================================================== */
/*  Shape (RLE-decompressible waveform)                               */
/*                                                                    */
/*  Owned by the pulseq module (pulseq_types.h) -- the IR keeps Pulseq */
/*  RLE shapes as its waveform store, so the raw shape library entry   */
/*  and the descriptor's shape storage are deliberately the same type. */
/*  pulseg_shape_arbitrary remains available as a compatibility alias. */
/* ================================================================== */

typedef pulseq_shape pulseg_shape_arbitrary;

/* ================================================================== */
/*  RF envelope view (for the vendor RF-stats callback)               */
/* ================================================================== */

/**
 * @brief Read-only view of a uniform-raster RF envelope, handed to an
 * optional vendor callback (@c pulseg_opts.vendor_rf_stats_fn) so it can
 * compute vendor-specific envelope statistics without owning any of the
 * dedup-time buffers.
 */
typedef struct pulseg_rf_view
{
    const float *mag;     /**< |B1(t)| envelope, normalised, length n */
    const float *phase;   /**< phase (rad), length n                  */
    int n;                /**< sample count                           */
    float dt_us;          /**< uniform raster period (us)             */
    float duration_us;    /**< RF event duration (us)                 */
    float tr_duration_us; /**< enclosing TR duration (us); 0 if unknown at
                                 dedup time                            */
} pulseg_rf_view;

/* ================================================================== */
/*  System options                                                    */
/* ================================================================== */

/**
 * @brief How one quantity is stored in the cache.
 *
 * @c format is a @c PULSEG_FORMAT_* code. For an integer format, @c step is
 * the quantity's SI value of one integer step, so a stored value @c v means
 * @c v * step. For @c PULSEG_FORMAT_FLOAT32 the value is stored in its SI
 * unit and @c step is 0.
 *
 * A step rather than a full scale, because the two are independent: a scanner
 * may span its phase over one range of integers and carry it in a wider one,
 * and a frequency is usually stated as the resolution the synthesiser steps
 * by rather than as an extreme it reaches.
 */
typedef struct pulseg_quantity_format
{
    int format;  /**< PULSEG_FORMAT_* code                                 */
    float step;  /**< SI value of one integer step; 0 when the quantity is
                  *   stored as a float                                    */
} pulseg_quantity_format;

/* clang-format off */
#define PULSEG_QUANTITY_FORMAT_INIT {PULSEG_FORMAT_FLOAT32, 0.0f}
/* clang-format on */

/**
 * @brief What a cache holds its numbers as, for the machine that reads it.
 *
 * A sequencer that plays integers is written integers, already scaled, so it
 * converts nothing at playout. A reader that works in SI is written floats.
 * The profile travels in the cache header, so a reader can establish that the
 * cache was built for it before reading a single sample.
 *
 * The steps belong to the machine, not to this library: they arrive with the
 * scanner's other limits and are written here unchanged.
 */
typedef struct pulseg_vendor_profile
{
    pulseg_quantity_format grad_sample;    /**< gradient shape samples (Hz/m) */
    pulseg_quantity_format grad_amplitude; /**< gradient amplitude (Hz/m)     */
    pulseg_quantity_format rf_sample;      /**< RF magnitude samples (Hz)     */
    pulseg_quantity_format rf_amplitude;   /**< RF amplitude (Hz)             */
    pulseg_quantity_format rf_phase;       /**< RF phase (rad)                */
    pulseg_quantity_format rf_frequency;   /**< RF frequency offset (Hz)      */
} pulseg_vendor_profile;

/* Every quantity in SI as a float: what a reader working in SI is given, and
 * what a machine that has stated no scales gets. */
/* clang-format off */
#define PULSEG_VENDOR_PROFILE_INIT \
    { \
    PULSEG_QUANTITY_FORMAT_INIT, PULSEG_QUANTITY_FORMAT_INIT, \
    PULSEG_QUANTITY_FORMAT_INIT, PULSEG_QUANTITY_FORMAT_INIT, \
    PULSEG_QUANTITY_FORMAT_INIT, PULSEG_QUANTITY_FORMAT_INIT \
    }
/* clang-format on */

/**
 * @brief How a repetition's blocks become the units a machine plays.
 *
 * Every machine plays units, and grouping is how they are made: a repetition's
 * blocks cut into contiguous runs, each run one unit the hardware builds and
 * replays. One machine calls a unit a segment and builds it with its pulse
 * generator; another calls it a block and merges several of these into one.
 * Neither can decline to group; what differs is where the boundaries fall.
 *
 * Three kinds of statement, and a machine's own values arrive with its other
 * limits:
 *
 * - where a boundary **may** go. @c boundary_gradient_hz_per_m: a machine that
 *   begins a unit by setting the gradients permits a boundary only where they
 *   rest, and states how near rest that is.
 * - where a boundary **must** go. @c split_by_pulses, @c split_by_readouts and
 *   @c split_navigators: runs that play different pulses, digitise with
 *   different readouts, or carry a navigator readout, are different units.
 * - whether few boundaries are preferred or many, where the first two leave a
 *   choice. @c split_edge_delays: a block that does nothing but wait may be a
 *   unit of its own rather than carried in the unit beside it. With
 *   @c wait_segment_us at 0, every such block at the edge of a unit is one;
 *   with it positive, every such block at least that long is one, wherever it
 *   falls, and every shorter one stays an ordinary block of its unit. A block
 *   that waits for an input trigger is a unit of its own either way. A machine
 *   that inserts transmit-to-receive switching time at every unit wants as
 *   few as it can have and states 0.
 */
typedef struct pulseg_grouping
{
    float boundary_gradient_hz_per_m; /**< how near rest the gradients must be
                                       *   where a boundary falls           */
    int split_by_pulses;              /**< cut where the pulses differ      */
    int split_by_readouts;            /**< cut where the readouts differ    */
    int split_navigators;             /**< a navigator readout is its own unit */
    int split_edge_delays;            /**< a wait may be its own unit       */
    int wait_segment_us;              /**< shortest wait that is its own unit,
                                       *   wherever it falls (us); 0: every
                                       *   wait at a unit's edge is one     */
} pulseg_grouping;

/* What a machine that begins a unit by setting its gradients wants: a boundary
 * only where they rest, a unit per distinct pulse and readout, a navigator of
 * its own, and an edge delay of its own. */
/* clang-format off */
#define PULSEG_GROUPING_INIT {100.0f, 1, 1, 1, 1, 0}
/* clang-format on */

/**
 * @brief What a playout's waveform memory affords the waves.
 *
 * A property of the playout, not of the sequence.
 */
typedef struct pulseg_wave_budget
{
    long max_samples;         /**< samples each gradient axis holds for
                                   waves                                   */
    float raster_us;          /**< the playout's gradient raster, us per
                                   sample                                  */
    float load_us_per_sample; /**< time to sample and load one sample on one
                                   axis; 0 leaves the loading unchecked    */
    float headroom;           /**< share of the playout's time its loading
                                   may take                                */
    int slots;                /**< slots per position a streamed layout
                                   rings through, at least 2: how many
                                   segment instances the loading may run
                                   ahead of the playout, plus one          */
} pulseg_wave_budget;

/* clang-format off */
#define PULSEG_WAVE_BUDGET_INIT {0L, 0.0f, 0.0f, 0.5f, 2}
/* clang-format on */

/**
 * @brief The scanner the conversion reads a sequence for.
 *
 * All raster times are in microseconds.
 */
typedef struct pulseg_opts
{
    int vendor;                    /**< PULSEG_VENDOR_* constant       */
    float rf_raster_us;            /**< RF sample raster (us)             */
    float grad_raster_us;          /**< gradient sample raster (us)       */
    float adc_raster_us;           /**< ADC dwell raster (us)             */
    float block_raster_us;         /**< block duration raster (us)        */

    /** Optional vendor RF envelope-stats callback. NULL -> the four
     *  pulseg_rf_stats.vendor_stat[] slots are left at 0. */
    int (*vendor_rf_stats_fn)(void *ctx, const pulseg_rf_view *rf, float out_stat[4]);
    void *vendor_rf_stats_ctx;

    /**
     * @brief Which Pulseq label fills output column 0/1/2 of the 3-column
     * ADC label table. Values are Pulseq label *state-array* indices:
     * 0=SLC, 1=PHS, 2=REP, 3=AVG, 4=SEG, 5=SET, 6=ECO, 7=PAR, 8=LIN, 9=ACQ.
     * The default is the identity {0, 1, 2} = [SLC, PHS, REP]; a vendor
     * layer overrides it before parsing, e.g. with {8, 0, 6} =
     * [LIN, SLC, ECO].
     */
    int label_column_map[3];

    /** Binary cache file extension, including the dot. Default
     *  ".pseg"; a vendor layer may override it. Only
     *  the main pulseg_read()/pulseg_save_cache() path honors this;
     *  standalone cache utilities (pulseg_load_cache, pulseg_clear_cache,
     *  etc.) that run before any collection exists always use the public
     *  default. */
    char cache_ext[PULSEG_CACHE_EXT_MAX];

    /** Optional opaque vendor cache section. Writer emits a section
     *  only when set. ctx/buf ownership: the
     *  callback allocates *out_buf via PULSEG_ALLOC; the cache writer
     *  frees it after use. */
    int (*vendor_section_write_fn)(void *ctx, unsigned char **out_buf, int *out_len);
    void *vendor_section_ctx;

    /**
     * @brief Accept RF that varies across canonical TR instances.
     *
     * Default 1. When set, a subsequence whose positional RF amplitude
     * pattern, or single-channel pulse, differs between TR instances (or
     * passes) is accepted instead of returning
     * @c PULSEG_ERR_CONSISTENCY_RF_PERIODIC; the descriptor's
     * @c rf_amplitude_variable flag is raised and the RF is costed from the
     * pulses of the worst-B1rms instance, with a *positional-max envelope*
     * for peak-only limits -- see pulseg_get_rf_array().
     *
     * RF *shim* pattern variation, and any variation of a pTx pulse (several
     * channels, or a shim), stay rejected regardless of this flag
     * (@c PULSEG_ERR_CONSISTENCY_RF_SHIM_PERIODIC,
     * @c PULSEG_ERR_CONSISTENCY_PTX_RF_PERIODIC): VOP SAR with a changing
     * channel pattern is not order-monotone in any per-position scalar, so
     * no instance stands for the others.
     *
     * Set to 0 to restore the strict periodicity gate.
     */
    int allow_variable_rf_amplitude;
    /**
     * @brief Convert only what the scan's structure needs.
     *
     * A file written for structure alone carries its gradient shapes without
     * samples; with this set the conversion computes no gradient statistics
     * from them, and the collection answers structural questions (the TR,
     * its instances, the segments) while refusing any waveform or safety
     * request. Default 0.
     */
    int structure_only;
    /**
     * @brief Let a collection read from memory keep its gradient shape
     * samples in the caller's buffers instead of copying them.
     *
     * Only pulseg_read_from_buffers() honours it, and only when the file's
     * sample cells are the host's floats; the caller then keeps every
     * buffer alive for as long as the collection lives. Default 0.
     */
    int borrow_buffer_shapes;
    /**
     * @brief What the cache holds its numbers as.
     *
     * Every quantity is a float in its SI unit unless the machine that will
     * read the cache has stated a format and a step for it.
     */
    pulseg_vendor_profile profile;
    /**
     * @brief How the blocks of a repetition become the units played.
     *
     * The default is a machine that begins a unit by setting its gradients.
     */
    pulseg_grouping grouping;
} pulseg_opts;

/* clang-format off */
#define PULSEG_OPTS_INIT \
    { \
    0, 0.0f, 0.0f, 0.0f, 0.0f, NULL, NULL, {0, 1, 2}, \
    PULSEG_CACHE_EXT_DEFAULT, NULL, NULL, 1, 0, 0, \
    PULSEG_VENDOR_PROFILE_INIT, \
    PULSEG_GROUPING_INIT \
    }
/* clang-format on */

/* ================================================================== */
/*  RF statistics                                                     */
/* ================================================================== */

/** Maximum simultaneous frequency bands detectable in a multiband RF pulse. */
#define PULSEG_MAX_BANDS 8

/**
 * @brief Per-RF-definition statistics (always available).
 */
typedef struct pulseg_rf_stats
{
    float flip_angle_rad;    /**< nominal flip angle (radians)           */
    float act_amplitude_hz;  /**< actual |gamma*B1| amplitude (Hz). When the
                              *  descriptor's rf_amplitude_variable flag is
                              *  set, this is the REAL amplitude of the
                              *  worst-B1rms TR instance at this position
                              *  (not a synthetic per-position envelope) --
                              *  feeds time-averaged SAR / amplifier-duty
                              *  consumers. See
                              *  peak_amplitude_hz for the peak-dominant
                              *  counterpart. */
    float peak_amplitude_hz; /**< positional-max |gamma*B1| amplitude (Hz)
                               *  across every TR instance at this position
                               *  -- for peak-only consumers (peak-B1 checks)
                               *  that need per-position dominance across
                               *  ALL instances, which act_amplitude_hz no
                               *  longer guarantees once it tracks a single
                               *  real worst-B1rms instance. Equal to
                               *  act_amplitude_hz for periodic sequences. */
    float area;              /**< integral of |B1(t)| dt  (a.u.)        */
    /** Vendor-specific envelope statistics, filled by the optional
     *  pulseg_opts.vendor_rf_stats_fn callback; all 0 when unset. Their
     *  meaning is the vendor layer's. */
    float vendor_stat[4];
    float duration_us;       /**< shape duration (us): the samples on the RF
                               *  raster, or the last sample time rounded up
                               *  onto it */
    int isodelay_us;         /**< duration_us less the recorded centre (us) */
    float bandwidth_hz;      /**< bandwidth at half the spectral peak (Hz) */
    float base_amplitude_hz; /**< base (nominal) peak |gamma*B1| (Hz)   */
    int num_samples;         /**< waveform sample count                 */
    int num_instances;       /**< repetition count for this RF pulse    */
    /* --- multiband / power fields (appended; do not reorder above) --- */
    int num_bands; /**< number of simultaneous frequency bands (>=1) */
    float band_freq_offsets_hz
        [PULSEG_MAX_BANDS];  /**< per-band center offsets relative to carrier (Hz) */
    float band_bandwidth_hz; /**< widest band's bandwidth (Hz) */
    float total_b1sq_power;  /**< integral |B1(t)|^2 dt normalised (a.u.) */
    /* --- vendor tag (appended; identifies the meaning of the
     *     vendor-specific interpretation of the fields above; for new
     *     vendor variants, a sibling struct may be added later and
     *     selected via this field) ---                                 */
    int vendor; /**< PULSEG_VENDOR_* constant of the conversion, 0 when unspecified */
    /* --- label (appended; do not reorder above) --- */
    int trid; /**< sticky pulseq TRID of the originating block, 0 = none */
} pulseg_rf_stats;

/* clang-format off */
#define PULSEG_RF_STATS_INIT \
    { \
    0.0f, 0.0f, 0.0f, 0.0f, {0.0f}, 0.0f, 0, 0.0f, 0.0f, 0, 0, 1, {0.0f}, 0.0f, 0.0f, 0, 0 \
    }
/* clang-format on */

/**
 * @brief How a subsequence's repetitions play in time, every block for its own
 * duration: a pure delay's may differ from one repetition to the next, so
 * the first repetition's tr_duration_us need not be any other's.
 * Filled by pulseg_get_tr_timing().
 */
typedef struct pulseg_tr_timing
{
    int num_copies;          /**< whole repetitions played; a last one cut short is not counted */
    double played_us;        /**< the subsequence played through, us */
    double shortest_copy_us; /**< the shortest whole repetition, us */
    double longest_copy_us;  /**< the longest whole repetition, us */
    int hyper_copies;        /**< copies in the hyper-repetition: the smallest period of
                                  the copies' durations, a last period cut short allowed;
                                  1 when every copy lasts the same, num_copies when they
                                  do not repeat */
    double hyper_us;         /**< the hyper-repetition's duration, us */
} pulseg_tr_timing;

/* ================================================================== */
/*  TR region selectors (for freq-mod plan)                           */
/* ================================================================== */
#define PULSEG_TR_REGION_PREP 0
#define PULSEG_TR_REGION_MAIN 1
#define PULSEG_TR_REGION_COOLDOWN 2

/* ================================================================== */
/*  Frequency modulation collection                                   */
/* ================================================================== */

/* ================================================================== */
/*  Opaque collection handle                                          */
/* ================================================================== */

/**
 * @brief Opaque handle to a loaded Pulseq sequence collection.
 *
 * Created by pulseg_read() or pulseg_read_from_buffers().
 * All getter functions take a const pointer to this type.
 * Freed by pulseg_collection_free().
 */
typedef struct pulseg_collection pulseg_collection;

/**
 * @brief A caller-owned character buffer the library writes into.
 *
 * @c capacity counts bytes including the terminating NUL, so the library
 * writes at most @c capacity-1 characters.  A zero @c capacity (@c data may
 * then be NULL) means the caller does not want the text.
 */
typedef struct pulseg_text_buffer
{
    int capacity; /**< bytes available in @c data, NUL included */
    char *data;   /**< [capacity] destination, or NULL          */
} pulseg_text_buffer;

/* clang-format off */
#define PULSEG_TEXT_BUFFER_INIT {0, NULL}
/* clang-format on */

/* ================================================================== */
/*  Label limits                                                      */
/*  pulseq_label_limit (the per-label min/max pair) is owned by the    */
/*  pulseq module; pulseg groups one per Pulseq label below.           */
/* ================================================================== */

typedef pulseq_label_limit pulseg_label_limit;

/** @brief Observed [min, max] of every Pulseq counter label in a subsequence. */
typedef struct pulseg_label_limits
{
    pulseq_label_limit slc;
    pulseq_label_limit phs;
    pulseq_label_limit rep;
    pulseq_label_limit avg;
    pulseq_label_limit seg;
    pulseq_label_limit set;
    pulseq_label_limit eco;
    pulseq_label_limit par;
    pulseq_label_limit lin;
    pulseq_label_limit acq;
} pulseg_label_limits;

/* ================================================================== */
/*  Block instance (cursor output)                                    */
/* ================================================================== */

/** RF frequency offsets of one position within the TR that differ by no
 *  more than this, in Hz, are one offset (pulseg_block_instance::
 *  rf_freq_variable). */
#define PULSEG_RF_FREQ_TOL_HZ 0.5f

/**
 * @brief Resolved block data for the current cursor position.
 *
 * Returned by pulseg_get_block_instance().  Amplitudes are in
 * Pulseq native units (Hz for RF, Hz/m for gradients).
 */
typedef struct pulseg_block_instance
{
    int duration_us; /**< block duration (us)                */

    /* RF */
    float rf_amp_hz;    /**< RF amplitude (Hz, = gamma*B1)     */
    float rf_freq_hz;   /**< RF frequency offset (Hz)          */
    float rf_phase_rad; /**< RF phase offset (rad)             */
    int rf_shim_id;     /**< RF shim definition index (-1=none)*/

    /* Gradients */
    float gx_amp_hz_per_m; /**< GX amplitude (Hz / m)             */
    float gy_amp_hz_per_m; /**< GY amplitude (Hz / m)             */
    float gz_amp_hz_per_m; /**< GZ amplitude (Hz / m)             */
    int gx_shape_id;       /**< GX pulseq shape id, 0 = trapezoid */
    int gy_shape_id;       /**< GY pulseq shape id, 0 = trapezoid */
    int gz_shape_id;       /**< GZ pulseq shape id, 0 = trapezoid */
    int gx_variable;       /**< 1 if GX amplitude varies across TRs */
    int gy_variable;       /**< 1 if GY amplitude varies across TRs */
    int gz_variable;       /**< 1 if GZ amplitude varies across TRs */

    /* Rotation */
    float rotmat[9]; /**< 3x3 rotation matrix (row-major)   */
    int norot_flag;  /**< 1 = skip rotation for this block  */
    int nopos_flag;  /**< 1 = skip repositioning            */

    /* Digital output */
    int digitalout_flag;    /**< 1 = digital output event present  */
    int digitalout_channel; /**< trigger channel, -1 if absent     */

    /* ADC */
    int adc_flag;        /**< 1 = ADC acquisition active        */
    float adc_freq_hz;   /**< ADC frequency offset (Hz)         */
    float adc_phase_rad; /**< ADC phase offset (rad)            */

    /* Sticky pulseq TRID in force, 0 = none; reported only, nothing decides on it */
    int trid;

    /* RF use (appended; do not reorder above): PULSEG_RF_USE_* of the RF
     * event; an untagged event is a refocusing pulse at a flip angle of 162
     * to 198 degrees and an excitation otherwise.  PULSEG_RF_USE_UNKNOWN
     * without RF. */
    int rf_use;

    /* Wave (appended; do not reorder above).  At a position that plays
     * waves -- one whose blocks carry a rotation, or play a gradient shape the
     * position's prepared events do not hold -- the gradients play as one
     * wave per axis, pulseg_materialize_wave(wave_id), each at
     * wave_amp_hz_per_m: the block's own amplitude on that output axis, its
     * rotation and logical amplitudes included, with its sign.  Blocks whose
     * weights on an output axis differ only by a factor share that axis's
     * waveform, so a turn in the plane changes these amplitudes and not the
     * wave.  The rotation matrix above is then already in the wave.  wave_id is -1 elsewhere, and the
     * amplitudes 0: the block plays its position's events at the
     * g*_amp_hz_per_m above. */
    int wave_id;
    float wave_amp_hz_per_m[3];

    /* Prescan (appended; do not reorder above): 1 where the receive-gain
     * calibration prescan plays the block but does not acquire its readout,
     * the NOPRESCAN label.  The scan acquires it as adc_flag says. */
    int noprescan_flag;

    /* RF frequency offset across TRs (appended; do not reorder above), over
     * the TR instances of this block's position within the TR that play RF,
     * the field-of-view offset included: 1 where they play more than one
     * offset, the slices of a stack, their least and greatest differing by
     * more than PULSEG_RF_FREQ_TOL_HZ; and their mean, in Hz, the centre of
     * the positioned stack.  0 for a constant offset, and both 0 for a block
     * that plays no RF. */
    int rf_freq_variable;
    float rf_freq_mean_hz;
} pulseg_block_instance;

/* clang-format off */
#define PULSEG_BLOCK_INSTANCE_INIT \
    { \
    0, 0.0f, 0.0f, 0.0f, -1, 0.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0, 0, {1, 0, 0, 0, 1, 0, 0, \
    0, 1}, 0, 0, 0, -1, 0, 0.0f, 0.0f, 0, 0, -1, {0.0f, 0.0f, 0.0f}, 0, 0, 0.0f \
    }
/* clang-format on */

/* ================================================================== */
/*  Cursor info                                                       */
/* ================================================================== */

/**
 * @brief Position and context metadata for the current cursor block.
 *
 * Returned by pulseg_cursor_get_info() after a successful
 * pulseg_cursor_next() call.
 */
typedef struct pulseg_cursor_info
{
    int subseq_idx;    /**< current subsequence index                     */
    int scan_pos;      /**< position in the subsequence's execution
                            stream                                        */
    int segment_id;    /**< current segment ID (global)                   */
    int segment_start; /**< 1 if first block of current segment           */
    int segment_end;   /**< 1 if last block of current segment            */
    int is_nav;        /**< 1 if current segment is a NAV segment         */
    int has_trigger;   /**< 1 if an instance of the current segment waits
                            for a physiological trigger; which ones is
                            pulseg_playout_segment::await_trigger        */
    int tr_start;      /**< 1 if first block of a main-region TR          */
    int pmc;           /**< 1 if current subsequence has PMC enabled      */
} pulseg_cursor_info;

/* clang-format off */
#define PULSEG_CURSOR_INFO_INIT {0, 0, -1, 0, 0, 0, 0, 0, 0}
/* clang-format on */

/* ================================================================== */
/*  Scan-time query result                                            */
/* ================================================================== */

/**
 * @brief Scan-time summary.
 *
 * When returned by pulseg_peek_scan_time(), only
 * @c total_duration_us is populated (summed from the [DEFINITIONS]
 * sections of the chain) and @c total_segment_boundaries is left at 0.
 *
 * When computed from a fully-loaded collection via
 * pulseg_get_scan_time(), both fields are accurate: every block duration
 * and every change of segment in the scan table (a segment played twice in
 * a row counts once; pulseg_get_segment_plays() counts the plays).
 */
typedef struct pulseg_scan_time_info
{
    float total_duration_us;      /**< scan duration (us), prescan-only subsequences left out */
    int total_segment_boundaries; /**< total segment boundary count  */
} pulseg_scan_time_info;

/* clang-format off */
#define PULSEG_SCAN_TIME_INFO_INIT {0.0f, 0}
/* clang-format on */

/**
 * @brief Segment instances a scan plays.
 *
 * Returned by pulseg_get_segment_plays(). A vendor whose boards pay a fixed
 * time each time a segment starts multiplies @c segment_instances by it.
 */
typedef struct pulseg_segment_plays
{
    int segment_instances; /**< segment instances of the scan, prescan-only subsequences left out */
    int short_delays;      /**< of them, the pure delays no longer than the limit that follow an
                                instance that is not one */
} pulseg_segment_plays;

/* clang-format off */
#define PULSEG_SEGMENT_PLAYS_INIT {0, 0}
/* clang-format on */

/**
 * @brief How a vendor's sequencer plays the segment instances of a scan.
 *
 * The sequencer takes @c gap_us after every instance, in no block, and plays
 * an instance that is not a pure delay @c tail_us past its blocks. With
 * @c quiet_margin_us at 0 or more it ends such an instance early, inside its
 * quiet tail (pulseg_get_segment_quiet_tail_us()): by that tail less
 * @c quiet_margin_us, on the raster, at most @c gap_us plus @c tail_us
 * (pulseg_segment_early_end_us()). A pure delay that waits for no trigger
 * gives back its own gap and what the instance before it did not: it plays a
 * shorter wait, never under @c min_wait_us. A scan keeps the time its file
 * states when every gap is given back one way or the other
 * (pulseg_check_segment_joins()), which needs @c gap_us and @c tail_us on
 * @c raster_us. An RF pulse, a readout and a digital output keep the playout
 * busy @c rf_tail_us, @c adc_tail_us and @c trigger_tail_us past their ends:
 * the quiet tail counts from there, and a digital output's busy time ends
 * within its instance's blocks. Used by pulseg_delay_wait_us(),
 * pulseg_wait_segment_us() and pulseg_get_played_time().
 */
typedef struct pulseg_sequencer_timing
{
    int gap_us;          /**< time between two instances, in no block (us) */
    int tail_us;         /**< time an instance that is not a pure delay plays past its blocks (us) */
    int min_wait_us;     /**< shortest wait a pure delay plays (us) */
    int raster_us;       /**< raster a wait is played on (us), at least 1 */
    int rf_tail_us;      /**< time the playout keeps busy after an RF pulse ends (us) */
    int adc_tail_us;     /**< time the playout keeps busy after a readout ends (us) */
    int quiet_margin_us; /**< quiet tail an instance keeps when it ends early (us);
                              negative: instances are not ended early */
    int trigger_tail_us; /**< time the playout keeps busy after a digital output ends (us) */
} pulseg_sequencer_timing;

/* clang-format off */
#define PULSEG_SEQUENCER_TIMING_INIT {0, 0, 0, 1, 0, 0, -1, 0}
/* clang-format on */

/**
 * @brief The time a scan plays, against the time its blocks take.
 *
 * Returned by pulseg_get_played_time(). @c played_us exceeds @c blocks_us by
 * the gaps and tails neither a quiet tail nor a pure delay gave back, which
 * pulseg_check_segment_joins() refuses but after the last instance, and by
 * the gaps of the delays that wait for a trigger.
 */
typedef struct pulseg_played_time
{
    double blocks_us;      /**< the blocks of the scan (us), prescan-only subsequences left out */
    double played_us;      /**< what the scan plays (us) */
    int segment_instances; /**< segment instances played */
} pulseg_played_time;

/* clang-format off */
#define PULSEG_PLAYED_TIME_INIT {0.0, 0.0, 0}
/* clang-format on */

/* ================================================================== */
/*  Collection-level sequence flags                                   */
/* ================================================================== */

/**
 * @brief Flags a collection declares about itself.
 *
 * These are properties of the whole scan, so they are read from the head
 * .seq of a NextSequence chain; the rest of the chain does not carry them.
 */
typedef struct pulseg_sequence_flags
{
    int enable_sar_burst_mode; /**< 1 if the scan asks for SAR burst limits */
} pulseg_sequence_flags;

/* clang-format off */
#define PULSEG_SEQUENCE_FLAGS_INIT {0}
/* clang-format on */

/* ================================================================== */
/*  Collection info (replaces individual collection-level getters)    */
/* ================================================================== */

/**
 * @brief Summary information about a loaded collection.
 *
 * Returned by pulseg_get_collection_info().
 */
typedef struct pulseg_collection_info
{
    int num_subsequences;    /**< number of subsequences              */
    int num_segments;        /**< total unique segments               */
    int max_adc_samples;     /**< max sample count across all ADCs    */
    int total_readouts;      /**< ADC readout events of the scan, prescan-only subsequences left out */
    float total_duration_us; /**< scan duration (us), prescan-only subsequences left out */
} pulseg_collection_info;

/* clang-format off */
#define PULSEG_COLLECTION_INFO_INIT {0, 0, 0, 0, 0.0f}
/* clang-format on */

/* ================================================================== */
/*  Subsequence info (replaces per-subsequence getters)               */
/* ================================================================== */

/**
 * @brief Metadata for a single subsequence.
 *
 * Returned by pulseg_get_subseq_info().
 */
typedef struct pulseg_subseq_info
{
    float tr_duration_us;      /**< TR duration (us)                    */
    int num_trs;               /**< number of TRs                       */
    int tr_size;               /**< blocks per TR                       */
    int num_unique_adcs;       /**< unique ADC definitions              */
    int num_unique_rf;         /**< unique RF definitions               */
    int pmc_enabled;           /**< 1 if PMC (prospective motion corr)  */
    int sar_burst_requested;   /**< 1 if the scan asks to be costed under
                                *   the scanner's SAR burst limits; whether
                                *   it is granted is the scanner's to say */
    int segment_offset;        /**< global segment index offset         */
    int num_adc_occurrences;   /**< ADC entries in label table          */
    int num_label_columns;     /**< label columns (vendor-dependent)    */
    int num_gain_cal_readouts; /**< readouts of the receive-gain calibration prescan */
    /** TR instances the subsequence plays; always >= 1. */
    int num_tr_instances;
    /** 1 where the RF amplitude, or a single-channel pulse, at some position
     *  differs between TR instances, which is what makes
     *  pulseg_get_rf_array() cost the worst-B1rms instance's pulses and report
     *  a positional-max envelope rather than one canonical instance. */
    int rf_amplitude_variable;
    /** Local SAR term, per pulse, against the reference pulse (hard, 1 ms,
     *  180 degrees, in the default channel shim) at the drive scale where
     *  the reference meets the head SAR limit: the largest, over the
     *  subsequence's repetitions, of a repetition's peak local RF energy
     *  through the VOPs, times the VOP file's safety factor, over the
     *  reference pulse's head energy in the body model where it is smallest
     *  and over the pulses the repetition plays, times the head SAR limit
     *  over the local one. A pulse given the reference pulse's time times
     *  the larger of this and vop_global_sar_ratio stays within both limits.
     *  0 when the host was given no VOPs or the subsequence plays no RF. */
    float vop_sar_ratio;
    /** Head SAR term: a repetition's head RF energy per pulse over the
     *  reference pulse's, body model by body model, the largest over
     *  repetitions and models; 0 as vop_sar_ratio. */
    float vop_global_sar_ratio;
    /** The peak sound pressure level, in dB re 20 uPa, of the repetition of
     *  most gradient energy played without end, through the gradient coil's
     *  acoustic response on the physical axes of the prescription; -1 when
     *  the host was given no acoustic response. */
    float spl_peak_db;
    /** The A-weighted RMS sound pressure level of that repetition, in dB(A);
     *  -1 when the host was given no acoustic response. */
    float spl_average_dba;
    /** The raster the file's gradient shapes are sampled on, in us: its
     *  GradientRasterTime, or the conversion's where it declares none. */
    float grad_raster_us;
    /** 1 for the receive calibration the host generated: played only by a
     *  prescan, never by the scan. */
    int prescan_only;
} pulseg_subseq_info;

/* clang-format off */
#define PULSEG_SUBSEQ_INFO_INIT \
    { \
    0.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0.0f, 0.0f, -1.0f, -1.0f, 0.0f, 0 \
    }
/* clang-format on */

/* ================================================================== */
/*  Segment info (replaces per-segment getters)                       */
/* ================================================================== */

/**
 * @brief Metadata for a single segment.
 *
 * Returned by pulseg_get_segment_info().
 */
typedef struct pulseg_segment_info
{
    int duration_us;         /**< total segment duration (us)         */
    int num_blocks;          /**< unique blocks in the segment        */
    int start_block;         /**< start block index in the sequence   */
    int pure_delay;          /**< 1 if segment is a bare delay        */
    int has_trigger;         /**< 1 if an instance waits for a physio
                                  trigger; which ones is
                                  pulseg_playout_segment::await_trigger */
    int trigger_type;        /**< trigger type (1=output/TTL, 2=input/ECG), 0 if none */
    int trigger_delay_us;    /**< trigger delay (us), -1 if none      */
    int trigger_duration_us; /**< trigger duration (us), -1 if none   */
    int trigger_channel;     /**< Pulseq channel code of the input trigger
                                  an instance waits for (1 physio1,
                                  2 physio2), -1 if none; per instance
                                  pulseg_playout_segment::trigger_channel */
    int is_nav;              /**< 1 if navigator segment              */
    int rf_adc_gap_us;       /**< RF->ADC gap (us), -1 if no pair     */
    int adc_adc_gap_us;      /**< min ADC->ADC gap (us), -1 if < 2    */
} pulseg_segment_info;

/* clang-format off */
#define PULSEG_SEGMENT_INFO_INIT {0, 0, 0, 0, 0, 0, -1, -1, -1, 0, -1, -1}
/* clang-format on */

/** Trigger type constants (public, matching internal definitions). */
#define PULSEG_TRIGGER_TYPE_OUTPUT 1 /**< TTL / digital output */
#define PULSEG_TRIGGER_TYPE_INPUT 2  /**< ECG / cardiac gating */

/* ================================================================== */
/*  Segment layout (subsequence-local segment, resolved to a scan     */
/*  instance -- replaces ad hoc consumer-side exec_stream walking)    */
/* ================================================================== */

/**
 * @brief Position/layout of one subsequence-local unique segment,
 * resolved to a concrete .seq block range.
 *
 * Returned by pulseg_get_subseq_segment_layout(). @c global_index is the
 * deduplicated cross-subsequence segment id (same space as every seg_idx
 * elsewhere in this API, e.g. pulseg_get_segment_info()); pair with
 * pulseg_get_subseq_segment_block_indices() for the resolved per-position
 * .seq block indices.
 */
typedef struct pulseg_segment_layout
{
    int global_index;             /**< deduplicated global segment id      */
    int num_blocks;               /**< blocks in the segment               */
    int start_block;              /**< segment definition's own start block
                                        (used when no scan-table instance
                                        is available)                      */
    int max_energy_start_block;   /**< start block of the max-energy scan
                                        instance, -1 if none                */
    int from_max_energy_instance; /**< 1 if pulseg_get_subseq_segment_-
                                        block_indices() resolved via the
                                        max-energy scan instance, 0 if it
                                        fell back to @c start_block         */
} pulseg_segment_layout;

/* clang-format off */
#define PULSEG_SEGMENT_LAYOUT_INIT {-1, 0, 0, -1, 0}
/* clang-format on */

/* ================================================================== */
/*  Block info (replaces per-block has/get accessor pairs)            */
/* ================================================================== */

/**
 * @brief Metadata for a single block within a segment.
 *
 * Returned by pulseg_get_block_info().
 * Waveform data is NOT included — use the dedicated waveform getters
 * (e.g.\ pulseg_get_grad_amplitude) keyed by the metadata here.
 */
typedef struct pulseg_block_info
{
    int duration_us;   /**< block duration (us): for a pure delay among
                        *   other blocks, what the position's first instance
                        *   waits; for a wait segment's one block, the block
                        *   raster */
    int start_time_us; /**< start time within segment (us)    */

    /* Gradient (per axis: [0]=X, [1]=Y, [2]=Z) */
    int has_grad[3];          /**< 1 if gradient present             */
    int grad_is_trapezoid[3]; /**< 1 if trapezoid (not arbitrary)    */
    int grad_delay_us[3];     /**< gradient delay (us), -1 if absent */
    int grad_num_shots[3];    /**< shot count, -1 if absent          */
    int grad_num_samples[3];  /**< sample count, -1 if absent        */
    int grad_def_id[3];       /**< gradient definition index, -1 if absent: the
                                   id a mechanical-resonance refusal names */

    /* RF */
    int has_rf;            /**< 1 if RF event present             */
    int rf_delay_us;       /**< RF delay (us), -1 if absent       */
    int rf_num_channels;   /**< Tx channel count, -1 if absent    */
    int rf_num_samples;    /**< samples per channel, -1 if absent */
    int rf_duration_us;    /**< RF shape duration (us), -1 if absent */
    int rf_is_complex;     /**< 1 if phase shape exists           */
    int rf_uniform_raster; /**< 1 if samples sit on the RF raster  */

    /* ADC */
    int has_adc;      /**< 1 if ADC acquisition active       */
    int adc_delay_us; /**< ADC delay (us), -1 if absent      */
    int adc_def_id;   /**< global ADC library index, -1      */

    /* Digital output */
    int has_digitalout;         /**< 1 if digital output present       */
    int digitalout_delay_us;    /**< delay (us), -1 if absent          */
    int digitalout_duration_us; /**< duration (us), -1 if absent       */
    int digitalout_channel;     /**< trigger channel, -1 if absent     */

    /* Flags */
    int has_rotation;       /**< 1 if rotation event present       */
    int norot_flag;         /**< 1 if no-rotation override         */
    int nopos_flag;         /**< 1 if no-position override         */
    int is_variable_delay;  /**< 1 if a pure-delay block (no RF/grad/ADC, output
                            *   or rotation) whose instances wait different
                            *   lengths: its duration is set per instance at run
                            *   time, so two segments differing only in such a
                            *   block's duration share one segment definition. */
    int rf_grad_constant;   /**< 1 if RF is present and every accompanying gradient
                            *   holds one value from the pulse's first sample to its
                            *   last -- the excitation can then be moved at run time
                            *   by a carrier offset alone.  A nonselective pulse
                            *   qualifies with a zero level.  0 when the block
                            *   carries a rotation extension, and 0 for a block with
                            *   no RF. */
    float rf_grad_level[3]; /**< normalised gradient level across the pulse, per axis;
                             *   multiply by the instance amplitude for the physical
                             *   gradient.  Meaningless when rf_grad_constant is 0. */
    int wave_points;        /**< points per axis of the longest wave an
                             *   instance of this position plays, as
                             *   pulseg_materialize_wave() returns it; 0 where the
                             *   position plays none */
    float wave_start_us;    /**< start of the span every one of those waves
                             *   covers, us from the block's start */
    float wave_end_us;      /**< end of that span */
    int wave_axes;          /**< bit (1 << axis) set for each axis one of them
                             *   drives */
} pulseg_block_info;

/* clang-format off */
#define PULSEG_BLOCK_INFO_INIT \
    { \
    0, 0, {0, 0, 0}, {0, 0, 0}, {-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}, 0, \
    -1, -1, -1, -1, 0, 0, 0, -1, -1, 0, -1, -1, -1, 0, 0, 0, 0, 0, {0.0f, 0.0f, 0.0f}, 0, \
    0.0f, 0.0f, 0 \
    }
/* clang-format on */

/* ================================================================== */
/*  Gradients of a stretch                                            */
/* ================================================================== */

/**
 * @brief The gradients of a stretch of a subsequence, as corner points on its
 * timeline.
 *
 * All three axes share @c time_us, and each is linear between consecutive
 * points, so this is the waveform itself, not a sampling of it: each block's
 * gradients at their own corners, a rotated block's through its wave, joined
 * from the stretch's start, each block at its played duration.  Along the
 * logical axes: each block's own rotation is in, the prescription's is not.
 */
typedef struct pulseg_corner_point_stream
{
    int num_points;
    float *time_us;     /**< [num_points] from the stretch's start          */
    float *gx_hz_per_m; /**< [num_points]                                   */
    float *gy_hz_per_m; /**< [num_points]                                   */
    float *gz_hz_per_m; /**< [num_points]                                   */
    float duration_us;  /**< the stretch's played duration                  */
    int first_position; /**< execution-stream position of its first block   */
    float energy;       /**< integral of the squared gradient, summed over
                             the axes, over the stretch: (Hz/m)^2 s         */
    int num_positions;  /**< execution-stream positions it spans            */
} pulseg_corner_point_stream;

/* clang-format off */
#define PULSEG_CORNER_POINT_STREAM_INIT {0, NULL, NULL, NULL, NULL, 0.0f, -1, 0.0f, 0}
/* clang-format on */

/* The stretches pulseg_get_gradient_stretch() returns.  A stretch is the run
 * of whole segment instances from one instance's start until they last the
 * subsequence's hyper-repetition (pulseg_tr_timing), or PULSEG_STRETCH_US
 * where that is shorter, or to the subsequence's end where it comes first. */
#define PULSEG_STRETCH_US 10.0e6 /**< the longest a stretch needs to last, us */
#define PULSEG_STRETCH_HEAVIEST 0 /**< of those lasting that long, the one of most
                                       gradient energy, the earliest on a tie; the
                                       whole subsequence where none does */
#define PULSEG_STRETCH_HEAVIEST_REPETITION 1 /**< from the instance holding the start of
                                                  the repetition of most gradient
                                                  energy */
#define PULSEG_NUM_STRETCHES 2

/* ================================================================== */
/*  Waveform memory for waves                                         */
/* ================================================================== */

/** How a playout holds the waves: pulseg_wave_plan::mode. */
#define PULSEG_WAVES_NONE 0     /**< the collection plays no wave             */
#define PULSEG_WAVES_RESIDENT 1 /**< every wave held at once, loaded before
                                     the scan                                 */
#define PULSEG_WAVES_STREAMED 2 /**< a ring of slots per position that plays
                                     waves; each segment instance's waves
                                     loaded into the next slot ahead of it   */

/**
 * @brief One stretch of waveform memory: a wave, or a slot waves are loaded
 * into.
 *
 * It holds @c samples samples on each axis it drives, at the centres of the
 * raster intervals from @c start_us, and plays them from there.
 */
typedef struct pulseg_wave_region
{
    long offset[3]; /**< per axis, its first sample in that axis's memory;
                         -1 on an axis it does not drive                  */
    long samples;   /**< samples per driven axis                          */
    float start_us; /**< start of its first raster interval, us from the
                         block's start, on the playout's raster           */
} pulseg_wave_region;

/**
 * @brief Where a playout holds the waves, laid out by the conversion for
 * the budget it was given; see pulseg_get_wave_plan().
 *
 * Both layouts are filled; @c mode says which the budget affords.
 * RESIDENT holds each wave of each subsequence in a region of its own.
 * STREAMED holds a ring of @c budget.slots slots per segment position that
 * plays waves; the n-th instance of a segment in the scan plays slot
 * n % @c budget.slots, loaded ahead of it.
 */
typedef struct pulseg_wave_plan
{
    pulseg_wave_budget budget; /**< the budget it was laid out for          */
    int mode;                  /**< PULSEG_WAVES_*                          */
    long samples[3];           /**< per axis, what @c mode holds            */
    long resident_samples[3];  /**< per axis, every wave at once            */
    long streamed_samples[3];  /**< per axis, the slots of every position   */
    int num_subsequences;
    int *num_waves;            /**< [subsequence]                           */
    pulseg_wave_region **waves; /**< [subsequence][wave]: RESIDENT           */
    int num_segments;
    int *num_positions;        /**< [segment]: its blocks                   */
    pulseg_wave_region **slots; /**< [segment][budget.slots * position +
                                    slot]: STREAMED; samples 0 where the
                                    position plays no wave                  */
    int loading_checked;       /**< 1 when the fields below were computed:
                                    STREAMED with a load rate               */
    float least_spare_us;      /**< least, over the segment instances after
                                    the first up to the first whose loading
                                    ends after it starts, of how long before
                                    its start its loading ends, on the
                                    playout's timeline scaled by the
                                    headroom                                */
    int tightest_subseq;       /**< the instance it is found at, -1 when
                                    none                                    */
    int tightest_position;     /**< execution-stream position of that
                                    instance's first block                  */
} pulseg_wave_plan;

/* clang-format off */
#define PULSEG_WAVE_PLAN_INIT \
    { \
    PULSEG_WAVE_BUDGET_INIT, PULSEG_WAVES_NONE, {0L, 0L, 0L}, {0L, 0L, 0L}, {0L, 0L, 0L}, 0, \
    NULL, NULL, 0, NULL, NULL, 0, 0.0f, -1, -1 \
    }
/* clang-format on */

/* ================================================================== */
/*  ADC definition (replaces per-ADC getters)                         */
/* ================================================================== */

/**
 * @brief Information about a unique ADC definition.
 *
 * Returned by pulseg_get_adc_def().
 */
typedef struct pulseg_adc_def
{
    int dwell_ns;    /**< dwell time (ns)                     */
    int num_samples; /**< sample count                        */
} pulseg_adc_def;

/* clang-format off */
#define PULSEG_ADC_DEF_INIT {0, 0}
/* clang-format on */

/* ================================================================== */
/*  RF shim definition (parallel-transmit channel weights)            */
/* ================================================================== */

#define PULSEG_MAX_RF_SHIM_CHANNELS 64

/**
 * @brief Per-channel amplitude and phase weights for parallel transmit.
 *
 * Returned by pulseg_get_rf_shim_def().  The rf_shim_id field in
 * pulseg_block_instance is LOCAL to its subsequence (same convention as
 * rf_id, gx_id, etc.) — index 0 is the first shim of that subsequence.
 */
typedef struct pulseg_rf_shim_def
{
    int num_channels;                              /**< Tx channel count       */
    float magnitudes[PULSEG_MAX_RF_SHIM_CHANNELS]; /**< per-ch magnitude [0,1] */
    float phases[PULSEG_MAX_RF_SHIM_CHANNELS];     /**< per-ch phase (rad)     */
} pulseg_rf_shim_def;

/* clang-format off */
#define PULSEG_RF_SHIM_DEF_INIT {0, {0}, { 0 }}
/* clang-format on */

/* ================================================================== */
/*  RF event (per-occurrence identity, for pTx SAR accumulation)       */
/* ================================================================== */

/**
 * @brief Identity of one RF occurrence in the canonical TR, index-aligned
 * with pulseg_get_rf_array().
 *
 * Returned by pulseg_get_rf_event_array().
 */
typedef struct pulseg_rf_event
{
    int rf_def_id;      /**< local RF definition index within subsequence */
    float amplitude_hz; /**< per-event |amplitude| from rf_table (Hz)     */
    int rf_shim_id;     /**< local shim index, -1 if none                 */
    int num_channels;   /**< channels in the RF definition waveform (>=1) */
} pulseg_rf_event;

#endif /* PULSEG_TYPES_H */
