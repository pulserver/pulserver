/**
 * @file pulseq_types.h
 * @brief Type definitions for the raw Pulseq (.seq) sequence-file model.
 *
 * These types mirror the on-disk Pulseq file format one-to-one: every
 * library section decodes into a flat array, and a block is a set of
 * indices into those arrays.  Nothing here knows about any higher-level
 * intermediate representation.
 *
 * Naming: all identifiers are snake_case with a pulseq_ prefix.  INIT
 * macros are C89 and C++ compatible (positional, no designated init).
 */

#ifndef PULSEQ_TYPES_H
#define PULSEQ_TYPES_H

#include "pulseq_config.h"

/* ================================================================== */
/*  Length / size constants                                           */
/* ================================================================== */
#define PULSEQ_DEFINITION_NAME_LENGTH 32
#define PULSEQ_EXT_NAME_LENGTH 32
#define PULSEQ_LABEL_NAME_LENGTH 32
#define PULSEQ_SEQUENCE_NAME_LENGTH 256
#define PULSEQ_SEQUENCE_FILENAME_LENGTH 256
#define PULSEQ_SOFT_DELAY_HINT_LENGTH 32
#define PULSEQ_MAX_EXTENSIONS_PER_BLOCK 64
#define PULSEQ_MAX_LINE_LENGTH 256
#define PULSEQ_MAX_SCALE_SIZE 16
#define PULSEQ_MAX_RF_SHIM_CHANNELS 64
/* Bands an RF spectrum row holds, and the row's width: bandwidth, band count
 * and widest band's bandwidth, then one offset per band. */
#define PULSEQ_RF_SPECTRUM_MAX_BANDS 8
#define PULSEQ_RF_SPECTRUM_WIDTH (3 + PULSEQ_RF_SPECTRUM_MAX_BANDS)
/* Columns of pulseq_file.block_flags: NOROT, NOPOS, PMC, NAV, TRID,
 * NOPRESCAN. */
#define PULSEQ_BLOCK_FLAG_WIDTH 6
/* Columns of pulseq_file.adc_labels: SLC, PHS, REP, AVG, SEG, SET, ECO, PAR,
 * LIN, ACQ, OFF -- the label state a label_column_map indexes. */
#define PULSEQ_ADC_LABEL_WIDTH 11

/* A per-block integer column read in place: block n holds
 * data[n * stride], so a stride of 0 gives every block one value. */
typedef struct pulseq_int_column
{
    const int *data;
    int stride;
} pulseq_int_column;
#define PULSEQ_COLUMN(column, n) ((column).data[(size_t)(n) * (size_t)(column).stride])

/* ================================================================== */
/*  RF use codes (the trailing e/r/i/s use tag on an RF library row)   */
/* ================================================================== */
#define PULSEQ_RF_USE_UNKNOWN 0
#define PULSEQ_RF_USE_EXCITATION 1
#define PULSEQ_RF_USE_REFOCUSING 2
#define PULSEQ_RF_USE_INVERSION 3
#define PULSEQ_RF_USE_SATURATION 4
/* Pulseq defines these two as well.  Nothing in the interpreter treats them
 * specially -- they classify a pulse, they do not change how it is played --
 * but a file that uses one has to read back as the same file, so they are
 * carried rather than flattened to UNKNOWN. */
#define PULSEQ_RF_USE_PREPARATION 5
#define PULSEQ_RF_USE_OTHER 6

/* ================================================================== */
/*  Extension type codes for a block's extension chain, and for any    */
/*  extensions_library row written by an external raw-model producer.  */
/*  These values are load-bearing wire values: a file's extension_map  */
/*  is indexed by them, and pulseq_block_trigger() switches on them.   */
/* ================================================================== */
#define PULSEQ_EXT_LIST 0
#define PULSEQ_EXT_TRIGGER 1
#define PULSEQ_EXT_ROTATION 2
#define PULSEQ_EXT_LABELSET 3
#define PULSEQ_EXT_LABELINC 4
#define PULSEQ_EXT_RF_SHIM 5
#define PULSEQ_EXT_DELAY 6
#define PULSEQ_EXT_UNKNOWN 7

/* ================================================================== */
/*  Label / flag ids                                                  */
/*                                                                    */
/*  Numeric ids for the names appearing in a LABELSET / LABELINC row  */
/*  (column 1).  Any external producer of a pulseq_file must look them */
/*  up by the name the file gives them.  The label values a block      */
/*  carries reach the conversion resolved, in block_flags/adc_labels.  */
/* ================================================================== */
#define PULSEQ_LABEL_SLC 1
#define PULSEQ_LABEL_SEG 2
#define PULSEQ_LABEL_REP 3
#define PULSEQ_LABEL_AVG 4
#define PULSEQ_LABEL_SET 5
#define PULSEQ_LABEL_ECO 6
#define PULSEQ_LABEL_PHS 7
#define PULSEQ_LABEL_LIN 8
#define PULSEQ_LABEL_PAR 9
#define PULSEQ_LABEL_ACQ 10
#define PULSEQ_LABEL_NAV 11
#define PULSEQ_LABEL_REV 12
#define PULSEQ_LABEL_SMS 13
#define PULSEQ_LABEL_REF 14
#define PULSEQ_LABEL_IMA 15
#define PULSEQ_LABEL_NOISE 16
#define PULSEQ_LABEL_PMC 17
#define PULSEQ_LABEL_NOROT 18
#define PULSEQ_LABEL_NOPOS 19
#define PULSEQ_LABEL_NOSCL 20
#define PULSEQ_LABEL_ONCE 21
#define PULSEQ_LABEL_TRID 22
#define PULSEQ_LABEL_OFF 23

/* Ids above the built-in list stand for names a file uses and Pulseq does not
 * define, handed out in the order the file names them.  Nothing switches on
 * them -- an interpreter ignores a label it does not know, which is all a
 * custom label can ever mean -- but the name survives the round trip, so a
 * writer can put back what it read. */
#define PULSEQ_LABEL_BUILTIN_COUNT 24
#define PULSEQ_MAX_CUSTOM_LABELS 40
#define PULSEQ_LABEL_ID_MAX (PULSEQ_LABEL_BUILTIN_COUNT + PULSEQ_MAX_CUSTOM_LABELS)

/* ================================================================== */
/*  Soft-delay hint ids (soft_delay_library column 3)                 */
/* ================================================================== */
#define PULSEQ_HINT_TE 1
#define PULSEQ_HINT_TR 2
#define PULSEQ_HINT_TI 3
#define PULSEQ_HINT_ESP 4
#define PULSEQ_HINT_RECTIME 5
#define PULSEQ_HINT_T2PREP 6
#define PULSEQ_HINT_TE2 7

/* ================================================================== */
/*  Gradient types (grad library row discriminator)                   */
/* ================================================================== */
#define PULSEQ_GRAD_TRAP 1
#define PULSEQ_GRAD_ARB 2

/* ================================================================== */
/*  Trigger types and channels                                        */
/* ================================================================== */
#define PULSEQ_TRIGGER_TYPE_OUTPUT 1 /**< TTL / digital output */
#define PULSEQ_TRIGGER_TYPE_INPUT 2  /**< ECG / cardiac gating */

#define PULSEQ_TRIGGER_CHANNEL_INPUT_PHYSIO_1 1
#define PULSEQ_TRIGGER_CHANNEL_INPUT_PHYSIO_2 2
#define PULSEQ_TRIGGER_CHANNEL_OUTPUT_OSC_0 1
#define PULSEQ_TRIGGER_CHANNEL_OUTPUT_OSC_1 2
#define PULSEQ_TRIGGER_CHANNEL_OUTPUT_EXT_1 3

/* ================================================================== */
/*  Shape (RLE-decompressible waveform)                               */
/* ================================================================== */

/**
 * @brief One SHAPES library entry, possibly run-length encoded.
 *
 * Decompress with pulseq_decompress_shape().  When num_samples ==
 * num_uncompressed_samples the payload is already raw.
 */
typedef struct pulseq_shape
{
    int num_uncompressed_samples;
    int num_samples;
    PULSEQ_REAL *samples;
} pulseq_shape;

/* clang-format off */
#define PULSEQ_SHAPE_INIT {0, 0, NULL}
/* clang-format on */

/* ================================================================== */
/*  Raw event types (one raw pulseq library entry, pre-dedup)          */
/* ================================================================== */

/**
 * @brief Digital trigger / physio event (raw TRIGGERS library entry, and
 * per-block resolved trigger).
 */
typedef struct pulseq_trigger_event
{
    short type;
    long duration;
    long delay;
    int trigger_type;
    int trigger_channel;
} pulseq_trigger_event;

/* ================================================================== */
/*  Label limits                                                      */
/* ================================================================== */

typedef struct pulseq_label_limit
{
    int min;
    int max;
} pulseq_label_limit;

/* ================================================================== */
/*  Blocks                                                            */
/* ================================================================== */

/** @brief Raw block: unresolved content ids straight off the BLOCKS table. */
typedef struct pulseq_raw_block
{
    int block_duration;
    int rf;
    int gx;
    int gy;
    int gz;
    int adc;
    int ext_count;
    int ext[PULSEQ_MAX_EXTENSIONS_PER_BLOCK][2];
} pulseq_raw_block;

/* ================================================================== */
/*  Sequence file                                                     */
/* ================================================================== */

/** @brief Parse-cursor byte offsets for each [SECTION] (internal bookkeeping). */
typedef struct pulseq_section_offsets
{
    long scan_cursor;
    long version;
    long definitions;
    long blocks;
    long rf;
    long grad;
    long trap;
    long adc;
    long extensions;
    long triggers;
    long rotations;
    long labelset;
    long labelinc;
    long delays;
    long rfshim;
    long shapes;
    long signature;
} pulseq_section_offsets;

/** @brief One generic [DEFINITIONS] key/value entry. */
typedef struct pulseq_definition
{
    char name[PULSEQ_DEFINITION_NAME_LENGTH];
    int value_size;
    char **value;
} pulseq_definition;

/** @brief Reserved (well-known) [DEFINITIONS] keys, parsed eagerly. */
typedef struct pulseq_reserved_definitions
{
    PULSEQ_REAL gradient_raster_time;
    PULSEQ_REAL radiofrequency_raster_time;
    PULSEQ_REAL adc_raster_time;
    PULSEQ_REAL block_duration_raster;
    char name[PULSEQ_SEQUENCE_NAME_LENGTH];
    PULSEQ_REAL fov[3];
    PULSEQ_REAL matrix[3];
    PULSEQ_REAL nav_fov[3];
    PULSEQ_REAL nav_matrix[3];
    PULSEQ_REAL total_duration;
    char next_sequence[PULSEQ_SEQUENCE_FILENAME_LENGTH];
    int enable_pmc;
    int num_gain_cal_readouts; /**< calibration readouts for receive gain */
    int enable_sar_burst_mode; /**< sequence asks to be costed under SAR burst limits */
    /** Computed by the host, not declared by the file: the local and head
     *  SAR terms of pulseg_subseq_info.vop_sar_ratio and
     *  vop_global_sar_ratio. 0 when no VOPs were given. */
    PULSEQ_REAL vop_sar_ratio;
    PULSEQ_REAL vop_global_sar_ratio;
    /** Computed by the host, not declared by the file: the peak sound
     *  pressure level in dB and the A-weighted average in dB(A) of the
     *  loudest repetition played without end; -1 when no acoustic response
     *  was given. */
    PULSEQ_REAL spl_peak_db;
    PULSEQ_REAL spl_average_dba;
    /** Computed by the host, not declared by the file: blocks per repetition,
     *  counted from the first block, as pypulseqpp's Sequence.repetition
     *  finds it; the whole table when the sequence does not repeat. */
    int repetition_size;
    /** Computed by the host, not declared by the file: 1 for the receive
     *  calibration the host generates, which only a prescan plays. */
    int prescan_only;
} pulseq_reserved_definitions;

/** @brief One RF_SHIMS library entry (parallel-transmit channel weights). */
typedef struct pulseq_rf_shim_entry
{
    int num_channels;
    PULSEQ_REAL values[2 * PULSEQ_MAX_RF_SHIM_CHANNELS]; /**< per channel: magnitude, phase (rad) */
} pulseq_rf_shim_entry;

/**
 * @brief Design-time raster times, in microseconds.
 *
 * The grid the sequence was designed on, supplied by the caller.  It is
 * consulted ONLY for rasters the .seq file itself fails to declare in
 * [DEFINITIONS]; a well-formed file declares its own, and those always win.
 *
 * Note the distinction, which this module deliberately does not blur:
 *   - The rasters in [DEFINITIONS] (see pulseq_reserved_definitions) describe
 *     the grid the file's own waveforms and event times are written on.  They
 *     are a property of the FILE, and are what this module parses against.
 *   - A scanner's hardware rasters are a property of the SYSTEM.  Deciding
 *     whether a file is playable on a given system, and resampling its
 *     waveforms onto the hardware grid, is the job of the layer above this
 *     one -- pulseq neither stores nor consults system rasters.
 *
 * Pass NULL to pulseq_file_init() to leave these zero.
 */
typedef struct pulseq_raster
{
    PULSEQ_REAL rf_us;    /**< RF sample raster (us)       */
    PULSEQ_REAL grad_us;  /**< gradient sample raster (us) */
    PULSEQ_REAL block_us; /**< block duration raster (us)  */
} pulseq_raster;

/**
 * @brief A fully-parsed Pulseq .seq file: every library section decoded
 * into flat arrays.
 *
 * Filled by whatever read the file; freed by pulseq_file_free().
 */
typedef struct pulseq_file
{
    /** Design-time rasters, used for the ones [DEFINITIONS] omits; see
     *  pulseq_raster.  The file's own declared rasters live in
     *  reserved_definitions_library and take precedence wherever both are
     *  available. */
    pulseq_raster design_raster;
    char *file_path;
    pulseq_section_offsets offsets;
    int is_version_parsed;
    int version_combined;
    int version_major;
    int version_minor;
    int version_revision;
    int is_definitions_library_parsed;
    int num_definitions;
    pulseq_definition *definitions_library;
    pulseq_reserved_definitions reserved_definitions_library;
    int is_block_library_parsed;
    int num_blocks;
    /* Per block, borrowed from the caller and never freed here: pypulseqpp's
     * RF, GX, GY, GZ, ADC and EXT ids (Sequence.block_events, 0 for none),
     * renumbered through rf_map, grad_map and adc_map to the played library
     * rows, counted from 1; and the duration in s, in units of
     * block_duration_raster. */
    const int (*block_events)[6];
    const double *block_durations;
    double block_duration_raster;
    const int *rf_map;
    const int *grad_map;
    const int *adc_map;
    int rf_map_size;
    int grad_map_size;
    int adc_map_size;
    /* Per block, borrowed: the ROTATIONS and RF_SHIMS rows it plays, counted
     * from 1 and 0 for none (Sequence.block_rotations and
     * Sequence.block_shims); the NOROT, NOPOS, PMC, NAV and TRID values in
     * force once its labels apply (Sequence.evaluate_labels, PMC starting at
     * 1). Owned: 1 where it sets TRID (Sequence.label_blocks). */
    const int *block_rotations;
    const int *block_shims;
    pulseq_int_column block_flags[PULSEQ_BLOCK_FLAG_WIDTH];
    int *block_trid_set;
    /* Per block, owned: 1 plus the index of the packed section holding it,
     * 0 outside every section (Sequence.pack_sections); NULL when no block
     * is in one. */
    int *block_pack_section;
    /* Per block, the gradient its RF pulse plays under, as pypulseqpp's
     * Sequence.rf_gradients gives it: 1 where every channel axis holds one
     * value across the pulse, 0 otherwise and without RF; and the gradient
     * along x, y and z at the pulse's centre, in Hz/m. */
    int *block_rf_steady;
    PULSEQ_REAL (*block_rf_gradient)[3];
    /* Per block, borrowed: the SLC, PHS, REP, AVG, SEG, SET, ECO, PAR, LIN,
     * ACQ and OFF values in force, as Sequence.evaluate_labels gives them;
     * read at acquiring blocks only. */
    pulseq_int_column adc_labels[PULSEQ_ADC_LABEL_WIDTH];
    int is_rf_library_parsed;
    int rf_library_size;
    /* Per RF row: amplitude (Hz); magnitude, phase and time shape ids; centre
     * and delay (us); the frequency and phase ppm offsets, 0 once the host
     * folds them into the next two; frequency offset (Hz); phase offset (rad).
     * An RF phase shape holds cycles. */
    PULSEQ_REAL (*rf_library)[10];
    int *rf_use_tags; /* per-RF-event use tag (parsed from .seq) */
    /* Per-RF-event spectrum, as pypulseqpp.calc_rf_bandwidth measures it:
     * bandwidth (Hz), band count, widest band's bandwidth (Hz), then each
     * band's offset from the carrier (Hz). NULL when not supplied. */
    PULSEQ_REAL (*rf_spectra)[PULSEQ_RF_SPECTRUM_WIDTH];
    /* Per-RF-event flip angle (degrees) and transmit channels, as pypulseqpp's
     * Sequence.rf_flip_angles and Sequence.rf_channels give them. NULL when
     * not supplied. */
    PULSEQ_REAL *rf_flip_deg;
    int *rf_channels;
    /* Per-RF-event integral of the squared envelope scaled to unit peak, in
     * s: pypulseqpp.calc_rf_power's energy over its peak power, both summed
     * over the transmit channels. NULL when not supplied. */
    PULSEQ_REAL *rf_b1sq_integral;
    /* Per event, the definition it was deduplicated onto, counted from 0, as
     * pypulseqpp's Sequence.event_definitions gives them; and per block, the
     * one Sequence.block_definitions gives. Events sharing a definition play
     * the same thing at different amplitudes, offsets or phases, so waveform
     * memory is materialised once per definition. NULL when not supplied. */
    int *rf_definitions;
    int *grad_definitions;
    int *adc_definitions;
    int *block_definitions;
    int is_grad_library_parsed;
    int grad_library_size;
    PULSEQ_REAL (*grad_library)[7];
    /* Per gradient event, as pypulseqpp's Sequence.gradient_statistics
     * measures the waveform it plays: the steepest slew rate, in Hz/m/s, and
     * the integrals of the squared gradient, in (Hz/m)^2 s, and of the
     * squared slew rate, in (Hz/m/s)^2 s. */
    PULSEQ_REAL (*grad_statistics)[3];
    int is_adc_library_parsed;
    int adc_library_size;
    /* Per played ADC, borrowed: pypulseqpp's ADC row (samples, dwell in s,
     * delay in s, ..., phase modulation shape) and its absolute frequency
     * (Hz) and phase (rad) offsets, at row adc_rows_of[i], or at row i where
     * adc_rows_of, which is owned, is NULL. */
    const double (*adc_rows)[8];
    const double (*adc_offsets)[2];
    int *adc_rows_of;
    int is_extensions_library_parsed;
    int extensions_library_size;
    PULSEQ_REAL (*extensions_library)[3];
    int trigger_library_size;
    PULSEQ_REAL (*trigger_library)[4];
    int rotation_library_size;
    PULSEQ_REAL (*rotation_quaternion_library)[4];
    PULSEQ_REAL (*rotation_matrix_library)[9];
    int is_label_defined[PULSEQ_LABEL_ID_MAX];
    int labelset_library_size;
    PULSEQ_REAL (*labelset_library)[2];
    int labelinc_library_size;
    PULSEQ_REAL (*labelinc_library)[2];
    pulseq_label_limit label_limits;
    int is_delay_defined[8];
    int soft_delay_library_size;
    PULSEQ_REAL (*soft_delay_library)[4];
    int rf_shim_library_size;
    pulseq_rf_shim_entry *rf_shim_library;
    int extension_map[8];
    int extension_lut_size;
    int *extension_lut;
    int is_shapes_library_parsed;
    int shapes_library_size;
    pulseq_shape *shapes_library;
    /** The shape samples point into the caller's buffer rather than into
     *  storage of their own: freeing the file leaves them alone, and the
     *  buffer must outlive every use of them. */
    int shapes_borrowed;
} pulseq_file;

#endif /* PULSEQ_TYPES_H */
